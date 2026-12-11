"""Independent outcome grader.

Inputs: the rubric case, the session's journal events (engine and service
records as written), and the fixture's ground truth (rendered from the seed,
not from the engine). It never calls the service or reads its in-memory
state, and nothing here is visible to planners.

Predeclared tolerances (rubric v1):
- GRID_TOL_S: an engine bar boundary matches a ground-truth downbeat within
  70 ms (the spec's example tolerance).
- AMBIGUITY_S: if the command reference sample is within 300 ms after a
  true downbeat, "the last N complete bars" may also mean the N bars ending
  one bar earlier (bar completion is only observable after the downbeat).
"""

from __future__ import annotations

from ..engine.plans import Arrangement
from ..fixtures.synth import LIBRARY, render_performance

RATE = 44100
GRID_TOL_S = 0.070
AMBIGUITY_S = 0.300
GAIN_TOL = 0.011
FIELDS = list(Arrangement().model_dump())
_truth_cache: dict = {}


def truth_for(fixture: str) -> dict:
    if fixture not in _truth_cache:
        audio, truth = render_performance(LIBRARY[fixture])
        _truth_cache[fixture] = truth
    return _truth_cache[fixture]


def truth_downbeats(truth: dict, until_sample: int) -> list[int]:
    d = list(truth["downbeats"])
    period = d[-1] - d[-2]
    while d[-1] < until_sample:
        d.append(d[-1] + period)       # extrapolate after the input ends (tail)
    return d


def _check(field, cons, a0, a1) -> str | None:
    v0, v1 = a0[field], a1[field]
    kind = cons[0]
    if kind == "delta":
        d = v1 - v0
        if not cons[1] - GAIN_TOL <= d <= cons[2] + GAIN_TOL:
            return f"{field} changed by {d:+.2f}, expected {cons[1]:+g}..{cons[2]:+g}"
    elif kind == "eq":
        if (abs(v1 - cons[1]) > GAIN_TOL) if isinstance(cons[1], float) else v1 != cons[1]:
            return f"{field} is {v1}, expected {cons[1]}"
    elif kind == "in":
        if v1 not in cons[1]:
            return f"{field} is {v1}, expected one of {cons[1]}"
    elif kind == "le":
        if v1 > cons[1] + GAIN_TOL:
            return f"{field} is {v1}, expected <= {cons[1]}"
    return None


def _same(a, b) -> bool:
    return abs(a - b) <= GAIN_TOL if isinstance(a, float) else a == b


class Observed:
    """Engine/service outcome reconstructed from journal events only."""

    def __init__(self, events: list[dict], cmd_id: str, setup_ids: list[str]):
        self.events = sorted(events, key=lambda e: e["seq"])
        self.cmd_id = cmd_id
        self.scheduled = {e["payload"]["plan_id"]: e for e in self.events if e["type"] == "plan.scheduled"}
        self.applied = {e["payload"]["plan_id"]: e for e in self.events if e["type"] == "plan.applied"}
        self.cancelled = {e["payload"]["plan_id"] for e in self.events if e["type"] == "plan.cancelled"}
        rec = next((e for e in self.events if e["type"] == "command.received"
                    and e["payload"]["command_id"] == cmd_id), None)
        self.received = rec
        self.ref = rec["payload"]["reference_sample"] if rec else None
        fin = [e for e in self.events if e["type"] == "command.finished" and e["payload"]["command_id"] == cmd_id]
        self.status = fin[-1]["payload"]["status"] if fin else None
        self.cmd_plans = [pid for pid, e in self.scheduled.items() if e["payload"]["command_id"] == cmd_id]
        self.cmd_applied = [pid for pid in self.cmd_plans if pid in self.applied]
        self.setup_plans = [pid for pid, e in self.scheduled.items() if e["payload"]["command_id"] in setup_ids]
        self.bar_starts = sorted(set([e["sample_index"] for e in self.events if e["type"] == "bar.started"]
                                     + self._loop_boundaries()))

    def _loop_boundaries(self) -> list[int]:
        """Loop bar boundaries derived from the loop source lengths and the
        loop's applied start (loop bars are not live bars)."""
        out = []
        for pid, e in self.applied.items():
            src = self.scheduled[pid]["payload"].get("loop_source")
            if not src:
                continue
            start = e["payload"]["actual_sample"]
            stop = next((a["payload"]["actual_sample"] for q, a in self.applied.items()
                         if self.scheduled[q]["payload"].get("stop_loop") and a["payload"]["actual_sample"] > start),
                        None)
            edges = list(src["bar_starts"]) + [src["end_sample"]]
            lengths = [b - a for a, b in zip(edges, edges[1:])]
            t, i = start, 0
            end = stop if stop is not None else (self.events[-1]["sample_index"] or start)
            while t <= end:
                out.append(t)
                t += lengths[i % len(lengths)]
                i += 1
        return out

    def state_at(self, sample: int | None) -> dict:
        """Arrangement, loop and band state after all effects at or before
        `sample` (None = end of session)."""
        arr = Arrangement().model_dump()
        looping, band = False, "on"
        timeline = []
        for pid, e in self.applied.items():
            timeline.append((e["sample_index"], e["seq"], "plan", pid))
        for e in self.events:
            if e["type"] == "local.stop_accompaniment":
                timeline.append((e["sample_index"], e["seq"], "stop", None))
            elif e["type"] == "local.resume_accompaniment":
                timeline.append((e["sample_index"], e["seq"], "resume", None))
        for s, _, kind, pid in sorted(timeline):
            if sample is not None and s > sample:
                break
            if kind == "plan":
                p = self.scheduled[pid]["payload"]
                arr = dict(p["resolved"])
                if p.get("loop_source"):
                    looping = True
                if p.get("stop_loop"):
                    looping = False
            else:
                band = "muted" if kind == "stop" else "on"
        return {"arr": arr, "looping": looping, "band": band}


def check_timing(obs: Observed, pid: str, truth: dict, lookahead: int) -> list[str]:
    """next-feasible-bar policy + musical alignment of the committed target."""
    errs = []
    sch = obs.scheduled[pid]
    app = obs.applied[pid]["payload"]
    target = app["committed_target_sample"]
    sched_at = sch["sample_index"]
    eligible = [b for b in obs.bar_starts if b >= sched_at + lookahead]
    if not eligible:
        return ["no bar start after scheduling"]
    if target != eligible[0]:
        errs.append(f"target {target} is not the next feasible bar {eligible[0]}")
    in_loop = obs.state_at(target - 1)["looping"]
    if not in_loop and not sch["payload"].get("stop_loop"):
        db = truth_downbeats(truth, target + RATE * 4)
        nearest = min(db, key=lambda d: abs(d - target))
        if abs(nearest - target) > GRID_TOL_S * RATE:
            errs.append(f"target bar is {1000 * (target - nearest) / RATE:+.0f} ms from the true downbeat")
    return errs


def check_loop_source(obs: Observed, pid: str, n: int, truth: dict) -> list[str]:
    src = obs.scheduled[pid]["payload"]["loop_source"]
    if src["bars"] != n:
        return [f"looped {src['bars']} bars, expected {n}"]
    db = truth_downbeats(truth, obs.ref + RATE)
    complete_ends = [i for i in range(1, len(db)) if db[i] <= obs.ref + GRID_TOL_S * RATE]
    k = complete_ends[-1]           # bars db[k-n]..db[k] are the last n complete
    options = [k]
    if obs.ref - db[k] < AMBIGUITY_S * RATE and k - 1 >= n:
        options.append(k - 1)
    tol = GRID_TOL_S * RATE
    for kk in options:
        if kk - n < 0:
            continue
        want = db[kk - n:kk + 1]
        got = list(src["bar_starts"]) + [src["end_sample"]]
        if all(abs(a - b) <= tol for a, b in zip(want, got)):
            return []
    want = db[k - n:k + 1] if k >= n else db[:k + 1]
    return [f"loop source {[round(x / RATE, 2) for x in list(src['bar_starts']) + [src['end_sample']]]} s "
            f"!= last {n} complete true bars {[round(x / RATE, 2) for x in want]} s"]


def grade_alternative(alt: dict, obs: Observed, truth: dict, lookahead: int) -> list[str]:
    errs = []
    s0, s1 = obs.state_at(obs.ref), obs.state_at(None)
    a0, a1 = s0["arr"], s1["arr"]
    for f in FIELDS:
        if f in alt["arr"]:
            e = _check(f, alt["arr"][f], a0, a1)
            if e:
                errs.append(e)
        elif not _same(a0[f], a1[f]):
            errs.append(f"forbidden change: {f} {a0[f]} -> {a1[f]}")
    if alt["band"] != s1["band"]:
        errs.append(f"band is {s1['band']}, expected {alt['band']}")
    setup = alt.get("setup")
    if setup in ("applied", "cancelled"):
        for pid in obs.setup_plans:
            pend_at_ref = obs.scheduled[pid]["sample_index"] <= obs.ref and not (
                pid in obs.applied and obs.applied[pid]["sample_index"] <= obs.ref)
            if not pend_at_ref:
                continue
            got = "applied" if pid in obs.applied else "cancelled" if pid in obs.cancelled else "other"
            if got != setup:
                errs.append(f"pending setup plan {pid} {got}, expected {setup}")
    kind = alt["kind"]
    loop_started = [p for p in obs.cmd_applied if obs.scheduled[p]["payload"].get("loop_source")]
    loop_stopped = [p for p in obs.cmd_applied if obs.scheduled[p]["payload"].get("stop_loop")]
    if kind == "plan":
        if len(obs.cmd_applied) != 1:
            errs.append(f"{len(obs.cmd_applied)} plans applied for the command, expected exactly 1")
        for pid in obs.cmd_applied:
            errs += check_timing(obs, pid, truth, lookahead)
    else:
        if obs.cmd_applied:
            errs.append(f"command applied {len(obs.cmd_applied)} plan(s); expected none")
        pending_left = [p for p in obs.cmd_plans if p not in obs.applied and p not in obs.cancelled]
        if pending_left and kind != "stop":
            errs.append(f"command left plans scheduled: {pending_left}")
    loop = alt["loop"]
    if loop == "none":
        if loop_started or loop_stopped:
            errs.append("loop state changed by the command")
    elif loop != "any":
        if loop[0] == "start":
            if len(loop_started) != 1:
                errs.append("no loop started by the command")
            else:
                errs += check_loop_source(obs, loop_started[0], loop[1], truth)
        elif loop[0] == "stop" and not loop_stopped:
            errs.append("loop not stopped by the command")
    if kind == "no_mutation" and obs.status not in alt["status"]:
        errs.append(f"terminal status {obs.status}, expected {alt['status']}")
    if kind == "cancel" and obs.status in (None, "failed", "expired", "superseded"):
        errs.append(f"terminal status {obs.status}")
    if kind == "stop":
        stops = [e for e in obs.events if e["type"] == "local.stop_accompaniment" and e["sample_index"] >= obs.ref]
        if not stops:
            errs.append("band not stopped after the command")
    return errs


def grade(case: dict, events: list[dict], cmd_id: str, setup_ids: list[str], lookahead: int = 4410) -> dict:
    obs = Observed(events, cmd_id, setup_ids)
    if obs.received is None:
        return {"case_id": case["case_id"], "success": False, "reasons": ["command never received"],
                "matched": None}
    truth = truth_for(case["fixture"])
    per_alt = [grade_alternative(a, obs, truth, lookahead) for a in case["allowed"]]
    ok = [i for i, e in enumerate(per_alt) if not e]
    s0, s1 = obs.state_at(obs.ref), obs.state_at(None)
    return {"case_id": case["case_id"], "category": case["category"], "success": bool(ok),
            "matched": ok[0] if ok else None, "reasons": [] if ok else per_alt,
            "status": obs.status, "plans": obs.cmd_plans, "applied": obs.cmd_applied,
            "reference_sample": obs.ref, "arrangement_before": s0["arr"], "arrangement_after": s1["arr"],
            "band_after": s1["band"]}
