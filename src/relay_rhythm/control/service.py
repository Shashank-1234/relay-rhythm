"""The validation/command service: the only path that can change a session.

UI, HTTP API, MCP server and model adapters all call these methods. Reads
of engine state run as queries on the engine thread (a consistent view);
mutations are immutable plans posted to the engine mailbox and re-checked
there at time of use.

Command lifecycle: received -> interpreting -> previewed -> scheduled ->
applied, or a terminal clarified / refused / cancelled / expired / failed /
superseded. A newer command for the same session supersedes older active
ones, so a stale or disconnected turn can never schedule later.
"""

from __future__ import annotations

import hashlib
import itertools
import threading
import time
from dataclasses import dataclass, field

from pydantic import TypeAdapter, ValidationError

from ..engine.plans import (DEFAULT_RELATIVE_DB, DRUM_LEVEL_ORDER, DRUM_LEVELS, GAIN_FIELD, GAIN_MAX_DB,
                            GAIN_MIN_DB, MAX_LOOP_BARS, Arrangement, ArrangementPlan, LoopSource, Operation,
                            PlanStatus, RecallArrangement, SetBassStyle, SetDrumIntensity, SetGain, StartLoop,
                            StopLoop)
from ..engine.session import EngineSession
from .schemas import Target

OPS = TypeAdapter(list[Operation])
MAX_TOOL_CALLS = 8
COMMAND_DEADLINE_S = 15.0
PREVIEW_TTL_S = 30.0
ENGINE_TIMEOUT_S = 2.0
ACTIVE = {"received", "interpreting", "previewed"}


def err(code: str, message: str, **extra) -> dict:
    return {"ok": False, "error": code, "message": message, **extra}


@dataclass
class CommandRecord:
    command_id: str
    session_id: str
    source: str
    text_sha256: str
    reference_sample: int
    received_ns: int
    nonce: int
    deadline_ns: int
    status: str = "received"
    tool_calls: int = 0
    previews: list[str] = field(default_factory=list)
    plan_id: str | None = None
    message: str | None = None
    stages: dict = field(default_factory=dict)

    def public(self) -> dict:
        return {"command_id": self.command_id, "session_id": self.session_id, "source": self.source,
                "status": self.status, "plan_id": self.plan_id, "message": self.message,
                "reference_sample": self.reference_sample, "tool_calls": self.tool_calls,
                "stages_ns": dict(self.stages)}


@dataclass
class Preview:
    preview_id: str
    session_id: str
    command_id: str
    nonce: int
    operations: list
    resolved: Arrangement
    loop_source: LoopSource | None
    stop_loop: bool
    target_bar: int
    predicted_sample: int
    expected_arr_version: int
    grid_version: int
    epoch: int
    expires_at_sample: int
    created_ns: int
    scheduled: dict | None = None


class CommandService:
    def __init__(self, sink=None, allowlist: set[str] | None = None, clock_ns=time.monotonic_ns,
                 deadline_s: float = COMMAND_DEADLINE_S, max_tool_calls: int = MAX_TOOL_CALLS):
        self.sessions: dict[str, EngineSession] = {}
        self.allowlist = allowlist
        self.sink = sink                       # callable(session_id, type, payload) -> None
        self.clock_ns = clock_ns
        self.deadline_s = deadline_s
        self.max_tool_calls = max_tool_calls
        self.commands: dict[str, CommandRecord] = {}
        self.previews: dict[str, Preview] = {}
        self._lock = threading.RLock()
        self._ids = itertools.count(1)
        self._nonce = itertools.count(1)

    # ------------------------------------------------------------- plumbing
    def register(self, session: EngineSession) -> None:
        self.sessions[session.session_id] = session

    def _session(self, session_id: str) -> EngineSession | None:
        if self.allowlist is not None and session_id not in self.allowlist:
            return None
        return self.sessions.get(session_id)

    def _q(self, session: EngineSession, fn):
        return session.post("query", fn).result(timeout=ENGINE_TIMEOUT_S)

    def _emit(self, session_id: str, kind: str, payload: dict) -> None:
        if self.sink is not None:
            self.sink(session_id, kind, payload)

    def _new_id(self, prefix: str) -> str:
        return f"{prefix}-{next(self._ids)}"

    def _stage(self, rec: CommandRecord | None, name: str) -> None:
        if rec is not None and name not in rec.stages:
            rec.stages[name] = self.clock_ns()

    # ------------------------------------------------------------- commands
    def begin_command(self, session_id: str, text: str, source: str, command_id: str | None = None,
                      reference_sample: int | None = None, received_ns: int | None = None) -> dict:
        session = self._session(session_id)
        if session is None:
            return err("unknown_session", "no such session")
        with self._lock:
            if command_id and command_id in self.commands:
                return {"ok": True, "duplicate": True, **self.commands[command_id].public()}
            for rec in self.commands.values():
                if rec.session_id == session_id and rec.status in ACTIVE:
                    rec.status = "superseded"
                    self._emit(session_id, "command.superseded", {"command_id": rec.command_id})
            now_ns = received_ns or self.clock_ns()
            rec = CommandRecord(command_id or self._new_id("c"), session_id, source,
                                hashlib.sha256(text.encode()).hexdigest(),
                                session.now if reference_sample is None else reference_sample,
                                now_ns, next(self._nonce), now_ns + int(self.deadline_s * 1e9))
            self.commands[rec.command_id] = rec
        self._emit(session_id, "command.received", {"command_id": rec.command_id, "source": source,
                                                    "text_sha256": rec.text_sha256, "chars": len(text),
                                                    "reference_sample": rec.reference_sample})
        return {"ok": True, **rec.public()}

    def finish_command(self, command_id: str, status: str, message: str | None = None) -> dict:
        rec = self.commands.get(command_id)
        if rec is None:
            return err("unknown_command", "no such command")
        with self._lock:
            if rec.status in ACTIVE:
                rec.status = status
            rec.message = message or rec.message
        self._stage(rec, "finished")
        self._emit(rec.session_id, "command.finished", {"command_id": command_id, "status": rec.status})
        return {"ok": True, **rec.public()}

    def respond(self, session_id: str, command_id: str, kind: str, message: str) -> dict:
        """The planner asks one short question or refuses: no mutation."""
        rec = self.commands.get(command_id)
        if rec is None or rec.session_id != session_id:
            return err("unknown_command", "no such command for this session")
        status = "clarified" if kind == "clarify" else "refused"
        self._stage(rec, "responded")
        return self.finish_command(command_id, status, message[:300])

    def command_status(self, command_id: str) -> dict:
        rec = self.commands.get(command_id)
        if rec is None:
            return err("unknown_command", "no such command")
        if rec.plan_id:
            st = self.get_plan_status(rec.plan_id)
            if st.get("status") == "applied":
                rec.status = "applied"
            elif st.get("status") in ("cancelled", "rejected", "expired", "late"):
                rec.status = {"rejected": "failed", "late": "expired"}.get(st["status"], st["status"])
        return {"ok": True, **rec.public()}

    def _active(self, command_id: str, session_id: str) -> tuple[CommandRecord | None, dict | None]:
        rec = self.commands.get(command_id)
        if rec is None:
            # Direct API/MCP use without a voice/text turn: open one implicitly.
            res = self.begin_command(session_id, "", "api", command_id)
            if not res.get("ok"):
                return None, res
            rec = self.commands[command_id]
        if rec.session_id != session_id:
            return None, err("wrong_session", "command belongs to another session")
        if rec.status not in ACTIVE and rec.status != "scheduled":
            return None, err("command_inactive", f"command is {rec.status}")
        if self.clock_ns() > rec.deadline_ns:
            rec.status = "expired"
            return None, err("command_deadline", f"over the {self.deadline_s:.0f} s command deadline")
        rec.tool_calls += 1
        if rec.tool_calls > self.max_tool_calls:
            rec.status = "failed"
            return None, err("tool_budget", f"more than {self.max_tool_calls} tool calls for one command")
        if rec.status == "received":
            rec.status = "interpreting"
        return rec, None

    def note_tool_call(self, command_id: str | None) -> dict | None:
        """Count a read-only tool call against the command's budget."""
        if not command_id:
            return None
        rec = self.commands.get(command_id)
        if rec is None:
            return None
        rec.tool_calls += 1
        self._stage(rec, "first_tool_call")
        if rec.tool_calls > self.max_tool_calls:
            rec.status = "failed"
            return err("tool_budget", f"more than {self.max_tool_calls} tool calls for one command")
        return None

    # ------------------------------------------------------------ read tools
    def get_state(self, session_id: str, command_id: str | None = None) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        if (e := self.note_tool_call(command_id)) is not None:
            return e
        snap = dict(s.snapshot())
        snap["seconds"] = round(snap["sample_index"] / s.rate, 3)
        return {"ok": True, "state": snap,
                "options": {"drum_levels": DRUM_LEVEL_ORDER, "bass_styles": ["drive", "eighths", "kick", "pedal"],
                            "stems": list(GAIN_FIELD), "gain_db_range": [GAIN_MIN_DB, GAIN_MAX_DB],
                            "default_relative_db": DEFAULT_RELATIVE_DB, "max_loop_bars": MAX_LOOP_BARS}}

    def list_recent_bars(self, session_id: str, max_bars: int = 8, command_id: str | None = None) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        if not 1 <= max_bars <= 8:
            return err("invalid_argument", "max_bars must be 1..8")
        if (e := self.note_tool_call(command_id)) is not None:
            return e
        ref = None
        if command_id and command_id in self.commands:
            ref = self.commands[command_id].reference_sample

        def q(eng: EngineSession):
            bars = eng.complete_bars(ref)[-max_bars:]
            return [{**b.summary(), "start_s": round(b.start / eng.rate, 3), "end_s": round(b.end / eng.rate, 3)}
                    for b in bars]
        bars = self._q(s, q)
        return {"ok": True, "complete_bars": bars, "count": len(bars), "as_of_sample": ref if ref is not None else s.now,
                "note": "only complete bars; the bar in progress is excluded"}

    def list_arrangements(self, session_id: str, command_id: str | None = None) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        if (e := self.note_tool_call(command_id)) is not None:
            return e
        hist = self._q(s, lambda eng: [dict(h) for h in eng.arr_history[-10:]])
        return {"ok": True, "arrangements": hist, "current": hist[-1]["arrangement_id"]}

    # ---------------------------------------------------------------- preview
    def preview_plan(self, session_id: str, command_id: str, operations, target=None) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        try:
            ops = OPS.validate_python(operations)
            tgt = Target.model_validate(target or {})
        except ValidationError as exc:
            return err("invalid_operations", exc.errors(include_url=False)[0]["msg"])
        if not 1 <= len(ops) <= 4:
            return err("invalid_operations", "1 to 4 operations")
        rec, e = self._active(command_id, session_id)
        if e:
            return e
        self._stage(rec, "first_tool_call")
        ref = rec.reference_sample

        def q(eng: EngineSession):
            return self._resolve(eng, ops, tgt, ref)
        res = self._q(s, q)
        if not res.get("ok"):
            self._emit(session_id, "preview.rejected", {"command_id": command_id, "error": res["error"]})
            return res
        pv = Preview(self._new_id("pv"), session_id, command_id, rec.nonce, ops, res["resolved"],
                     res["loop_source"], res["stop_loop"], res["target_bar"], res["predicted_sample"],
                     res["arr_version"], res["grid_version"], res["epoch"], res["expires_at_sample"],
                     self.clock_ns())
        with self._lock:
            self.previews[pv.preview_id] = pv
            rec.previews.append(pv.preview_id)
            if rec.status == "interpreting":
                rec.status = "previewed"
        self._stage(rec, "previewed")
        out = {"ok": True, "preview_id": pv.preview_id, "target_bar": pv.target_bar,
               "predicted_target_sample": pv.predicted_sample,
               "predicted_target_s": round(pv.predicted_sample / s.rate, 3),
               "seconds_until_target": round((pv.predicted_sample - s.now) / s.rate, 3),
               "resulting_arrangement": pv.resolved.model_dump(),
               "operations": [o.model_dump() for o in ops]}
        if pv.loop_source is not None:
            out["loop_source"] = {"bars": pv.loop_source.bars, "first_bar": pv.loop_source.first_bar,
                                  "last_bar": pv.loop_source.first_bar + pv.loop_source.bars - 1}
        self._emit(session_id, "preview.created", {"command_id": command_id, "preview_id": pv.preview_id,
                                                   "target_bar": pv.target_bar,
                                                   "operations": out["operations"]})
        return out

    def _resolve(self, eng: EngineSession, ops, tgt: Target, ref: int) -> dict:
        """Runs on the engine thread: consistent snapshot, no mutation."""
        arr = eng.arrangement
        updates: dict = {}
        loop_src = None
        stop_loop = False
        kinds = [type(o) for o in ops]
        if StartLoop in kinds and StopLoop in kinds:
            return err("invalid_operations", "cannot start and stop a loop in one plan")
        if len(set(kinds) - {SetGain}) != len([k for k in kinds if k is not SetGain]):
            return err("invalid_operations", "duplicate operation type in one plan")
        stems = [o.stem for o in ops if isinstance(o, SetGain)]
        if len(stems) != len(set(stems)):
            return err("invalid_operations", "two gain changes for the same stem")
        for op in ops:
            if isinstance(op, SetGain):
                if (op.gain_db is None) == (op.delta_db is None):
                    return err("invalid_operations", "set_gain needs exactly one of gain_db or delta_db")
                cur = updates.get(GAIN_FIELD[op.stem], arr.gain_db(op.stem))
                new = op.gain_db if op.gain_db is not None else cur + op.delta_db
                if not GAIN_MIN_DB <= new <= GAIN_MAX_DB:
                    return err("gain_out_of_range", f"{op.stem} would be {new:+.1f} dB; allowed "
                               f"{GAIN_MIN_DB:.0f}..{GAIN_MAX_DB:+.0f} dB", requested_db=new,
                               current_db=cur)
                updates[GAIN_FIELD[op.stem]] = round(new, 2)
            elif isinstance(op, SetDrumIntensity):
                if (op.level is None) == (op.step is None):
                    return err("invalid_operations", "set_drum_intensity needs exactly one of level or step")
                if op.level is not None:
                    updates["drums"] = op.level
                else:
                    i = DRUM_LEVEL_ORDER.index(arr.drums) + op.step
                    if not 0 <= i < len(DRUM_LEVEL_ORDER):
                        return err("intensity_out_of_range", f"drums are already '{arr.drums}'",
                                   current=arr.drums, levels=DRUM_LEVEL_ORDER)
                    updates["drums"] = DRUM_LEVEL_ORDER[i]
            elif isinstance(op, SetBassStyle):
                if eng.loop is not None:
                    return err("unsupported_while_looping", "bass style is fixed while a loop plays")
                updates["bass"] = op.style
            elif isinstance(op, RecallArrangement):
                hist = {h["arrangement_id"]: h for h in eng.arr_history}
                if op.arrangement_id not in hist:
                    return err("unknown_arrangement", f"no arrangement {op.arrangement_id}",
                               known=list(hist)[-10:])
                rec = hist[op.arrangement_id]["arrangement"]
                if eng.loop is not None and rec["bass"] != arr.bass:
                    return err("unsupported_while_looping", "bass style is fixed while a loop plays")
                updates.update(rec)
            elif isinstance(op, StartLoop):
                if eng.loop is not None:
                    return err("already_looping", "a loop is already playing", loop_id=eng.loop.loop_id)
                bars = [b for b in eng.complete_bars(ref) if not b.loop]
                if len(bars) < op.bars:
                    return err("insufficient_history", f"only {len(bars)} complete bars available",
                               available=len(bars), requested=op.bars)
                chosen = bars[-op.bars:]
                for a, b in zip(chosen, chosen[1:]):
                    if a.end != b.start or a.grid_version != b.grid_version:
                        return err("insufficient_history", "those bars are not one continuous stretch "
                                   "on a stable grid", available=0, requested=op.bars)
                loop_src = LoopSource(bars=op.bars, first_bar=chosen[0].number, start_sample=chosen[0].start,
                                      end_sample=chosen[-1].end, bar_starts=tuple(b.start for b in chosen))
            elif isinstance(op, StopLoop):
                if eng.loop is None or eng.loop.stop_at is not None:
                    return err("not_looping", "no loop is playing")
                stop_loop = True
        try:
            resolved = arr.model_copy(update=updates)
            resolved = Arrangement.model_validate(resolved.model_dump())
        except ValidationError as exc:
            return err("invalid_operations", str(exc))
        if not eng.grid.locked and eng.loop is None:
            return err("grid_unlocked", "no steady beat yet; bar-relative changes need a locked grid")
        nxt = eng.next_feasible_bar()
        if nxt is None:
            return err("grid_unlocked", "the bar grid is not available right now")
        if tgt.when == "bar":
            pred = eng.predict_bar_start(tgt.bar) if tgt.bar is not None else None
            if tgt.bar is None or pred is None or tgt.bar < nxt[0]:
                return err("too_late", f"bar {tgt.bar} is too soon; the next feasible bar is {nxt[0]}",
                           next_feasible_bar=nxt[0])
            target_bar, predicted = tgt.bar, pred
        else:
            target_bar, predicted = nxt
        if loop_src is not None and loop_src.start_sample < predicted - len(eng.ring) + eng.config.lookahead:
            return err("history_evicted", "those bars would be gone from the loop buffer by then")
        return {"ok": True, "resolved": resolved, "loop_source": loop_src, "stop_loop": stop_loop,
                "target_bar": target_bar, "predicted_sample": predicted, "arr_version": eng.arr_version,
                "grid_version": eng.grid.version, "epoch": eng.epoch,
                "expires_at_sample": predicted - eng.config.lookahead}

    # --------------------------------------------------------------- schedule
    def schedule_plan(self, preview_id: str, command_id: str) -> dict:
        pv = self.previews.get(preview_id)
        if pv is None:
            return err("unknown_preview", "no such preview")
        if pv.command_id != command_id:
            return err("preview_command_mismatch", "this preview belongs to another command")
        rec = self.commands.get(command_id)
        with self._lock:
            if pv.scheduled is not None:
                return {**pv.scheduled, "duplicate": True}
            if rec is not None and rec.plan_id is not None:
                return err("duplicate_command_conflict", "this command already scheduled a different plan",
                           plan_id=rec.plan_id)
        rec, e = self._active(command_id, pv.session_id)
        if e:
            return e
        if rec.nonce != pv.nonce:
            return err("command_inactive", "preview is from an older turn")
        if self.clock_ns() - pv.created_ns > PREVIEW_TTL_S * 1e9:
            return err("preview_expired", "preview older than its time limit")
        s = self._session(pv.session_id)
        plan = ArrangementPlan(plan_id=self._new_id("p"), command_id=command_id, session_id=pv.session_id,
                               epoch=pv.epoch, expected_arrangement_version=pv.expected_arr_version,
                               beat_grid_version=pv.grid_version, target_bar=pv.target_bar,
                               predicted_target_sample=pv.predicted_sample, expires_at_sample=pv.expires_at_sample,
                               operations=pv.operations, resolved=pv.resolved, loop_source=pv.loop_source,
                               stop_loop=pv.stop_loop, origin=rec.source)
        res = s.post("submit", plan).result(timeout=ENGINE_TIMEOUT_S)
        out = {"ok": res["status"] == "scheduled", **res,
               "target_s": round(res.get("predicted_target_sample", pv.predicted_sample) / s.rate, 3)}
        with self._lock:
            pv.scheduled = out
            if out["ok"]:
                rec.plan_id = plan.plan_id
                rec.status = "scheduled"
                self._stage(rec, "scheduled")
            else:
                out["error"] = res.get("reason")
        self._emit(pv.session_id, "schedule.result", {"command_id": command_id, "plan_id": plan.plan_id,
                                                      "status": res["status"], "reason": res.get("reason")})
        return out

    def get_plan_status(self, plan_id: str, command_id: str | None = None) -> dict:
        if (e := self.note_tool_call(command_id)) is not None:
            return e
        for s in self.sessions.values():
            def q(eng: EngineSession):
                p = eng.plans.get(plan_id)
                if p is None:
                    return None
                return {"plan_id": p.plan_id, "status": p.status.value, "reason": p.reason,
                        "target_bar": p.target_bar, "committed_target_sample": p.committed_target_sample,
                        "actual_sample": p.actual_sample, "command_id": p.command_id}
            got = self._q(s, q)
            if got is not None:
                return {"ok": True, **got}
        return err("unknown_plan", "no such plan")

    def cancel_plan(self, session_id: str, plan_id: str, command_id: str | None = None) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        if (e := self.note_tool_call(command_id)) is not None:
            return e
        res = s.post("cancel", plan_id).result(timeout=ENGINE_TIMEOUT_S)
        if res["status"] == "cancelled":
            for rec in self.commands.values():
                if rec.plan_id == plan_id:
                    rec.status = "cancelled"
            if command_id in self.commands:
                self.finish_command(command_id, "cancelled", f"cancelled {plan_id}")
        self._emit(session_id, "cancel.result", {"plan_id": plan_id, "status": res["status"]})
        return {"ok": res["status"] == "cancelled", **res}

    def latest_pending_plan(self, session_id: str) -> str | None:
        s = self._session(session_id)
        if s is None:
            return None
        pend = s.snapshot()["pending_plans"]
        return pend[-1] if pend else None

    # ------------------------------------------------------- local controls
    def stop(self, session_id: str, what: str = "accompaniment", command_id: str | None = None) -> dict:
        """Immediate local control; never depends on a model or broker."""
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        kind = "stop_accompaniment" if what == "accompaniment" else "stop_playback"
        res = s.post(kind).result(timeout=ENGINE_TIMEOUT_S)
        if command_id in self.commands:
            self.finish_command(command_id, "applied", f"stopped the {'band' if kind == 'stop_accompaniment' else 'playback'}")
        return {"ok": True, **res}

    def resume_accompaniment(self, session_id: str) -> dict:
        s = self._session(session_id)
        if s is None:
            return err("unknown_session", "no such session")
        return s.post("resume_accompaniment").result(timeout=ENGINE_TIMEOUT_S)
