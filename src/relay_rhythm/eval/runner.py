"""Paced (real-time) scenario runner for arms A (keyword), B (text LLM via
MCP), C (Gemini Live voice via MCP). Every arm runs the same fixture, setup
steps, engine and time rules; each case gets a fresh session.

    uv run python -m relay_rhythm.eval.runner --split dev --arm A
    uv run python -m relay_rhythm.eval.runner --split final --arm C --run-id final-C-r1

Raw per-case records go to runs/eval/<run_id>/ (git-ignored); the summary
JSON is what docs cite. Completed cases are skipped on resume (no rebilling).
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ..adapters.wav import read_wav
from ..control.keyword import run_keyword
from ..events.journal import read_journal
from ..web.host import Host
from ..web.server import BackgroundServer
from .grader import grade

RATE = 44100
ARMS = {"A": "keyword", "B": "text_llm", "C": "voice"}


class Rig:
    def __init__(self, out: Path, arm: str, publisher=None, text_model: str | None = None,
                 live_model: str | None = None, ledger=None, run_id: str = "eval", use_note_model: bool = True,
                 subcap: tuple[float | None, str | None] = (None, None)):
        self.out = out
        self.arm = arm
        self.host = Host(out / "host", publisher=publisher, use_note_model=use_note_model)
        self.events: dict[str, list] = {}
        self._lock = threading.Lock()
        self.host.journal.listeners.append(self._collect)
        self.server = None
        self.agent = None
        if arm in ("B", "C"):
            from ..agents.backends import McpBackend
            from ..control.mcp_client import McpBridge
            self.server = BackgroundServer(self.host).start()
            self.bridge = McpBridge(self.server.url, self.host.token).start()
            backend = McpBackend(self.bridge)
            if arm == "B":
                from ..agents.text_adapter import GeminiTextModel, TextAgent
                self.agent = TextAgent(GeminiTextModel(text_model), backend, self.host.service, ledger,
                                       run_id=run_id, recorder=[])
            else:
                from ..agents.live_adapter import LiveAgent
                self.agent = LiveAgent(live_model, backend, self.host.service, ledger, run_id=run_id,
                                       subcap_usd=subcap[0], subcap_prefix=subcap[1])

    def _collect(self, rec: dict) -> None:
        with self._lock:
            self.events.setdefault(rec["session_id"], []).append(rec)

    def close(self) -> None:
        if self.server:
            self.bridge.close()
            self.server.stop()
        self.host.close()


def wait_engine(session, seconds: float, timeout: float = 120.0) -> None:
    target = int(seconds * RATE)
    t_end = time.monotonic() + timeout
    while session.now < target and not session.finished:
        if time.monotonic() > t_end:
            raise TimeoutError(f"engine stuck at {session.now / RATE:.2f}s waiting for {seconds}s")
        time.sleep(0.002)


def run_setup(rig: Rig, sid: str, step: dict, setup_id: str) -> dict:
    svc = rig.host.service
    if step["do"] == "keyword":
        return run_keyword(svc, sid, step["text"], setup_id)
    rec = svc.begin_command(sid, "<setup>", "setup", setup_id)
    pv = svc.preview_plan(sid, setup_id, step["ops"], None)
    if not pv.get("ok"):
        return pv
    if step["bars_ahead"]:
        pv = svc.preview_plan(sid, setup_id, step["ops"], {"when": "bar", "bar": pv["target_bar"] + step["bars_ahead"]})
        if not pv.get("ok"):
            return pv
    return svc.schedule_plan(pv["preview_id"], setup_id) | {"command": rec.get("command_id")}


def run_case(rig: Rig, case: dict, rep: int, voice_dir: Path | None) -> dict:
    sid = f"{case['case_id']}-{rig.arm}-r{rep}"
    info = rig.host.create_session(case["fixture"], mode="paced", tail_s=18, session_id=sid)
    h = rig.host.get(sid)
    t_play = time.monotonic_ns()
    h.session.post("resume").result(timeout=5)
    setup_ids, setup_results = [], []
    for i, step in enumerate(case["setup"]):
        wait_engine(h.session, step["at"])
        sid_setup = f"{sid}:setup{i}"
        setup_ids.append(sid_setup)
        setup_results.append(run_setup(rig, sid, step, sid_setup))
    cmd_id = f"{sid}:cmd"
    text = case["command"]["text"]
    at = case["command"]["at"]
    result: dict = {}
    if rig.arm == "A":
        wait_engine(h.session, at)
        result = run_keyword(rig.host.service, sid, text, cmd_id)
    elif rig.arm == "B":
        wait_engine(h.session, at)
        result = rig.agent.run_command(sid, text, cmd_id)
    else:
        pcm, rate = read_wav(voice_dir / f"{case['case_id']}.wav")
        assert rate == 16000
        import numpy as np
        pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
        wait_engine(h.session, max(0.0, at - 3.0))          # connect ahead: warm session at PTT time
        result = rig.agent.run_utterance(sid, pcm16, cmd_id, None, True,
                                         before_press=lambda: wait_engine(h.session, at))
    t_cmd_done = time.monotonic_ns()
    wait_engine(h.session, case["end_at"], timeout=180)
    stats = h.runner.stats() if hasattr(h.runner, "stats") else {}
    h.runner.stop()
    h.session.perception.stop()
    time.sleep(0.05)
    events = list(rig.events.get(sid, []))
    g = grade(case, events, cmd_id, setup_ids, lookahead=h.session.config.lookahead)
    applied = [e for e in events if e["type"] == "plan.applied" and e["payload"]["command_id"] == cmd_id]
    scheduled = [e for e in events if e["type"] == "plan.scheduled" and e["payload"]["command_id"] == cmd_id]
    timing = {"play_ns": t_play, "command_done_ns": t_cmd_done,
              "scheduled_event_ns": scheduled[0]["monotonic_ns"] if scheduled else None,
              "applied_event_ns": applied[0]["monotonic_ns"] if applied else None,
              "applied_minus_target_samples": [e["payload"]["actual_sample"] - e["payload"]["committed_target_sample"]
                                               for e in applied]}
    raw = {"case_id": case["case_id"], "arm": rig.arm, "rep": rep, "session": info, "setup_results": setup_results,
           "command_id": cmd_id, "result": result, "timing": timing, "grade": g, "runner_stats": stats,
           "events": events}
    return raw


def summarize(rows: list[dict]) -> dict:
    from .metrics import wilson
    n = len(rows)
    k = sum(r["grade"]["success"] for r in rows)
    cats: dict = {}
    for r in rows:
        c = cats.setdefault(r["grade"].get("category", "?"), [0, 0])
        c[0] += r["grade"]["success"]
        c[1] += 1
    lo, hi = wilson(k, n)
    return {"n": n, "success": k, "rate": round(k / n, 4) if n else None, "wilson95": [round(lo, 4), round(hi, 4)],
            "by_category": {c: {"success": v[0], "n": v[1]} for c, v in cats.items()},
            "cost_usd": round(sum(r["result"].get("cost_usd", 0) or 0 for r in rows), 6)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "final"], required=True)
    ap.add_argument("--arm", choices=list(ARMS), required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--cases", help="comma-separated case ids")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--text-model", default=os.environ.get("RELAY_TEXT_MODEL", "gemini-3.8-flash"))
    ap.add_argument("--live-model", default=os.environ.get("RELAY_LIVE_MODEL", "gemini-4-live"))
    ap.add_argument("--subcap", type=float, help="USD sub-cap for this run id (spend guard)")
    ap.add_argument("--kafka", help="mirror the journal to this broker")
    ap.add_argument("--no-notes", action="store_true")
    a = ap.parse_args(argv)
    manifest = json.loads(Path(f"eval/manifests/{a.split}.json").read_text())
    cases = manifest["cases"]
    if a.cases:
        want = set(a.cases.split(","))
        cases = [c for c in cases if c["case_id"] in want]
    run_id = a.run_id or f"{a.split}-{a.arm}-r{a.rep}"
    out = Path("runs/eval") / run_id
    (out / "cases").mkdir(parents=True, exist_ok=True)
    done = {p.stem for p in (out / "cases").glob("*.json")}
    todo = [c for c in cases if c["case_id"] not in done]
    ledger = None
    if a.arm in ("B", "C"):
        from ..budget.ledger import SpendLedger
        ledger = SpendLedger()
    publisher = None
    if a.kafka:
        from ..events.kafka import KafkaPublisher
        publisher = KafkaPublisher(a.kafka, checkpoint=out / "kafka_ack.json")
    rig = Rig(out, a.arm, publisher, a.text_model, a.live_model, ledger, run_id,
              use_note_model=not a.no_notes, subcap=(a.subcap, run_id if a.subcap else None))
    voice_dir = Path("runs/voices") / a.split
    meta = {"run_id": run_id, "split": a.split, "arm": a.arm, "rep": a.rep, "manifest_sha256": manifest["manifest_sha256"],
            "text_model": a.text_model if a.arm == "B" else None, "live_model": a.live_model if a.arm == "C" else None,
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "workers": a.workers,
            "note_model": not a.no_notes}
    if a.arm in ("B", "C"):
        from ..agents.prompt import PROMPT_SHA256
        meta["prompt_sha256"] = PROMPT_SHA256
    (out / "meta.json").write_text(json.dumps(meta, indent=1))

    def one(c):
        try:
            raw = run_case(rig, c, a.rep, voice_dir)
        except Exception as exc:          # a crashed case is a failed case, never dropped
            import traceback
            raw = {"case_id": c["case_id"], "arm": a.arm, "rep": a.rep, "result": {"error": repr(exc)},
                   "grade": {"case_id": c["case_id"], "category": c["category"], "success": False,
                             "reasons": [f"runner error: {exc!r}"], "traceback": traceback.format_exc()},
                   "events": []}
        (out / "cases" / f"{c['case_id']}.json").write_text(json.dumps(raw, default=str))
        g = raw["grade"]
        print(f"{c['case_id']:7s} {'PASS' if g['success'] else 'FAIL'} {g.get('status')} "
              f"{'' if g['success'] else json.dumps(g.get('reasons'))[:220]}", flush=True)
        return raw
    try:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            list(ex.map(one, todo))
    finally:
        rig.close()
        if publisher:
            publisher.close()
    rows = [json.loads(p.read_text()) for p in sorted((out / "cases").glob("*.json"))]
    rows = [r for r in rows if r["case_id"] in {c["case_id"] for c in cases}]
    summ = summarize(rows) | {"meta": meta, "missing": sorted({c["case_id"] for c in cases} - {r["case_id"] for r in rows})}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: summ[k] for k in ("n", "success", "rate", "wilson95", "by_category", "cost_usd")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
