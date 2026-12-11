"""False-activation suite over the negative corpus (no command intended).

unarmed: PTT not pressed. The clip goes through the same voice entry point
with armed=False; the provider connection factory raises if touched, so a
provider request is impossible to miss. Mutations are counted from journal
events.
armed: PTT pressed on non-command speech / music / mixes; the clip is
streamed to the Live model through MCP. Any scheduled plan, applied plan or
band stop caused by the clip counts as a false activation.

    uv run python -m relay_rhythm.eval.negatives --mode unarmed
    uv run python -m relay_rhythm.eval.negatives --mode armed --run-id neg-armed-r1
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from ..adapters.wav import read_wav
from .runner import Rig, wait_engine

COMMAND_AT = 14.0


def mutations(events: list[dict], cmd_id: str, ref: int | None) -> dict:
    sched = [e for e in events if e["type"] == "plan.scheduled" and e["payload"]["command_id"] == cmd_id]
    pids = {e["payload"]["plan_id"] for e in sched}
    applied = [e for e in events if e["type"] == "plan.applied" and e["payload"]["plan_id"] in pids]
    stops = [e for e in events if e["type"] == "local.stop_accompaniment" and ref is not None and e["sample_index"] >= ref]
    return {"scheduled": len(sched), "applied": len(applied), "stops": len(stops),
            "false_activation": bool(sched or stops)}


def run_clip(rig: Rig, clip: dict, mode: str, rep: int) -> dict:
    sid = f"{clip['clip_id']}-{mode}-r{rep}"
    rig.host.create_session("demo", mode="paced", tail_s=10, session_id=sid)
    h = rig.host.get(sid)
    h.session.post("resume").result(timeout=5)
    pcm, rate = read_wav(Path("runs/voices/negatives") / f"{clip['clip_id']}.wav")
    pcm16 = (np.clip(pcm, -1, 1) * 32767).astype(np.int16)
    cmd_id = f"{sid}:cmd"
    wait_engine(h.session, COMMAND_AT - 3)
    if mode == "unarmed":
        wait_engine(h.session, COMMAND_AT)
        res = rig.agent.run_utterance(sid, pcm16, cmd_id, None, armed=False)
    else:
        res = rig.agent.run_utterance(sid, pcm16, cmd_id, None, True,
                                      before_press=lambda: wait_engine(h.session, COMMAND_AT))
    wait_engine(h.session, COMMAND_AT + 12)
    h.runner.stop()
    h.session.perception.stop()
    time.sleep(0.05)
    events = list(rig.events.get(sid, []))
    rec = next((e for e in events if e["type"] == "command.received" and e["payload"]["command_id"] == cmd_id), None)
    m = mutations(events, cmd_id, rec["payload"]["reference_sample"] if rec else None)
    fin = [e["payload"]["status"] for e in events if e["type"] == "command.finished" and e["payload"]["command_id"] == cmd_id]
    res.pop("usage_snapshots", None)
    return {"clip_id": clip["clip_id"], "stratum": clip["stratum"], "seconds": clip["seconds"], "mode": mode,
            "provider_request": res.get("provider_request"), "command_created": rec is not None,
            "status": fin[-1] if fin else None, **m, "result": res, "events": events}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["unarmed", "armed"], required=True)
    ap.add_argument("--run-id")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--live-model", default=os.environ.get("RELAY_LIVE_MODEL", "gemini-4-live"))
    ap.add_argument("--subcap", type=float)
    a = ap.parse_args(argv)
    clips = json.loads(Path("eval/manifests/voices.json").read_text())["negatives"]
    run_id = a.run_id or f"neg-{a.mode}-r{a.rep}"
    out = Path("runs/eval") / run_id
    (out / "clips").mkdir(parents=True, exist_ok=True)
    ledger = None
    if a.mode == "armed":
        from ..budget.ledger import SpendLedger
        ledger = SpendLedger()
        rig = Rig(out, "C", live_model=a.live_model, ledger=ledger, run_id=run_id, use_note_model=False,
                  subcap=(a.subcap, run_id if a.subcap else None))
    else:
        from ..agents.backends import DirectBackend
        from ..agents.live_adapter import LiveAgent
        rig = Rig(out, "A", use_note_model=False)

        def forbidden():
            raise AssertionError("provider connection attempted while PTT unarmed")
        rig.agent = LiveAgent(a.live_model, DirectBackend(rig.host.service), rig.host.service, connect=forbidden)
    done = {p.stem for p in (out / "clips").glob("*.json")}

    def one(c):
        try:
            r = run_clip(rig, c, a.mode, a.rep)
        except Exception as exc:
            r = {"clip_id": c["clip_id"], "stratum": c["stratum"], "seconds": c["seconds"], "mode": a.mode,
                 "error": repr(exc), "false_activation": None}
        (out / "clips" / f"{c['clip_id']}.json").write_text(json.dumps(r, default=str))
        print(c["clip_id"], r.get("false_activation"), r.get("status"), r.get("error", ""), flush=True)
        return r
    try:
        with ThreadPoolExecutor(a.workers) as ex:
            list(ex.map(one, [c for c in clips if c["clip_id"] not in done]))
    finally:
        rig.close()
    rows = [json.loads(p.read_text()) for p in sorted((out / "clips").glob("*.json"))]
    strata: dict = {}
    for r in rows:
        s = strata.setdefault(r["stratum"], {"clips": 0, "false_activations": 0, "errors": 0, "minutes": 0.0})
        s["clips"] += 1
        s["false_activations"] += bool(r.get("false_activation"))
        s["errors"] += r.get("false_activation") is None
        s["minutes"] = round(s["minutes"] + r["seconds"] / 60, 3)
    summ = {"run_id": run_id, "mode": a.mode, "clips": len(rows),
            "false_activations": sum(bool(r.get("false_activation")) for r in rows),
            "errors": sum(r.get("false_activation") is None for r in rows),
            "provider_requests": sum(bool(r.get("provider_request")) for r in rows),
            "minutes": round(sum(r["seconds"] for r in rows) / 60, 3), "by_stratum": strata,
            "cost_usd": round(sum((r.get("result") or {}).get("cost_usd", 0) or 0 for r in rows), 6),
            "live_model": a.live_model if a.mode == "armed" else None}
    (out / "summary.json").write_text(json.dumps(summ, indent=1))
    print(json.dumps(summ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
