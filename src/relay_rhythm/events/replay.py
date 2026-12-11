"""Replay modes (spec 11.5).

Deterministic engine replay: original dry PCM (by hash) + the recorded
engine *inputs* (accepted plans, user cancels, local stops, seeks, transport)
at their exact samples -> a fresh engine in its own namespace, no cloud
calls. Compared by a canonical engine-outcome trace (volatile wall-clock
fields dropped) and, when deterministic, a hash of the rendered PCM.

Broker replay: the same, but the events are read back from Kafka (retained
offsets) instead of the local journal, with dedup and sequence checks.
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

from ..engine.plans import Arrangement, ArrangementPlan, LoopSource
from ..engine.session import EngineConfig, EngineSession, Message
from ..engine.source import ArraySource

ENGINE_OUTCOMES = {"bar.started", "bar.completed", "plan.scheduled", "plan.committed", "plan.applied",
                   "plan.cancelled", "plan.rejected", "plan.late", "plan.expired", "local.stop_accompaniment",
                   "local.resume_accompaniment", "epoch.changed", "grid.changed", "grid.downbeat_shift",
                   "transport.stopped", "transport.paused", "transport.resumed", "session.finished"}
VOLATILE = {"occurred_at_utc", "monotonic_ns", "seq", "event_id", "trace_id", "session_id", "schema_version"}


def dedup_and_check(events: list[dict]) -> tuple[list[dict], dict]:
    """Drop duplicate deliveries by event_id; report sequence gaps."""
    seen, out, dups = set(), [], 0
    for e in sorted(events, key=lambda r: r["seq"]):
        if e["event_id"] in seen:
            dups += 1
            continue
        seen.add(e["event_id"])
        out.append(e)
    seqs = [e["seq"] for e in out]
    gaps = [s for a, b in zip(seqs, seqs[1:]) for s in range(a + 1, b)]
    if seqs and seqs[0] != 1:
        gaps = list(range(1, seqs[0])) + gaps
    return out, {"events": len(out), "duplicates_dropped": dups, "gaps": gaps,
                 "journal_gap_events": sum(1 for e in out if e["type"] == "journal.gap")}


def canonical_trace(events: list[dict]) -> list[dict]:
    out = []
    for e in events:
        if e["type"] not in ENGINE_OUTCOMES:
            continue
        # JSON round trip so in-memory (tuples) and journaled (lists) payloads compare equal
        p = json.loads(json.dumps({k: v for k, v in e.get("payload", {}).items() if k != "command_id"},
                                  default=str))
        if e["type"] == "grid.changed" and p.get("bpm") is not None:
            p["bpm"] = round(p["bpm"], 6)
        out.append({"type": e["type"], "sample": e.get("sample_index"), "payload": p})
    return out


def trace_hash(trace: list[dict]) -> str:
    return hashlib.sha256(json.dumps(trace, sort_keys=True, default=str).encode()).hexdigest()


def engine_inputs(events: list[dict]) -> list[dict]:
    out = []
    for e in events:
        t, p = e["type"], e.get("payload", {})
        if t == "plan.scheduled":
            out.append({"kind": "submit", "sample": e["sample_index"], "payload": p})
        elif t == "plan.cancelled" and p.get("reason") in (None, "user_cancel"):
            out.append({"kind": "cancel", "sample": e["sample_index"], "payload": p["plan_id"]})
        elif t == "local.stop_accompaniment":
            out.append({"kind": "stop_accompaniment", "sample": e["sample_index"], "payload": None})
        elif t == "local.resume_accompaniment":
            out.append({"kind": "resume_accompaniment", "sample": e["sample_index"], "payload": None})
        elif t == "epoch.changed":
            out.append({"kind": "seek", "sample": e["sample_index"], "payload": p["source_sample"]})
        elif t in ("transport.paused", "transport.resumed", "transport.stopped"):
            kind = {"transport.paused": "pause", "transport.resumed": "resume", "transport.stopped": "stop_playback"}[t]
            out.append({"kind": kind, "sample": e["sample_index"], "payload": None})
    return out


def _plan_from(p: dict, eng: EngineSession) -> ArrangementPlan:
    return ArrangementPlan(
        plan_id=p["plan_id"], command_id=p.get("command_id", "replay"), session_id=eng.session_id,
        epoch=p.get("epoch", eng.epoch), expected_arrangement_version=eng.arr_version,
        beat_grid_version=eng.grid.version, target_bar=p["target_bar"],
        predicted_target_sample=p["predicted_target_sample"], expires_at_sample=p["expires_at_sample"],
        operations=p["operations"], resolved=Arrangement(**p["resolved"]),
        loop_source=None if p.get("loop_source") is None else LoopSource(**p["loop_source"]),
        stop_loop=p.get("stop_loop", False), origin=p.get("origin", "replay"))


def replay_engine(audio: np.ndarray, events: list[dict], config: EngineConfig | None = None,
                  session_id: str = "replay") -> dict:
    out_events: list[dict] = []
    eng = EngineSession(session_id, ArraySource(audio, 44100), config or EngineConfig(),
                        sink=lambda k, p, s: out_events.append({"type": k, "sample_index": s, "payload": p}))
    inputs = engine_inputs(events)
    results = []
    for inp in inputs:
        eng.run_until(inp["sample"])
        if eng.now != inp["sample"]:
            results.append({"input": inp["kind"], "error": f"input at {inp['sample']} not on a block boundary "
                                                           f"(engine at {eng.now})"})
            continue
        payload = _plan_from(inp["payload"], eng) if inp["kind"] == "submit" else inp["payload"]
        results.append({"input": inp["kind"], "result": eng._handle(Message(inp["kind"], payload, None))})
    eng.run_to_end()
    mix = eng.mix()
    pcm = np.clip(np.round(mix * 32767), -32768, 32767).astype("<i2")
    return {"events": out_events, "trace": canonical_trace(out_events), "inputs": len(inputs),
            "input_results": results, "mix_sha256": hashlib.sha256(pcm.tobytes()).hexdigest(),
            "applied": list(eng.applied_log)}


def compare(original_events: list[dict], replay: dict, original_mix_sha256: str | None = None) -> dict:
    a, b = canonical_trace(original_events), replay["trace"]
    first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
    if first_diff is None and len(a) != len(b):
        first_diff = min(len(a), len(b))
    res = {"trace_match": a == b, "original_trace_sha256": trace_hash(a), "replay_trace_sha256": trace_hash(b),
           "trace_events": len(a), "first_difference": first_diff}
    if original_mix_sha256 is not None:
        res["pcm_match"] = original_mix_sha256 == replay["mix_sha256"]
    if first_diff is not None and first_diff < min(len(a), len(b)):
        res["difference"] = {"original": a[first_diff], "replay": b[first_diff]}
    return res
