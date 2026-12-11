import hashlib

import numpy as np

from relay_rhythm.control.keyword import run_keyword
from relay_rhythm.control.service import CommandService
from relay_rhythm.engine.runner import EngineRunner
from relay_rhythm.engine.session import EngineConfig, EngineSession
from relay_rhythm.engine.source import ArraySource
from relay_rhythm.events.journal import Journal, read_journal
from relay_rhythm.events.replay import compare, dedup_and_check, replay_engine
from relay_rhythm.fixtures.synth import LIBRARY, render_performance

RATE = 44100


def record_session(tmp_path, fid="steady_100", script=(), cfg=None):
    audio, _ = render_performance(LIBRARY[fid])
    j = Journal(tmp_path / "j.jsonl")
    cfg = cfg or EngineConfig(use_note_model=False, tail_s=10)
    s = EngineSession("orig", ArraySource(audio, RATE), cfg, sink=j.sink_for("orig"))
    svc = CommandService(sink=lambda sid, k, p: j.emit(sid, k, p))
    svc.register(s)
    run = EngineRunner(s, "offline").start()
    for at, text in script:
        run.advance_to(int(at * RATE))
        run_keyword(svc, "orig", text)
    run.run_to_end()
    run.stop()
    j.close()
    pcm = np.clip(np.round(s.mix() * 32767), -32768, 32767).astype("<i2")
    return audio, read_journal(tmp_path / "j.jsonl", "orig"), hashlib.sha256(pcm.tobytes()).hexdigest(), cfg


SCRIPT = [(13, "drums quieter"), (19, "loop the last four bars"), (21, "bass louder"),
          (21.5, "cancel that"), (30, "stop the loop"), (36, "make the drums busier"), (44, "stop")]


def test_deterministic_engine_replay_matches_trace_and_pcm(tmp_path):
    audio, events, mix_sha, cfg = record_session(tmp_path, script=SCRIPT)
    events, checks = dedup_and_check(events)
    assert checks["gaps"] == [] and checks["duplicates_dropped"] == 0
    rep = replay_engine(audio, events, cfg)
    res = compare(events, rep, mix_sha)
    assert res["trace_match"], res.get("difference")
    assert res["pcm_match"]
    kinds = [r["input"] for r in rep["input_results"]]
    assert "submit" in kinds and "cancel" in kinds and "stop_accompaniment" in kinds


def test_replay_detects_tampering(tmp_path):
    audio, events, mix_sha, cfg = record_session(tmp_path, script=SCRIPT[:2])
    for e in events:
        if e["type"] == "plan.scheduled":
            e["payload"]["resolved"]["drum_gain_db"] = -20.0
    rep = replay_engine(audio, events, cfg)
    assert not compare(events, rep, mix_sha)["pcm_match"]


def test_dedup_and_gap_detection():
    ev = [{"event_id": f"s:{i}", "seq": i, "type": "x"} for i in (1, 2, 2, 3, 5)]
    out, chk = dedup_and_check(ev)
    assert chk["duplicates_dropped"] == 1 and chk["gaps"] == [4] and len(out) == 4

