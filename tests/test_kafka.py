"""Real-broker integration tests (docker compose up -d). Opt in: pytest -m kafka"""

import time

import numpy as np
import pytest

from relay_rhythm.control.keyword import run_keyword
from relay_rhythm.control.service import CommandService
from relay_rhythm.engine.runner import EngineRunner
from relay_rhythm.engine.session import EngineConfig, EngineSession
from relay_rhythm.engine.source import ArraySource
from relay_rhythm.events.consumer import DurableStore, GroupConsumer
from relay_rhythm.events.journal import Journal, read_journal
from relay_rhythm.events.kafka import KafkaPublisher, broker_up
from relay_rhythm.events.replay import compare, dedup_and_check, replay_engine
from relay_rhythm.fixtures.synth import LIBRARY, render_performance

pytestmark = pytest.mark.kafka
BOOT = "127.0.0.1:9092"


@pytest.fixture(scope="module", autouse=True)
def need_broker():
    if not broker_up(BOOT):
        pytest.skip("broker not running")


def recorded(tmp_path, sid):
    audio, _ = render_performance(LIBRARY["steady_100"])
    pub = KafkaPublisher(BOOT, checkpoint=tmp_path / "ck.json")
    j = Journal(tmp_path / "j.jsonl", publisher=pub)
    cfg = EngineConfig(use_note_model=False, tail_s=6)
    s = EngineSession(sid, ArraySource(audio, 44100), cfg, sink=j.sink_for(sid))
    svc = CommandService(sink=lambda x, k, p: j.emit(x, k, p))
    svc.register(s)
    r = EngineRunner(s, "offline").start()
    for at, text in [(13, "drums quieter"), (19, "loop the last two bars"), (27, "stop the loop")]:
        r.advance_to(int(at * 44100))
        run_keyword(svc, sid, text)
    r.run_to_end()
    r.stop()
    j.close()
    pcm = np.clip(np.round(s.mix() * 32767), -32768, 32767).astype("<i2")
    import hashlib
    return audio, cfg, read_journal(tmp_path / "j.jsonl", sid), hashlib.sha256(pcm.tobytes()).hexdigest(), pub


def test_two_groups_consume_independently_and_broker_replay(tmp_path):
    sid = f"k{time.time_ns()}"
    audio, cfg, journal, mix_sha, pub = recorded(tmp_path, sid)
    assert pub.high_water(sid) == len(journal) > 50          # every event acknowledged
    store = DurableStore(tmp_path / "out.sqlite")
    runs = {}
    for g in (f"telemetry-v1-{sid}", f"replay-archive-v1-{sid}"):
        c = GroupConsumer(g, store, run_id=g, bootstrap=BOOT)
        runs[g] = c.run(idle_s=3)
        c.close()
        got = store.events(g, sid)
        assert len(got) == len(journal) and [e["seq"] for e in got] == list(range(1, len(journal) + 1))
    # Broker replay: inputs come from Kafka records, not the local journal file
    from_broker = store.events(f"replay-archive-v1-{sid}", sid)
    events, chk = dedup_and_check(from_broker)
    assert chk["gaps"] == [] and chk["events"] == len(journal)
    rep = replay_engine(audio, events, cfg)
    res = compare(events, rep, mix_sha)
    assert res["trace_match"] and res["pcm_match"]


def test_consumer_crash_before_offset_commit_has_no_duplicate_effects(tmp_path):
    sid = f"c{time.time_ns()}"
    _, _, journal, _, _ = recorded(tmp_path, sid)
    store = DurableStore(tmp_path / "out.sqlite")
    g = f"crash-{sid}"
    applied = sum(1 for e in journal if e["type"] == "plan.applied")
    c = GroupConsumer(g, store, run_id=g, bootstrap=BOOT, crash_after_write_before_commit=40)
    with pytest.raises(SystemExit):
        c.run(idle_s=3)
    c2 = GroupConsumer(g, store, run_id=g, bootstrap=BOOT)
    c2.run(idle_s=3)
    c2.close()
    rows = store.events(g, sid)
    assert len(rows) == len(journal)
    eff = store.db.execute("select count(*) from effects where run_id=?", (g,)).fetchone()[0]
    assert eff == applied
