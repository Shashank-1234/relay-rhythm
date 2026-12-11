import json

from relay_rhythm.events.journal import Journal, read_journal


def test_sequence_is_per_session_and_continues_after_restart(tmp_path):
    p = tmp_path / "j.jsonl"
    j = Journal(p)
    for i in range(5):
        j.emit("a", "x", {"i": i})
        j.emit("b", "x", {"i": i})
    j.close()
    j2 = Journal(p)
    j2.emit("a", "y", {})
    j2.close()
    recs = read_journal(p, "a")
    assert [r["seq"] for r in recs] == [1, 2, 3, 4, 5, 6]
    assert recs[-1]["event_id"] == "a:6" and recs[0]["schema_version"] == 1


def test_full_queue_records_gap_and_incomplete(tmp_path):
    p = tmp_path / "j.jsonl"
    j = Journal(p, maxsize=1)
    j._stop.set()            # writer drains only at close: fill the queue
    ok = [j.emit("a", "x", {}) for _ in range(5)]
    assert ok.count(False) >= 3
    j._stop.clear()
    j.close()
    types = [r["type"] for r in read_journal(p)]
    assert "journal.gap" in types
    gap = next(r for r in read_journal(p) if r["type"] == "journal.gap")
    assert gap["payload"]["session_incomplete"] is True


def test_torn_last_line_is_ignored(tmp_path):
    p = tmp_path / "j.jsonl"
    p.write_text(json.dumps({"session_id": "a", "seq": 3, "type": "x"}) + "\n{\"session_id\": \"a\", \"se")
    j = Journal(p)
    j.emit("a", "y", {})
    j.close()
    assert read_journal(p)[-1]["seq"] == 4
