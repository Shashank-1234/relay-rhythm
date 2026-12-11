"""Consumer groups over relay.session.v1 with durable, idempotent output.

Order per message: process -> write output to SQLite with a unique key
(run_id, event_id) using INSERT OR IGNORE -> commit the SQLite transaction
-> only then commit the Kafka offset (synchronously). Auto-commit is off.
A crash between the two commits re-delivers messages whose output already
exists; the unique key turns that into a no-op (duplicate delivery, no
duplicate effect). On partition revocation only processed offsets are
committed.

Groups used: `telemetry-v1` (per-type counts, applied-plan timing) and
`replay-archive-v1` (full event archive). Benchmark replays use unique
run-specific group ids or explicit partition/offset assignments.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaError, TopicPartition

from .kafka import SESSION_TOPIC


class DurableStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path, isolation_level=None, check_same_thread=False)
        self.db.execute("pragma journal_mode=wal")
        self.db.execute("""create table if not exists events (run_id text, event_id text, session_id text,
                           seq integer, type text, partition integer, offset integer, body text,
                           primary key (run_id, event_id))""")
        self.db.execute("""create table if not exists effects (run_id text, effect_key text, event_id text,
                           primary key (run_id, effect_key))""")

    def write(self, run_id: str, rec: dict, partition: int, offset: int, effect_key: str | None) -> bool:
        """Returns True if this was new output (not a duplicate)."""
        self.db.execute("begin immediate")
        cur = self.db.execute("insert or ignore into events values (?,?,?,?,?,?,?,?)",
                              (run_id, rec["event_id"], rec["session_id"], rec["seq"], rec["type"], partition,
                               offset, json.dumps(rec)))
        new = cur.rowcount == 1
        if new and effect_key:
            self.db.execute("insert or ignore into effects values (?,?,?)", (run_id, effect_key, rec["event_id"]))
        self.db.execute("commit")
        return new

    def events(self, run_id: str, session_id: str | None = None) -> list[dict]:
        q = "select body from events where run_id=?" + (" and session_id=?" if session_id else "") + " order by seq"
        args = (run_id, session_id) if session_id else (run_id,)
        return [json.loads(r[0]) for r in self.db.execute(q, args)]

    def counts(self, run_id: str) -> dict:
        return dict(self.db.execute("select type, count(*) from events where run_id=? group by type", (run_id,)))


def effect_key(rec: dict) -> str | None:
    """Events whose *effect* must happen at most once (e.g. an applied plan)."""
    if rec["type"] == "plan.applied":
        return f"applied:{rec['payload']['plan_id']}"
    return None


class GroupConsumer:
    def __init__(self, group_id: str, store: DurableStore, run_id: str | None = None,
                 bootstrap: str = "127.0.0.1:9092", topic: str = SESSION_TOPIC, from_beginning: bool = True,
                 crash_after_write_before_commit: int | None = None):
        self.group_id = group_id
        self.run_id = run_id or group_id
        self.store = store
        self.topic = topic
        self.crash_after = crash_after_write_before_commit
        self.processed = 0
        self.duplicates = 0
        self.consumer = Consumer({"bootstrap.servers": bootstrap, "group.id": group_id,
                                  "enable.auto.commit": False, "auto.offset.reset": "earliest" if from_beginning
                                  else "latest", "session.timeout.ms": 6000,
                                  "enable.partition.eof": True})
        self._pending: dict[int, int] = {}
        self.assigned_at: float | None = None
        self.consumer.subscribe([topic], on_assign=self._on_assign, on_revoke=self._on_revoke)

    def _on_assign(self, consumer, partitions):
        self.assigned_at = time.monotonic()

    def _on_revoke(self, consumer, partitions):
        self.commit()

    def commit(self) -> None:
        if self._pending:
            tps = [TopicPartition(self.topic, p, o + 1) for p, o in self._pending.items()]
            self.consumer.commit(offsets=tps, asynchronous=False)
            self._pending.clear()

    def run(self, idle_s: float = 3.0, max_s: float = 60.0, stop_when=None) -> dict:
        start = time.monotonic()
        last_msg = time.monotonic()
        while time.monotonic() - start < max_s:
            msg = self.consumer.poll(0.2)
            if self.assigned_at is None:
                last_msg = time.monotonic()      # idle time counts only once partitions are assigned
            if msg is None:
                if time.monotonic() - max(last_msg, self.assigned_at or 0) > idle_s:
                    break
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    if time.monotonic() - max(last_msg, self.assigned_at or 0) > idle_s:
                        break
                    continue
                raise RuntimeError(msg.error())
            last_msg = time.monotonic()
            rec = json.loads(msg.value())
            new = self.store.write(self.run_id, rec, msg.partition(), msg.offset(), effect_key(rec))
            self.processed += 1
            self.duplicates += 0 if new else 1
            if self.crash_after is not None and self.processed >= self.crash_after:
                # Simulated crash: output is durable, offset is not committed.
                self.consumer.close()
                raise SystemExit("simulated crash after durable write, before offset commit")
            self._pending[msg.partition()] = msg.offset()
            self.commit()
            if stop_when and stop_when(self):
                break
        self.commit()
        return {"group": self.group_id, "processed": self.processed, "duplicates": self.duplicates}

    def close(self) -> None:
        try:
            self.commit()
        finally:
            self.consumer.close()


def read_partitions(assignments: list[tuple[int, int, int]], bootstrap: str = "127.0.0.1:9092",
                    topic: str = SESSION_TOPIC, timeout_s: float = 20.0) -> list[tuple[int, int, dict]]:
    """Read explicit [start, end) offset ranges per partition (frozen
    manifest replay). No group, no commits."""
    c = Consumer({"bootstrap.servers": bootstrap, "group.id": f"assign-{time.time_ns()}",
                  "enable.auto.commit": False, "enable.partition.eof": True})
    c.assign([TopicPartition(topic, p, s if s >= 0 else OFFSET_BEGINNING) for p, s, _ in assignments])
    want = {p: e for p, _, e in assignments}
    out = []
    done = set(p for p, s, e in assignments if e <= s)
    deadline = time.monotonic() + timeout_s
    while len(done) < len(want) and time.monotonic() < deadline:
        msg = c.poll(0.2)
        if msg is None or (msg.error() and msg.error().code() == KafkaError._PARTITION_EOF):
            continue
        if msg.error():
            raise RuntimeError(msg.error())
        if msg.offset() < want[msg.partition()]:
            out.append((msg.partition(), msg.offset(), json.loads(msg.value())))
        if msg.offset() + 1 >= want[msg.partition()]:
            done.add(msg.partition())
    c.close()
    return out
