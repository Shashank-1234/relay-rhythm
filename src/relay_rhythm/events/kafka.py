"""Kafka mirror of the journal (topic relay.session.v1, key = session_id, so
one session's events stay ordered within one partition).

Idempotent producer (acks=all, enable.idempotence). Every delivery report
is checkpointed per session; events the broker never acknowledged (outage,
crash, buffer full) remain in the local journal and are re-sent by
`resend_unacked` - duplicates are possible and consumers dedupe by event_id.
No exactly-once claim.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict
from pathlib import Path

from confluent_kafka import KafkaError, KafkaException, Producer
from confluent_kafka.admin import AdminClient

SESSION_TOPIC = "relay.session.v1"
EVAL_TOPIC = "relay.eval.v1"


def broker_up(bootstrap: str, timeout: float = 3.0) -> bool:
    try:
        AdminClient({"bootstrap.servers": bootstrap}).list_topics(timeout=timeout)
        return True
    except KafkaException:
        return False


class KafkaPublisher:
    def __init__(self, bootstrap: str = "127.0.0.1:9092", topic: str = SESSION_TOPIC,
                 checkpoint: str | Path | None = None, message_timeout_ms: int = 600_000):
        self.topic = topic
        self.producer = Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True, "acks": "all",
                                  "linger.ms": 5, "message.timeout.ms": message_timeout_ms,
                                  "queue.buffering.max.messages": 100_000})
        self.checkpoint = Path(checkpoint) if checkpoint else None
        self.acked: dict[str, set[int]] = defaultdict(set)
        self.failed: dict[str, set[int]] = defaultdict(set)
        self.offsets: dict[str, list] = defaultdict(list)    # session -> [(partition, offset, seq)]
        self.produced = 0
        self.errors: list[str] = []
        self._lock = threading.Lock()
        self._load()
        self._stop = threading.Event()
        self._poller = threading.Thread(target=self._poll, name="kafka-poll", daemon=True)
        self._poller.start()

    # ---------------------------------------------------------- checkpoint
    def _load(self) -> None:
        if self.checkpoint and self.checkpoint.exists():
            data = json.loads(self.checkpoint.read_text())
            for sid, seqs in data.get("acked", {}).items():
                self.acked[sid] = set(seqs)

    def save(self) -> None:
        if not self.checkpoint:
            return
        with self._lock:
            data = {"acked": {s: sorted(v) for s, v in self.acked.items()}, "saved_at": time.time()}
        tmp = self.checkpoint.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        os.replace(tmp, self.checkpoint)

    def high_water(self, session_id: str) -> int:
        """Highest seq such that every seq up to it is acknowledged."""
        s = self.acked.get(session_id, set())
        k = 0
        while k + 1 in s:
            k += 1
        return k

    # ------------------------------------------------------------- produce
    def _on_delivery(self, rec):
        def cb(err, msg):
            with self._lock:
                if err is None:
                    self.acked[rec["session_id"]].add(rec["seq"])
                    self.failed[rec["session_id"]].discard(rec["seq"])
                    self.offsets[rec["session_id"]].append((msg.partition(), msg.offset(), rec["seq"]))
                else:
                    self.failed[rec["session_id"]].add(rec["seq"])
                    self.errors.append(str(err))
        return cb

    def publish(self, rec: dict) -> bool:
        try:
            self.producer.produce(self.topic, key=rec["session_id"], value=json.dumps(rec, default=str),
                                  on_delivery=self._on_delivery(rec))
            self.produced += 1
            return True
        except BufferError:
            with self._lock:
                self.failed[rec["session_id"]].add(rec["seq"])
            return False

    def _poll(self) -> None:
        last_save = time.monotonic()
        while not self._stop.is_set():
            self.producer.poll(0.1)
            if time.monotonic() - last_save > 1.0:
                self.save()
                last_save = time.monotonic()

    def backlog(self, written: dict[str, int]) -> dict[str, int]:
        """Journal-written but not yet acknowledged, per session."""
        return {s: n - len(self.acked.get(s, ())) for s, n in written.items()}

    def resend_unacked(self, journal_path: str | Path, session_id: str | None = None) -> int:
        from .journal import read_journal
        n = 0
        for rec in read_journal(journal_path, session_id):
            if rec["seq"] not in self.acked.get(rec["session_id"], ()):
                n += self.publish(rec)
        return n

    def flush(self, timeout: float = 10.0) -> int:
        left = self.producer.flush(timeout)
        self.save()
        return left

    def close(self) -> None:
        self.flush()
        self._stop.set()
        self._poller.join(timeout=2)


__all__ = ["KafkaPublisher", "broker_up", "SESSION_TOPIC", "EVAL_TOPIC", "KafkaError"]
