"""Local append-only event journal: the replayable source of truth and the
fallback when the broker is away.

- Producers (engine thread, control plane) call `emit()`: a nonblocking put
  into a bounded queue. A full queue is recorded as a gap and the session is
  marked incomplete; producers never wait.
- One writer thread per journal is the session sequencer: it assigns
  per-session increasing `seq` in dequeue order, appends JSONL, flushes, and
  then hands the record to an optional publisher (Kafka) whose acks are
  checkpointed. Records still in RAM are not durable and are not claimed to be.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path

from ..engine.clock import utc_now

SCHEMA_VERSION = 1


class Journal:
    def __init__(self, path: str | Path, maxsize: int = 10000, publisher=None, fsync: bool = False,
                 trace_id: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.q: queue.Queue = queue.Queue(maxsize)
        self.publisher = publisher
        self.fsync = fsync
        self.trace_id = trace_id
        self.seq: dict[str, int] = defaultdict(int)
        self.gaps: dict[str, int] = defaultdict(int)
        self.written = 0
        self.listeners: list = []          # callables(record) e.g. SSE fan-out; must not block
        self._load_existing()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="journal", daemon=True)
        self._thread.start()

    def _load_existing(self) -> None:
        """Continue sequence numbers after a restart instead of reusing them."""
        if not self.path.exists():
            return
        with self.path.open("rb+") as f:
            f.seek(0, os.SEEK_END)
            if f.tell() and (f.seek(-1, os.SEEK_END) or f.read(1) != b"\n"):
                f.write(b"\n")      # terminate a torn tail so the next record isn't glued onto it
        with self.path.open() as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue      # torn final line from a crash: ignored, never renumbered
                self.seq[r["session_id"]] = max(self.seq[r["session_id"]], r["seq"])

    def emit(self, session_id: str, kind: str, payload: dict, sample_index: int | None = None) -> bool:
        item = (session_id, kind, payload, sample_index, time.monotonic_ns(), utc_now())
        try:
            self.q.put_nowait(item)
            return True
        except queue.Full:
            self.gaps[session_id] += 1
            return False

    def sink_for(self, session_id: str):
        """Adapter for EngineSession(sink=...)."""
        return lambda kind, payload, sample: self.emit(session_id, kind, payload, sample)

    def _run(self) -> None:
        with self.path.open("a", buffering=1) as f:
            while not (self._stop.is_set() and self.q.empty()):
                try:
                    item = self.q.get(timeout=0.05)
                except queue.Empty:
                    continue
                session_id, kind, payload, sample, mono, utc = item
                if self.gaps[session_id]:
                    self._write(f, session_id, "journal.gap", {"dropped": self.gaps[session_id],
                                                               "session_incomplete": True}, None, mono, utc)
                    self.gaps[session_id] = 0
                self._write(f, session_id, kind, payload, sample, mono, utc)

    def _write(self, f, session_id, kind, payload, sample, mono, utc) -> None:
        self.seq[session_id] += 1
        seq = self.seq[session_id]
        rec = {"schema_version": SCHEMA_VERSION, "event_id": f"{session_id}:{seq}", "session_id": session_id,
               "seq": seq, "type": kind, "sample_index": sample, "epoch": payload.get("epoch"),
               "occurred_at_utc": utc, "monotonic_ns": mono, "trace_id": self.trace_id, "payload": payload}
        f.write(json.dumps(rec, default=str) + "\n")
        f.flush()
        if self.fsync:
            os.fsync(f.fileno())
        self.written += 1
        for listener in list(self.listeners):
            try:
                listener(rec)
            except Exception:
                pass
        if self.publisher is not None:
            self.publisher.publish(rec)

    def flush(self, timeout: float = 5.0) -> bool:
        deadline = time.monotonic() + timeout
        while not self.q.empty() and time.monotonic() < deadline:
            time.sleep(0.005)
        time.sleep(0.02)
        return self.q.empty()

    def close(self) -> None:
        self.flush()
        self._stop.set()
        self._thread.join(timeout=5)
        if self.publisher is not None:
            self.publisher.close()


def read_journal(path: str | Path, session_id: str | None = None) -> list[dict]:
    out = []
    with Path(path).open() as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if session_id is None or r["session_id"] == session_id:
                out.append(r)
    return out
