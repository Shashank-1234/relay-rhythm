"""The host process: owns engine sessions, the command service and the
journal. One instance serves the UI, the HTTP API, the MCP proxy and the
in-app agents, so they all act on the same session state."""

from __future__ import annotations

import itertools
import os
import queue
import secrets
import threading
from dataclasses import dataclass, field
from pathlib import Path

from ..adapters.wav import decode_wav, resample
from ..control.service import CommandService
from ..engine.runner import EngineRunner
from ..engine.session import EngineConfig, EngineSession
from ..engine.source import ArraySource
from ..events.journal import Journal
from ..fixtures.synth import LIBRARY, pcm_sha256, render_performance

RATE = 44100


@dataclass
class Hosted:
    session: EngineSession
    runner: EngineRunner
    meta: dict
    subscribers: list = field(default_factory=list)


class Host:
    def __init__(self, runs_dir: str | Path = "runs/serve", publisher=None, token: str | None = None,
                 audio_device: bool = False, use_note_model: bool = True):
        self.runs_dir = Path(runs_dir)
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        self.journal = Journal(self.runs_dir / "journal.jsonl", publisher=publisher)
        self.journal.listeners.append(self._fanout)
        self.service = CommandService(sink=lambda sid, k, p: self.journal.emit(sid, k, p, None))
        self.sessions: dict[str, Hosted] = {}
        self.token = token or os.environ.get("RELAY_API_TOKEN") or secrets.token_urlsafe(24)
        self.audio_device = audio_device
        self.use_note_model = use_note_model
        self._ids = itertools.count(1)
        self._lock = threading.Lock()
        self.agents: dict = {}

    def write_token(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(self.token)
        os.chmod(p, 0o600)
        return p

    def _fanout(self, rec: dict) -> None:
        h = self.sessions.get(rec["session_id"])
        if h is None:
            return
        for q in list(h.subscribers):
            try:
                q.put_nowait(rec)
            except queue.Full:
                pass

    def create_session(self, fixture: str | None = None, wav: bytes | None = None, mode: str = "paced",
                       tail_s: float = 4.0, session_id: str | None = None, autoplay: bool = False,
                       lookahead_ms: float = 100.0) -> dict:
        if wav is not None:
            audio, rate = decode_wav(wav)
            if rate != RATE:
                audio = resample(audio, rate, RATE)
            meta = {"input": "upload", "synthetic": False}
        else:
            fixture = fixture or "demo"
            if fixture not in LIBRARY:
                raise ValueError(f"unknown fixture {fixture!r}")
            audio, _ = render_performance(LIBRARY[fixture])
            meta = {"input": f"fixture:{fixture}", "synthetic": True}
        meta.update({"pcm_sha256": pcm_sha256(audio), "seconds": round(len(audio) / RATE, 2), "mode": mode})
        with self._lock:
            sid = session_id or f"s{next(self._ids)}"
            if sid in self.sessions:
                raise ValueError("session exists")
        session = EngineSession(sid, ArraySource(audio, RATE, sid),
                                EngineConfig(tail_s=tail_s, threaded_perception=(mode == "paced"),
                                             use_note_model=self.use_note_model, lookahead_ms=lookahead_ms),
                                sink=self.journal.sink_for(sid))
        if mode == "paced" and not autoplay:
            session.transport = "paused"
        runner = EngineRunner(session, mode, output_queue_blocks=64 if self.audio_device else 0)
        self.service.register(session)
        self.sessions[sid] = Hosted(session, runner, meta)
        runner.start()
        if self.audio_device:
            from ..adapters.device import DeviceOutput
            DeviceOutput(runner).start()
        return {"session_id": sid, **meta}

    def get(self, sid: str) -> Hosted | None:
        return self.sessions.get(sid)

    def subscribe(self, sid: str) -> queue.Queue:
        q: queue.Queue = queue.Queue(1000)
        self.sessions[sid].subscribers.append(q)
        return q

    def unsubscribe(self, sid: str, q) -> None:
        h = self.sessions.get(sid)
        if h and q in h.subscribers:
            h.subscribers.remove(q)

    def close(self) -> None:
        for h in self.sessions.values():
            h.runner.stop()
            h.session.perception.stop()
        self.journal.close()
