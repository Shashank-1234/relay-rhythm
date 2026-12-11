"""Runs an EngineSession on its own thread.

- offline: virtual time advances only when asked (advance_to); between
  advances the engine holds still but keeps serving its mailbox, so control
  calls complete without moving the clock. Deterministic.
- paced: blocks are produced on the host monotonic clock at real-time rate
  (optionally ahead of a device callback that only copies them out).
"""

from __future__ import annotations

import queue
import threading
import time

import numpy as np

from .session import EngineSession


class EngineRunner:
    def __init__(self, session: EngineSession, mode: str = "offline", speed: float = 1.0,
                 output_queue_blocks: int = 0):
        if mode not in ("offline", "paced"):
            raise ValueError(mode)
        self.session = session
        self.mode = mode
        self.speed = speed
        self._target = 0
        self._cv = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self.out_q: queue.Queue | None = queue.Queue(output_queue_blocks) if output_queue_blocks else None
        self.late_blocks = 0
        self.max_lateness_ms = 0.0
        self.error: BaseException | None = None

    # ---------------------------------------------------------------- common
    def start(self) -> "EngineRunner":
        self.session.serving = True
        target = self._run_offline if self.mode == "offline" else self._run_paced
        self._thread = threading.Thread(target=self._guard(target), name=f"engine-{self.session.session_id}",
                                        daemon=True)
        self._thread.start()
        return self

    def _guard(self, fn):
        def run():
            try:
                fn()
            except BaseException as exc:   # surfaced via .error; never silently swallowed
                self.error = exc
                raise
        return run

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=10)
        self.session.serving = False

    @property
    def finished(self) -> bool:
        return self.session.finished

    # --------------------------------------------------------------- offline
    def advance_to(self, sample: int, wait: bool = True, timeout: float = 600) -> int:
        with self._cv:
            self._target = max(self._target, sample)
            self._cv.notify_all()
        if wait:
            deadline = time.monotonic() + timeout
            while self.session.now < sample and not self.session.finished:
                if self.error:
                    raise RuntimeError("engine thread failed") from self.error
                if time.monotonic() > deadline:
                    raise TimeoutError("engine did not reach target")
                time.sleep(0.0005)
        return self.session.now

    def run_to_end(self, timeout: float = 600) -> None:
        self.advance_to(1 << 62, wait=False)
        deadline = time.monotonic() + timeout
        while not self.session.finished:
            if self.error:
                raise RuntimeError("engine thread failed") from self.error
            if time.monotonic() > deadline:
                raise TimeoutError
            time.sleep(0.001)

    def _run_offline(self) -> None:
        s = self.session
        while not self._stop:
            with self._cv:
                held = s.now >= self._target or s.finished
                if held:
                    self._cv.wait(0.002)
            if held:
                s.drain()
                s._publish()
                continue
            if not s.process_block():
                # finished: keep answering the mailbox so callers get replies
                while not self._stop:
                    s.drain()
                    with self._cv:
                        self._cv.wait(0.005)
                return

    # ----------------------------------------------------------------- paced
    def _run_paced(self) -> None:
        s = self.session
        block_ns = int(s.config.block / s.rate / self.speed * 1e9)
        t0 = time.monotonic_ns()
        k = 0
        while not self._stop:
            if s.transport == "paused":
                # Hold the timeline still; don't build a backlog to race through later
                s.drain()
                s._publish()
                time.sleep(0.01)
                t0 += int(0.01 * 1e9)
                continue
            due = t0 + k * block_ns
            now = time.monotonic_ns()
            if now < due:
                time.sleep((due - now) / 1e9)
            else:
                late_ms = (now - due) / 1e6
                if late_ms > block_ns / 1e6:
                    self.late_blocks += 1
                self.max_lateness_ms = max(self.max_lateness_ms, late_ms)
            if not s.process_block():
                while not self._stop:
                    s.drain()
                    time.sleep(0.005)
                return
            if self.out_q is not None and s._last_block is not None:
                b = s._last_block
                mix = (b["guitar"] + b["bass"] + b["drums"]).astype(np.float32)
                try:
                    self.out_q.put_nowait(mix)
                except queue.Full:
                    pass
            k += 1
