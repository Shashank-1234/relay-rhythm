"""Optional native audio output (extra `audio`). The PortAudio callback only
copies an already-rendered block from a queue; it never renders, waits,
locks or does I/O. Underruns (queue empty) are counted, not hidden."""

from __future__ import annotations

import queue

import numpy as np


class DeviceOutput:
    def __init__(self, runner, device=None, prefill_blocks: int = 8):
        import sounddevice as sd       # optional dependency
        self.sd = sd
        self.runner = runner
        self.block = runner.session.config.block
        self.underruns = 0
        self.callbacks = 0
        self.status_flags = 0
        self.prefill = prefill_blocks
        self.stream = sd.OutputStream(samplerate=runner.session.rate, blocksize=self.block, channels=1,
                                      dtype="float32", device=device, callback=self._callback)

    def _callback(self, outdata, frames, time_info, status):
        self.callbacks += 1
        if status:
            self.status_flags += 1
        try:
            block = self.runner.out_q.get_nowait()
            outdata[:, 0] = block[:frames]
        except queue.Empty:
            outdata.fill(0)
            self.underruns += 1

    def start(self) -> "DeviceOutput":
        while self.runner.out_q.qsize() < self.prefill and not self.runner.session.finished:
            import time
            time.sleep(0.005)
        self.stream.start()
        return self

    def stats(self) -> dict:
        return {"callbacks": self.callbacks, "underruns": self.underruns, "status_flags": self.status_flags,
                "device": str(self.stream.device), "latency_s": float(np.atleast_1d(self.stream.latency)[0])}

    def stop(self) -> None:
        self.stream.stop()
        self.stream.close()
