"""PCM sources. Offline sources hand out exactly the frames asked for; the
engine never sees samples beyond what it has read."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PCMBlock:
    session_id: str
    start_sample: int
    rate: int
    channels: int
    pcm: np.ndarray          # float32, shape (frames,) mono
    discontinuity: bool = False

    @property
    def frames(self) -> int:
        return len(self.pcm)


class ArraySource:
    """A mono float32 array read in order. Pads the final block with zeros
    only if `pad` is set, so the engine's block size stays fixed."""

    def __init__(self, audio: np.ndarray, rate: int, session_id: str = "s1", pad: bool = True):
        if audio.ndim != 1:
            raise ValueError("ArraySource expects mono audio")
        self.audio = audio.astype(np.float32, copy=False)
        self.rate = rate
        self.session_id = session_id
        self.pad = pad
        self.position = 0

    @property
    def num_samples(self) -> int:
        return len(self.audio)

    def exhausted(self) -> bool:
        return self.position >= len(self.audio)

    def read(self, frames: int) -> PCMBlock | None:
        if self.exhausted():
            return None
        start = self.position
        chunk = self.audio[start:start + frames]
        if len(chunk) < frames and self.pad:
            chunk = np.concatenate([chunk, np.zeros(frames - len(chunk), np.float32)])
        self.position = start + frames
        return PCMBlock(self.session_id, start, self.rate, 1, chunk)

    def seek(self, sample: int) -> None:
        self.position = max(0, min(int(sample), len(self.audio)))
