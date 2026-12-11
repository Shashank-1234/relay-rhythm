"""Time domains (spec 11.2):

1. input sample index  - frames of the dry track consumed so far
2. output sample index - frames of rendered mix (identity-mapped to input
   offline; loops read their own source positions)
3. host monotonic ns   - user input, provider calls, paced playback

UTC is only for cross-process log stamps, never for deadlines.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone

SAMPLE_RATE = 44100


def monotonic_ns() -> int:
    return time.monotonic_ns()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class VirtualClock:
    """Advances only by the frames the engine has processed."""

    def __init__(self, rate: int = SAMPLE_RATE):
        self.rate = rate
        self._index = 0

    def sample_index(self) -> int:
        return self._index

    def advance(self, frames: int) -> None:
        if frames < 0:
            raise ValueError("clock cannot go backwards")
        self._index += frames

    def seconds(self) -> float:
        return self._index / self.rate


def beat_samples(bpm: float, rate: int = SAMPLE_RATE) -> float:
    return 60.0 * rate / bpm


def bar_samples(bpm: float, rate: int = SAMPLE_RATE, beats_per_bar: int = 4) -> float:
    return beats_per_bar * beat_samples(bpm, rate)
