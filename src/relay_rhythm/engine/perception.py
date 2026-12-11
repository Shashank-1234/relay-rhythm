"""Causal perception over the dry input: V1's TempoTracker (amp/tempo.py) and
ChordDetector + Basic Pitch NoteModel (amp/chords.py, amp/notes.py), driven
on the input-sample clock.

Clock seam: V1's feed(block, now) reconstructs capture time as
`min(now - CAPTURE_DELAY - samples_fed/rate)`. Feeding
`now = samples_fed/rate + CAPTURE_DELAY` makes that offset exactly 0, so
every time V1 reports is input seconds (sample_index / rate).

Modes:
- inline (offline, deterministic): update() runs every `interval` seconds
  of input on the engine thread; an estimate is available at the sample it
  was observed through.
- threaded (paced/live): V1's own worker-thread design; the engine reads the
  most recent published estimate and never waits for analysis.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import numpy as np

from amp import notes as legacy_notes
from amp.chords import ChordDetector
from amp.tempo import CAPTURE_DELAY, SILENCE_TIMEOUT, TempoTracker

ONSET_GATE = 0.02   # peak amplitude that counts as playing (well above SILENCE_RMS noise)

from .source import PCMBlock


@dataclass(frozen=True)
class TempoObservation:
    estimate: tuple | None            # (bpm, beat_time_s, heuristic confidence)
    observed_through_sample: int
    available_at_sample: int


_NOTE_MODEL = None
_NOTE_LOCK = threading.Lock()


def shared_note_model():
    """One ONNX session per process (it is thread-safe behind V1's lock)."""
    global _NOTE_MODEL
    with _NOTE_LOCK:
        if _NOTE_MODEL is None and legacy_notes.available():
            _NOTE_MODEL = legacy_notes.NoteModel()
        return _NOTE_MODEL


class Perception:
    def __init__(self, rate: int, use_note_model: bool = True, threaded: bool = False,
                 interval_s: float = 0.25):
        self.rate = rate
        self.tracker = TempoTracker(rate)
        self.note_model = shared_note_model() if use_note_model else None
        self.chords = ChordDetector(rate, self.tracker, note_model=self.note_model)
        self.interval = int(interval_s * rate)
        self.threaded = threaded
        self.fed = 0
        self._next_update = self.interval
        self.latest = TempoObservation(None, 0, 0)
        self.updates = 0
        self.update_cpu_ns: list[int] = []
        self._thread = None
        self._running = False
        self._interval_s = interval_s
        # Start of the current take: first sample over ONSET_GATE after at
        # least SILENCE_TIMEOUT of silence (the downbeat convention, see grid)
        self.take_onset: int | None = None
        self._last_loud: int | None = None

    def clock(self) -> float:
        """Input seconds fed so far: the clock BassLine and ChordDetector share."""
        return self.fed / self.rate

    def feed(self, block: PCMBlock) -> None:
        stereo = block.pcm.reshape(-1, 1)
        loud = np.flatnonzero(np.abs(block.pcm) >= ONSET_GATE)
        if len(loud):
            first = block.start_sample + int(loud[0])
            if self._last_loud is None or first - self._last_loud > SILENCE_TIMEOUT * self.rate:
                self.take_onset = first
            self._last_loud = block.start_sample + int(loud[-1])
        self.fed = block.start_sample + block.frames
        self.tracker.feed(stereo, now=self.fed / self.rate + CAPTURE_DELAY)
        self.chords.feed(stereo)
        self.chords.feed_dry(stereo)
        if not self.threaded:
            while self.fed >= self._next_update:
                self._next_update += self.interval
                self._update(self.fed)

    def _update(self, through: int) -> None:
        t0 = time.thread_time_ns()
        self.tracker.update()
        self.update_cpu_ns.append(time.thread_time_ns() - t0)
        self.updates += 1
        self.latest = TempoObservation(self.tracker.estimate, through, self.fed)

    def start(self) -> None:
        if not self.threaded:
            return
        self._running = True

        def run():
            while self._running:
                self._update(self.fed)
                time.sleep(self._interval_s)

        self._thread = threading.Thread(target=run, name="perception", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2)

    def level(self, seconds: float = 1.0) -> float:
        return self.chords.level(seconds)


def majority(items):
    items = [x for x in items if x is not None]
    if not items:
        return None, 0.0
    values, counts = np.unique(np.array(items, dtype=object), return_counts=True)
    i = int(np.argmax(counts))
    return values[i], float(counts[i] / len(items))
