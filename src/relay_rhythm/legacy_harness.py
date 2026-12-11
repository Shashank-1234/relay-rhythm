"""Runs the unmodified V1 analysis code (amp/tempo.py, amp/chords.py,
amp/notes.py) causally over a PCM array on a virtual clock.

V1's TempoTracker.feed(block, now) already accepts a clock reading. Feeding
`now = samples_fed / rate + CAPTURE_DELAY` makes its reconstructed clock
offset exactly zero, so every time it reports is "seconds of input audio".
update() is called on the same 0.25 s cadence V1's thread used, and only
ever sees audio fed so far: no future samples.
"""

from __future__ import annotations

import numpy as np

from amp import tempo as legacy_tempo
from amp.chords import ChordDetector, chord_name

BLOCK = 512
UPDATE_INTERVAL_S = 0.25


def run_legacy_tempo(audio: np.ndarray, rate: int, block: int = BLOCK,
                     interval_s: float = UPDATE_INTERVAL_S) -> list[dict]:
    tracker = legacy_tempo.TempoTracker(rate)
    fed = 0
    next_update = interval_s
    out = []
    stereo = audio.reshape(-1, 1)
    while fed < len(audio):
        chunk = stereo[fed:fed + block]
        fed += len(chunk)
        tracker.feed(chunk, now=fed / rate + legacy_tempo.CAPTURE_DELAY)
        if fed / rate >= next_update:
            next_update += interval_s
            tracker.update()
            est = tracker.estimate
            out.append({"t": fed / rate,
                        "bpm": None if est is None else est[0],
                        "beat_time": None if est is None else est[1],
                        "confidence": None if est is None else est[2]})
    return out


def run_legacy_chords(audio: np.ndarray, rate: int, beats: list[int], note_model=None,
                      allowed=None, block: int = BLOCK) -> list[dict]:
    """Chord V1 reports for each beat, asked as soon as that beat's audio has
    fully arrived (as BassLine.beat did), from the same causal buffers.
    `beats` are beat-start sample indices (the grid is supplied: this
    isolates chord recognition from tempo tracking)."""
    tracker = legacy_tempo.TempoTracker(rate)
    det = ChordDetector(rate, tracker, allowed=allowed, note_model=note_model)
    stereo = audio.reshape(-1, 1)
    fed = 0
    out = []
    pending = list(zip(beats[:-1], beats[1:]))
    while fed < len(audio) and pending:
        chunk = stereo[fed:fed + block]
        fed += len(chunk)
        tracker.feed(chunk, now=fed / rate + legacy_tempo.CAPTURE_DELAY)
        det.feed(chunk)
        det.feed_dry(chunk)
        while pending and pending[0][1] <= fed:
            start, end = pending.pop(0)
            beat_s = (end - start) / rate
            t0 = start / rate + 0.1 * beat_s
            got = det.chord_between(t0, end / rate, sticky=False)
            out.append({"beat_start": start, "available_at": fed,
                        "chord": None if got is None else chord_name(*got),
                        "source": det.source})
    return out
