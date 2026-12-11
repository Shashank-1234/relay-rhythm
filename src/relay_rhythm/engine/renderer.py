"""Sample-accurate stem renderer.

Voices start at exact output sample indices; per-stem gains change at exact
sample offsets inside a block (the block is effectively split there) with a
short linear ramp starting *at* the change sample, so the first changed
sample is the scheduled one. No allocation-heavy work happens per sample;
voice waveforms are prebuilt by the band.
"""

from __future__ import annotations

import numpy as np

from .instruments import Voice

STEM_NAMES = ("guitar", "bass", "drums")
RAMP = 32   # samples (0.73 ms at 44.1 kHz) to avoid clicks


def db_to_lin(db: float) -> float:
    return float(10 ** (db / 20))


class GainEnvelope:
    def __init__(self, initial: float):
        self.value = initial
        self._from = initial
        self._to = initial
        self._ramp_left = 0

    def set_now(self, value: float) -> None:
        self.value = self._from = self._to = value
        self._ramp_left = 0

    def render(self, frames: int, changes: list[tuple[int, float]]) -> np.ndarray:
        """Gain per sample for a block; changes are (offset, new_value)."""
        env = np.empty(frames, np.float32)
        pos = 0
        for offset, value in sorted(changes) + [(frames, None)]:
            offset = max(pos, min(offset, frames))
            while pos < offset:
                if self._ramp_left > 0:
                    n = min(self._ramp_left, offset - pos)
                    done = RAMP - self._ramp_left
                    env[pos:pos + n] = self._from + (self._to - self._from) * (np.arange(done + 1, done + n + 1) / RAMP)
                    self._ramp_left -= n
                    pos += n
                    if self._ramp_left == 0:
                        self.value = self._to
                else:
                    env[pos:offset] = self.value
                    pos = offset
            if value is not None:
                current = env[pos - 1] if pos > 0 else self.value
                self._from, self._to, self._ramp_left = float(current), float(value), RAMP
        if self._ramp_left == 0:
            self.value = self._to
        return env


class Mixer:
    def __init__(self, gains_db: dict[str, float]):
        self.voices: list[Voice] = []
        self.env = {s: GainEnvelope(db_to_lin(gains_db[s])) for s in STEM_NAMES}
        self.band_mute = GainEnvelope(1.0)
        self.voices_rendered = 0

    def add(self, voice: Voice) -> None:
        self.voices.append(voice)

    def drop_voices_from(self, sample: int, stems=("bass", "drums")) -> int:
        """Remove not-yet-started voices at or after `sample` (e.g. a plan
        replaces the backing from its target bar)."""
        before = len(self.voices)
        self.voices = [v for v in self.voices if not (v.start >= sample and v.stem in stems)]
        return before - len(self.voices)

    def render(self, start: int, frames: int, guitar: np.ndarray,
               gain_changes: dict[str, list[tuple[int, float]]],
               mute_changes: list[tuple[int, float]]) -> dict[str, np.ndarray]:
        end = start + frames
        raw = {"bass": np.zeros(frames, np.float32), "drums": np.zeros(frames, np.float32)}
        keep = []
        for v in self.voices:
            v_end = v.start + len(v.samples)
            if v_end <= start:
                continue
            keep.append(v)
            if v.start >= end:
                continue
            lo = max(start, v.start)
            hi = min(end, v_end)
            raw[v.stem][lo - start:hi - start] += v.velocity * v.samples[lo - v.start:hi - v.start]
            if v.start >= start:
                self.voices_rendered += 1
        self.voices = keep
        mute = self.band_mute.render(frames, mute_changes)
        out = {"guitar": guitar * self.env["guitar"].render(frames, gain_changes.get("guitar", []))}
        for stem in ("bass", "drums"):
            out[stem] = raw[stem] * self.env[stem].render(frames, gain_changes.get(stem, [])) * mute
        return out
