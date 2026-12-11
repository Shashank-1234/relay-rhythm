"""Virtual drums and bass, driven by V1's deterministic decision code.

- Drum patterns: V1 Arranger (drums/arranger.py), unchanged, one pattern per
  bar, intensity from the arrangement in effect at that bar.
- Bass notes: V1 BassLine (amp/bass.py) with the injected input-time clock;
  its synth calls are captured as sample-indexed voices.
- Sounds: V1's plucked bass (amp/bass.pluck) and plunger drum
  (drums/synth.drum_hit) as the kick, plus a simple snare and hat so the
  software kit can carry dynamics the single solenoid could not.

Nothing here touches a device, a thread or a clock other than the engine's.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from amp.bass import LEVEL as BASS_LEVEL
from amp.bass import BassLine, pluck
from drums.arranger import Arranger, strum_profile, arrange
from drums.patterns import STYLES
from drums.synth import drum_hit

STEPS = 16
VELOCITY = {"X": 1.0, "x": 0.8, "g": 0.45}
DRUM_LEVEL = 0.6
BASS_STEM_LEVEL = 0.8


def _snare(rate: int) -> np.ndarray:
    t = np.arange(int(0.25 * rate)) / rate
    rng = np.random.default_rng(2)
    noise = rng.standard_normal(len(t))
    noise = noise - np.convolve(noise, np.ones(4) / 4, mode="same")   # brighten
    body = 0.6 * np.sin(2 * np.pi * 190 * t) * np.exp(-t / 0.05)
    s = (0.7 * noise * np.exp(-t / 0.07) + body)
    s[:32] *= np.linspace(0, 1, 32)
    return (s / np.abs(s).max()).astype(np.float32)


def _hat(rate: int) -> np.ndarray:
    t = np.arange(int(0.06 * rate)) / rate
    rng = np.random.default_rng(3)
    noise = rng.standard_normal(len(t))
    noise = np.diff(noise, prepend=0)
    s = noise * np.exp(-t / 0.012)
    s[:16] *= np.linspace(0, 1, 16)
    return (0.5 * s / np.abs(s).max()).astype(np.float32)


class Kit:
    def __init__(self, rate: int):
        kick = drum_hit(rate)
        self.kick = (kick / np.abs(kick).max()).astype(np.float32)
        self.snare = _snare(rate)
        self.hat = _hat(rate)

    def sound(self, symbol: str, pos: int) -> np.ndarray:
        if symbol == "g":
            return self.hat
        return self.kick if pos % 8 == 0 else self.snare


@dataclass
class Voice:
    start: int
    stem: str             # "drums" | "bass"
    samples: np.ndarray
    velocity: float
    bar: int
    pos: int


class CaptureSynth:
    """Stands in for V1's BassSynth: BassLine.plan() calls schedule(start,
    duration, freq, velocity) with input-seconds times; we turn that into a
    voice at the matching sample."""

    def __init__(self, rate: int):
        self.rate = rate
        self.captured: list[tuple[int, float, float, float]] = []
        self._cache: dict = {}
        self.on_note = None

    def schedule(self, start, duration, freq, velocity=1.0):
        self.captured.append((int(round(start * self.rate)), duration, freq, velocity))

    def waveform(self, duration: float, freq: float) -> np.ndarray:
        key = (round(freq, 2), round(duration, 3))
        w = self._cache.get(key)
        if w is None:
            w = BASS_LEVEL * pluck(freq, duration, self.rate)
            if len(self._cache) < 512:
                self._cache[key] = w
        return w

    def clear(self):
        self.captured.clear()


@dataclass
class BarContext:
    """What the band decided for one bar, kept for loop replay."""

    bar: int
    start: int
    pattern: str
    profile: np.ndarray | None
    step_seconds: float
    intensity: float | None = None
    step_samples: list[int] = field(default_factory=list)
    bass_voices: list[Voice] = field(default_factory=list)


class Band:
    def __init__(self, rate: int, perception, fallback_style: str = "rock"):
        self.rate = rate
        self.perception = perception
        self.kit = Kit(rate)
        self.synth = CaptureSynth(rate)
        self.arranger = Arranger(perception.tracker, STYLES[fallback_style][0])
        self.bass = BassLine(self.synth, perception.chords, style="drive", clock=perception.clock)
        self.pattern = self.arranger.pattern

    def reset(self) -> None:
        self.arranger.reset()
        self.bass.reset()
        self.pattern = self.arranger.pattern

    def new_bar(self, bar_start: int, step_seconds: float, intensity: float | None) -> int:
        """Pattern for the bar starting now; returns V1's downbeat shift."""
        self.arranger.intensity = intensity
        self.pattern, shift = self.arranger.next_bar(bar_start / self.rate, step_seconds)
        return shift

    def drum_voice(self, sample: int, pos: int, bar: int, pattern: str | None = None) -> Voice | None:
        symbol = (pattern or self.pattern)[pos]
        if symbol not in VELOCITY:
            return None
        return Voice(sample, "drums", self.kit.sound(symbol, pos), DRUM_LEVEL * VELOCITY[symbol], bar, pos)

    def bass_voices(self, sample: int, pos: int, beat_count: int, step_seconds: float, style: str,
                    bar: int) -> list[Voice]:
        """V1 BeatFollower._plan_bass_step: beat bookkeeping on each beat,
        then the note for this step held to the next bass step."""
        self.bass.style = style
        if pos % 4 == 0:
            self.bass.beat(beat_count, sample / self.rate, 4 * step_seconds)

        def plays(p):
            return self.bass.plays_on(self.pattern[p % STEPS], p % STEPS)

        if not plays(pos):
            return []
        gap = 1
        while gap < 8 and not plays(pos + gap):
            gap += 1
        self.synth.clear()
        self.bass.plan(sample / self.rate, gap * step_seconds, 4 * step_seconds, beat_count, pos)
        out = []
        for start, duration, freq, velocity in self.synth.captured:
            out.append(Voice(start, "bass", self.synth.waveform(duration, freq),
                             BASS_STEM_LEVEL * velocity, bar, pos))
        return out


def rearrange_drums(ctx: BarContext, intensity: float | None, bar_index: int) -> str:
    """Pattern for a looped bar under a new intensity, from the bar's stored
    guitar profile (V1 arrange(), pure)."""
    if ctx.profile is None:
        return ctx.pattern
    return arrange(ctx.profile, ctx.step_seconds, bar_index, intensity)[0]


__all__ = ["Band", "BarContext", "Voice", "Kit", "rearrange_drums", "strum_profile"]
