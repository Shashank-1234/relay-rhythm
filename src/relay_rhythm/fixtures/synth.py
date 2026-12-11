"""Deterministic, procedurally generated guitar-like performances with
independent ground truth (beat/downbeat sample positions, chord per bar).

Everything here is synthetic and original: additive plucked-string tones
strummed in common open-position voicings. It is test material, not a
recording of a real guitarist, and every artifact made from it is labeled
`synthetic`. Ground truth comes from the generator's own score, never from
the analysis code under test.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

import numpy as np

SAMPLE_RATE = 44100
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLATS = {"Db": "C#", "Eb": "D#", "Gb": "F#", "Ab": "G#", "Bb": "A#"}


def parse_chord(name: str) -> tuple[int, str]:
    """'Em' -> (4, 'm'), 'G' -> (7, ''), 'A5' -> (9, '5')."""
    split = 2 if len(name) > 1 and name[1] in "#b" else 1
    root = FLATS.get(name[:split], name[:split])
    rest = name[split:]
    quality = "5" if rest.startswith("5") else "m" if rest.startswith("m") else ""
    return NOTE_NAMES.index(root), quality


def voicing(name: str) -> list[int]:
    """MIDI notes of a six-string-ish strum for a chord: root low (E2..D#3),
    then fifth, octave, third, fifth, octave."""
    root, quality = parse_chord(name)
    low = 40 + (root - 40) % 12
    third = 3 if quality == "m" else 4
    if quality == "5":
        return [low, low + 7, low + 12, low + 19]
    return [low, low + 7, low + 12, low + 12 + third, low + 19, low + 24]


def _tone(freq: float, n: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(n) / rate
    out = np.zeros(n)
    for k in range(1, 9):
        fk = k * freq * (1 + 0.0003 * k * k)
        if fk > rate / 2.2:
            break
        amp = abs(np.sin(np.pi * k * 0.18)) / k
        out += amp * np.exp(-(1.6 + 0.9 * (k - 1)) * t) * np.sin(2 * np.pi * fk * t + rng.uniform(0, 2 * np.pi))
    attack = min(n, int(0.002 * rate))
    out[:attack] *= np.linspace(0, 1, attack)
    return out


@dataclass
class Segment:
    """A run of bars at a tempo. bpm_end != bpm means a linear ramp across
    the segment (per beat)."""

    bars: int
    bpm: float
    chords: list[str]           # one per bar, cycled if shorter than bars
    bpm_end: float | None = None
    strum: str = "quarters"     # quarters | eighths | sparse | silence
    level: float = 0.25


@dataclass
class Performance:
    fixture_id: str
    segments: list[Segment]
    seed: int = 0
    lead_in_s: float = 0.25     # silence before the first beat
    tail_s: float = 1.0
    sample_rate: int = SAMPLE_RATE
    noise_db: float | None = None   # additive white noise level, dBFS
    meta: dict = field(default_factory=dict)


def render_performance(perf: Performance) -> tuple[np.ndarray, dict]:
    """Mono float32 PCM and its ground truth. Beat times are accumulated in
    float seconds from an anchor and rounded once, never per beat."""
    rate = perf.sample_rate
    rng = np.random.default_rng(perf.seed)
    beats_s: list[float] = []
    beat_bpm: list[float] = []
    downbeats_s: list[float] = []
    bar_chords: list[str | None] = []
    strums: list[tuple[float, str, float, bool]] = []  # time, chord, level, downstroke
    t = perf.lead_in_s
    for seg in perf.segments:
        n_beats = seg.bars * 4
        end_bpm = seg.bpm_end if seg.bpm_end is not None else seg.bpm
        for b in range(n_beats):
            bpm = seg.bpm + (end_bpm - seg.bpm) * (b / max(1, n_beats - 1))
            period = 60.0 / bpm
            bar = b // 4
            chord = seg.chords[bar % len(seg.chords)] if seg.strum != "silence" else None
            if b % 4 == 0:
                downbeats_s.append(t)
                bar_chords.append(chord)
            beats_s.append(t)
            beat_bpm.append(bpm)
            if chord is not None:
                accent = 1.0 if b % 4 == 0 else 0.7
                if seg.strum == "quarters":
                    strums.append((t, chord, seg.level * accent, True))
                elif seg.strum == "eighths":
                    strums.append((t, chord, seg.level * accent, True))
                    strums.append((t + period / 2, chord, seg.level * 0.5, False))
                elif seg.strum == "sparse" and b % 2 == 0:
                    strums.append((t, chord, seg.level * accent, True))
            t += period
    total = int((t + perf.tail_s) * rate)
    audio = np.zeros(total)
    cache: dict[tuple[str, bool], np.ndarray] = {}
    ring = int(1.2 * rate)
    for when, chord, level, down in strums:
        key = (chord, down)
        if key not in cache:
            notes = voicing(chord)
            if not down:
                notes = notes[::-1][:4]
            strum = np.zeros(ring + int(0.06 * rate))
            for i, m in enumerate(notes):
                off = int(i * 0.008 * rate)
                strum[off:off + ring] += _tone(440.0 * 2 ** ((m - 69) / 12), ring, rate, rng)
            cache[key] = strum / np.abs(strum).max()
        s = cache[key]
        start = int(round(when * rate))
        end = min(total, start + len(s))
        audio[start:end] += level * s[:end - start]
    if perf.noise_db is not None:
        audio += 10 ** (perf.noise_db / 20) * rng.standard_normal(total)
    peak = np.abs(audio).max()
    if peak > 0.95:
        audio *= 0.95 / peak
    truth = {
        "fixture_id": perf.fixture_id,
        "synthetic": True,
        "sample_rate": rate,
        "num_samples": total,
        "beats": [int(round(x * rate)) for x in beats_s],
        "beat_bpm": beat_bpm,
        "downbeats": [int(round(x * rate)) for x in downbeats_s],
        "bar_chords": bar_chords,
        "generator": {"seed": perf.seed, "segments": [asdict(s) for s in perf.segments],
                      "lead_in_s": perf.lead_in_s, "noise_db": perf.noise_db},
    }
    return audio.astype(np.float32), truth


def pcm_sha256(audio: np.ndarray) -> str:
    """Hash of the 16-bit PCM a WAV of this audio would contain."""
    pcm = np.clip(np.round(audio * 32767), -32768, 32767).astype("<i2")
    return hashlib.sha256(pcm.tobytes()).hexdigest()


# Named performances used by tests, the demo and the evaluation. Changing one
# changes its hash, which the frozen manifests record.
LIBRARY: dict[str, Performance] = {
    "demo": Performance("demo", [Segment(16, 100, ["Em", "C", "G", "D"])], seed=1),
    "steady_65": Performance("steady_65", [Segment(10, 65, ["Am", "F", "C", "G"])], seed=2),
    "steady_80": Performance("steady_80", [Segment(12, 80, ["G", "D", "Em", "C"])], seed=3),
    "steady_100": Performance("steady_100", [Segment(16, 100, ["Em", "C", "G", "D"])], seed=4),
    "steady_120": Performance("steady_120", [Segment(16, 120, ["A", "D", "E", "D"])], seed=5),
    "steady_150": Performance("steady_150", [Segment(20, 150, ["E5", "G5", "A5", "C5"], strum="eighths")], seed=6),
    "eighths_120": Performance("eighths_120", [Segment(16, 120, ["D", "A", "Bm", "G"], strum="eighths")], seed=7),
    "gradual_90_120": Performance("gradual_90_120", [Segment(16, 90, ["C", "Am", "F", "G"], bpm_end=120)], seed=8),
    "sudden_100_140": Performance("sudden_100_140", [Segment(8, 100, ["Em", "D"]), Segment(10, 140, ["Em", "D"])], seed=9),
    "silence_gap": Performance("silence_gap", [Segment(6, 110, ["G", "C"]), Segment(2, 110, ["G"], strum="silence"),
                                                Segment(6, 110, ["G", "C"])], seed=10),
    "sparse_70": Performance("sparse_70", [Segment(10, 70, ["Dm", "Bb", "F", "C"], strum="sparse")], seed=11),
    "novel_chords_110": Performance("novel_chords_110", [Segment(12, 110, ["E", "F#m", "C#m", "A", "B", "G#m", "D", "Em",
                                                                        "C", "G", "Am", "F"])], seed=12),
    "noisy_100": Performance("noisy_100", [Segment(12, 100, ["Em", "C", "G", "D"])], seed=13, noise_db=-40),
    # Held-out command-evaluation fixtures (final split only; tempos and
    # progressions not used for development)
    "eval_92": Performance("eval_92", [Segment(18, 92, ["Am", "F", "C", "G"])], seed=21),
    "eval_104": Performance("eval_104", [Segment(20, 104, ["D", "Bm", "G", "A"])], seed=22),
    "eval_112": Performance("eval_112", [Segment(22, 112, ["E", "C#m", "A", "B", "E", "G#m", "A", "B"])], seed=23),
    "eval_126": Performance("eval_126", [Segment(24, 126, ["C", "G", "Am", "F"])], seed=24),
}


def library_manifest() -> list[dict]:
    rows = []
    for fid, perf in LIBRARY.items():
        audio, truth = render_performance(perf)
        rows.append({"fixture_id": fid, "pcm_sha256": pcm_sha256(audio), "num_samples": len(audio),
                     "synthetic": True, "bars": len(truth["downbeats"]),
                     "generator": truth["generator"]})
    return rows


if __name__ == "__main__":
    print(json.dumps(library_manifest(), indent=1))
