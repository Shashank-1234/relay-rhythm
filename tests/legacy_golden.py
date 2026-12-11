"""Builds the characterization goldens for the unmodified V1 analysis code.

Run `uv run python tests/legacy_golden.py` only when a legacy-behavior change
is intended; the diff of tests/fixtures/legacy_golden.json then documents it.
"""

import hashlib
import json
from pathlib import Path

import numpy as np

from amp.notes import MODEL_PATH, NoteModel
from drums.arranger import arrange
from relay_rhythm.fixtures.synth import LIBRARY, pcm_sha256, render_performance
from relay_rhythm.legacy_harness import run_legacy_chords, run_legacy_tempo

GOLDEN = Path(__file__).parent / "fixtures" / "legacy_golden.json"
TEMPO_FIXTURES = ["steady_65", "steady_100", "steady_150", "sudden_100_140", "silence_gap"]
CHORD_FIXTURES = ["steady_100", "novel_chords_110"]
PROFILES = {
    "quarters": [1, 0, 0, 0, 0.8, 0, 0, 0, 0.9, 0, 0, 0, 0.7, 0, 0, 0],
    "sparse": [1, 0, 0, 0, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0],
    "syncopated": [1, 0, 0.2, 0.7, 0.5, 0, 0.9, 0, 0.8, 0, 0.3, 0.65, 0.4, 0, 0.1, 0],
    "busy": [1, 0.5, 0.6, 0.5, 0.9, 0.5, 0.6, 0.5, 0.9, 0.5, 0.6, 0.5, 0.9, 0.5, 0.6, 0.5],
}


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def build():
    out = {"model_sha256": hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest(), "fixtures": {}, "tempo": {},
           "chords": {}, "arranger": {}}
    for fid in sorted(set(TEMPO_FIXTURES + CHORD_FIXTURES)):
        audio, _ = render_performance(LIBRARY[fid])
        out["fixtures"][fid] = pcm_sha256(audio)
    for fid in TEMPO_FIXTURES:
        audio, _ = render_performance(LIBRARY[fid])
        est = run_legacy_tempo(audio, 44100)
        out["tempo"][fid] = [[r(e["t"]), r(e["bpm"]), r(e["beat_time"])] for e in est[::4]]
    model = NoteModel()
    for fid in CHORD_FIXTURES:
        audio, truth = render_performance(LIBRARY[fid])
        out["chords"][fid] = [c["chord"] for c in run_legacy_chords(audio, 44100, truth["beats"], note_model=model)]
    for name, prof in PROFILES.items():
        for intensity in (None, 0.1, 0.3, 0.5, 0.7, 0.9):
            for bar in (0, 7):
                out["arranger"][f"{name}|{intensity}|{bar}"] = list(arrange(np.array(prof, float), 0.125, bar, intensity))
    return out


if __name__ == "__main__":
    GOLDEN.parent.mkdir(exist_ok=True)
    GOLDEN.write_text(json.dumps(build(), indent=0, sort_keys=True))
    print("wrote", GOLDEN)
