"""Characterization of the V1 (legacy-v1 tag) analysis and arrangement code.

These pin current behavior, including known weaknesses (e.g. half-tempo lock
at 150 BPM), so refactors can't change it silently. They are not claims that
the behavior is correct; see docs/benchmark_report.md for accuracy.
"""

import json

import numpy as np
import pytest

from amp import bass, chords
from amp.notes import MODEL_RATE, WINDOW_SAMPLES, NoteModel
from drums.arranger import arrange
from drums.patterns import STYLES
from relay_rhythm.fixtures.synth import LIBRARY, pcm_sha256, render_performance
from relay_rhythm.legacy_harness import run_legacy_chords, run_legacy_tempo

import legacy_golden

GOLD = json.loads(legacy_golden.GOLDEN.read_text())


def test_model_file_hash_and_license():
    import hashlib
    from amp.notes import MODEL_PATH
    assert hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest() == GOLD["model_sha256"]
    assert "Apache License" in (MODEL_PATH.parent / "LICENSE").read_text()


@pytest.mark.parametrize("fid", sorted(GOLD["fixtures"]))
def test_fixture_audio_is_deterministic(fid):
    audio, _ = render_performance(LIBRARY[fid])
    assert pcm_sha256(audio) == GOLD["fixtures"][fid]


@pytest.mark.parametrize("fid", legacy_golden.TEMPO_FIXTURES)
def test_legacy_tempo_matches_golden(fid):
    audio, _ = render_performance(LIBRARY[fid])
    got = [[legacy_golden.r(e["t"]), legacy_golden.r(e["bpm"]), legacy_golden.r(e["beat_time"])]
           for e in run_legacy_tempo(audio, 44100)[::4]]
    want = GOLD["tempo"][fid]
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g[0] == w[0]
        assert (g[1] is None) == (w[1] is None)
        if g[1] is not None:
            assert g[1] == pytest.approx(w[1], rel=1e-3)
            assert g[2] == pytest.approx(w[2], abs=2e-3)


def test_legacy_tempo_known_octave_error_at_150():
    audio, _ = render_performance(LIBRARY["steady_150"])
    last = [e["bpm"] for e in run_legacy_tempo(audio, 44100) if e["bpm"]][-1]
    assert last == pytest.approx(75, rel=0.02)  # V1 folds 150 to half time


def test_legacy_tempo_warmup_is_three_seconds():
    audio, _ = render_performance(LIBRARY["steady_100"])
    first = next(e for e in run_legacy_tempo(audio, 44100) if e["bpm"])
    assert 3.0 <= first["t"] < 3.3


@pytest.mark.parametrize("fid", legacy_golden.CHORD_FIXTURES)
def test_legacy_chords_match_golden(fid):
    audio, truth = render_performance(LIBRARY[fid])
    got = [c["chord"] for c in run_legacy_chords(audio, 44100, truth["beats"], note_model=NoteModel())]
    assert got == GOLD["chords"][fid]


def test_legacy_chords_are_causal():
    audio, truth = render_performance(LIBRARY["steady_100"])
    for c in run_legacy_chords(audio, 44100, truth["beats"][:12]):
        assert c["available_at"] >= c["beat_start"]


def test_arranger_patterns_match_golden():
    for key, want in GOLD["arranger"].items():
        name, intensity, bar = key.split("|")
        intensity = None if intensity == "None" else float(intensity)
        got = arrange(np.array(legacy_golden.PROFILES[name], float), 0.125, int(bar), intensity)
        assert list(got) == want, key


def test_note_model_input_shape():
    model = NoteModel()
    inp = model._session.get_inputs()[0]
    assert inp.shape[1] == WINDOW_SAMPLES and inp.shape[2] == 1
    assert MODEL_RATE == 22050


def test_note_model_reads_e_minor():
    from relay_rhythm.fixtures.synth import Performance, Segment
    audio, _ = render_performance(Performance("em", [Segment(1, 100, ["Em"])], seed=0))
    profile = NoteModel().pitch_classes(audio[11025:11025 + 44100], 44100)
    top = set(np.argsort(profile)[-3:])
    assert top == {4, 7, 11}  # E G B


def test_note_model_empty_input_raises_in_v1():
    # Known V1 defect: no guard for empty input. The V2 wrapper guards it.
    with pytest.raises(ValueError):
        NoteModel().pitch_classes(np.zeros(0, np.float32), 44100)


def test_note_model_silence_returns_none():
    assert NoteModel().pitch_classes(np.zeros(22050, np.float32), 44100) is None


def test_chord_parsing_and_template_match():
    assert chords.parse_chords("Em G, D A5 Bbm") == {(4, "m"), (7, ""), (2, ""), (9, "5"), (10, "m")}
    for root in range(12):
        for q in ("", "m"):
            prof = chords.PLAIN_VECTORS[(root, q)]
            assert chords.match_chord(prof, plain=True)[:2] == (root, q)


def test_bass_helpers():
    assert bass.root_midi(4) == 40 and bass.root_midi(3) == 51
    assert bass.root_midi(4, octave=-1) == 28
    assert bass.BassLine._approach(40, 43) == 42 and bass.BassLine._approach(47, 43) == 44
    note = bass.pluck(82.4, 0.25, 44100)
    assert note.dtype == np.float32 and abs(np.abs(note).max() - 1) < 1e-3
    assert len(note) == int((0.25 + bass.RELEASE) * 44100)
    assert np.abs(note[-5:]).max() < 1e-3  # damped to ~0 by the release ramp


def test_patterns_are_16_steps():
    for groove, fill in STYLES.values():
        assert len(groove) == 16 and len(fill) == 16
