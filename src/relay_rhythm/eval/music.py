"""Musical-grid evidence against independent synthetic ground truth.

For each deterministic fixture:
- tempo lock-on: time from the first true beat (and from each tempo change)
  to 3 consecutive estimates within +/-5% of the true tempo; half/double
  errors counted separately. V1 = the unmodified legacy TempoTracker on its
  0.25 s cadence; V2 = the engine's committed grid tempo sampled on the same
  cadence (V2 reuses the V1 estimator; differences come from grid policy).
- grid alignment: engine beat samples vs true beats (after lock): |error|
  p50/p95, precision/recall at 70 ms; downbeats: bar starts vs true downbeats.
- chord recognition: per true chord change, first stable (2 consecutive
  beats) correct chord used by the band, delay from the change; split by
  repeated (chord seen before in the take) vs novel. V1 = legacy detector on
  true beats; V2 = engine.

    uv run python -m relay_rhythm.eval.music --out runs/eval/music
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from ..engine.runner import EngineRunner
from ..engine.session import EngineConfig, EngineSession
from ..engine.source import ArraySource
from ..fixtures.synth import LIBRARY, render_performance
from ..legacy_harness import run_legacy_chords, run_legacy_tempo
from .metrics import describe

RATE = 44100
TOL = 0.05
GRID_TOL_S = 0.070
FIXTURES = ["steady_65", "steady_80", "steady_100", "steady_120", "steady_150", "eighths_120", "gradual_90_120",
            "sudden_100_140", "silence_gap", "sparse_70", "novel_chords_110", "noisy_100"]
HELD_OUT = ["eval_92", "eval_104", "eval_112", "eval_126"]     # not used for the phase calibration


def true_bpm_at(truth: dict, t: float) -> float:
    beats = np.asarray(truth["beats"]) / RATE
    i = int(np.searchsorted(beats, t, side="right")) - 1
    return float(truth["beat_bpm"][min(max(i, 0), len(truth["beat_bpm"]) - 1)])


def classify(est: float | None, ref: float) -> str:
    if est is None:
        return "none"
    for k, name in ((1, "ok"), (2, "double"), (0.5, "half")):
        if abs(est - ref * k) <= TOL * ref * k:
            return name
    return "other"


def lock_on(series: list[tuple[float, float | None]], truth: dict, start_t: float, end_t: float) -> dict:
    run = 0
    octave = {"half": 0, "double": 0}
    for t, est in series:
        if t < start_t or t > end_t:
            continue
        c = classify(est, true_bpm_at(truth, t - 0.01))
        if c in octave:
            octave[c] += 1
        run = run + 1 if c == "ok" else 0
        if run == 3:
            return {"lock_s": round(t - start_t, 3), "octave_samples": octave}
    return {"lock_s": None, "octave_samples": octave}


def segments(truth: dict) -> list[tuple[float, float]]:
    """(start, end) seconds of each constant-tempo stretch (+ the ramp start)."""
    b = np.asarray(truth["beats"]) / RATE
    bpm = np.asarray(truth["beat_bpm"])
    cuts = [0] + [i for i in range(1, len(bpm)) if abs(bpm[i] - bpm[i - 1]) > 0.08 * bpm[i - 1]]
    out = []
    for j, c in enumerate(cuts):
        end = b[cuts[j + 1]] if j + 1 < len(cuts) else b[-1] + 60 / bpm[-1]
        out.append((float(b[c]), float(end)))
    return out


def run_engine(audio: np.ndarray, use_notes: bool) -> dict:
    beats, tempo = [], []
    eng = EngineSession("m", ArraySource(audio, RATE), EngineConfig(use_note_model=use_notes, tail_s=0.5))
    orig = eng._on_beat

    def spy(beat):
        beats.append((beat.sample, beat.beat_in_bar, beat.grid_version))
        orig(beat)
    eng._on_beat = spy
    chord_log = []
    orig_bass = eng.band.bass_voices

    def bass_spy(sample, pos, count, step_seconds, style, bar):
        out = orig_bass(sample, pos, count, step_seconds, style, bar)
        if pos % 4 == 0:
            from amp.chords import chord_name
            c = eng.band.bass.chord
            chord_log.append((sample, None if c is None else chord_name(*c)))
        return out
    eng.band.bass_voices = bass_spy
    run = EngineRunner(eng, "offline").start()
    t = 0.25
    while not eng.finished:
        run.advance_to(int(t * RATE))
        tempo.append((t, eng.grid.bpm if eng.grid.locked else None))
        t += 0.25
        if t * RATE > len(audio) + RATE:
            break
    run.run_to_end()
    run.stop()
    return {"beats": beats, "tempo": tempo, "bars": [b.summary() for b in eng.bars], "chord_log": chord_log}


def nearest_errors(pred: list[int], truth: list[int], after: int) -> list[float]:
    p = np.asarray(sorted(pred))
    out = []
    for t in truth:
        if t < after or not len(p):
            continue
        i = int(np.searchsorted(p, t))
        cands = [p[j] for j in (i - 1, i) if 0 <= j < len(p)]
        out.append(1000 * min(abs(c - t) for c in cands) / RATE)
    return out


def pr(pred: list[int], truth: list[int], after: int, end: int) -> tuple[float, float]:
    tol = GRID_TOL_S * RATE
    pred = [x for x in pred if after <= x <= end]
    truth = [x for x in truth if after <= x <= end]
    tp_p = sum(any(abs(x - t) <= tol for t in truth) for x in pred)
    tp_t = sum(any(abs(x - t) <= tol for x in pred) for t in truth)
    return (tp_p / len(pred) if pred else 0.0, tp_t / len(truth) if truth else 0.0)


def chord_delays(per_beat: list[tuple[int, str | None]], truth: dict) -> list[dict]:
    """per_beat: (beat_start_sample, chord used). For each true chord change,
    delay to the first beat where the chord is correct for 2 beats running."""
    down = truth["downbeats"]
    names = truth["bar_chords"]
    seen = set()
    rows = []
    for i, (d, name) in enumerate(zip(down, names)):
        if name in (None, "N", "silence") or (i > 0 and names[i - 1] == name):
            seen.add(name)
            continue
        repeated = name in seen
        seen.add(name)
        nxt = down[i + 1] if i + 1 < len(down) else d + 4 * (down[1] - down[0])
        cand = [(s, c) for s, c in per_beat if d - (down[1] - down[0]) // 8 <= s < nxt]
        hit = None
        for k in range(len(cand) - 1):
            if _same_chord(cand[k][1], name) and _same_chord(cand[k + 1][1], name):
                hit = cand[k][0]
                break
        rows.append({"bar": i, "chord": name, "repeated": repeated,
                     "delay_ms": None if hit is None else round(1000 * (hit - d) / RATE, 1)})
    return rows


def _same_chord(a: str | None, b: str) -> bool:
    if a is None:
        return False
    norm = lambda x: x.replace(":maj", "").replace("maj", "").replace(":min", "m").replace("min", "m")  # noqa: E731
    return norm(a) == norm(b) or (b.endswith("5") and norm(a).rstrip("m") == b[:-1])


def analyse(fid: str, use_notes: bool) -> dict:
    audio, truth = render_performance(LIBRARY[fid])
    first = truth["beats"][0] / RATE
    segs = segments(truth)
    v1 = run_legacy_tempo(audio, RATE)
    v1_series = [(r["t"], r["bpm"]) for r in v1]
    t0 = time.perf_counter()
    eng = run_engine(audio, use_notes)
    wall = time.perf_counter() - t0
    res = {"fixture": fid, "split": "held_out" if fid in HELD_OUT else "dev", "seconds": round(len(audio) / RATE, 2), "segments": [(round(a, 2), round(b, 2)) for a, b in segs],
           "engine_wall_s": round(wall, 2)}
    res["tempo"] = {"v1": [lock_on(v1_series, truth, max(a, first), b) for a, b in segs],
                    "v2": [lock_on(eng["tempo"], truth, max(a, first), b) for a, b in segs]}
    lock_sample = next((s for s, _, _ in eng["beats"]), None)
    # score up to half a beat after the last true beat (the decay tail has no beats)
    end = int(truth["beats"][-1] + (truth["beats"][-1] - truth["beats"][-2]) / 2)
    if lock_sample is not None:
        pred = [s for s, _, _ in eng["beats"]]
        res["grid"] = {"first_beat_s": round(lock_sample / RATE, 3),
                       "beat_abs_err_ms": describe(nearest_errors(pred, truth["beats"], lock_sample), "ms"),
                       "beat_precision_recall_70ms": [round(x, 4) for x in pr(pred, truth["beats"], lock_sample, end)]}
        down = [s for s, bib, _ in eng["beats"] if bib == 1]
        derr = nearest_errors(down, truth["downbeats"], lock_sample)
        res["grid"]["downbeat_abs_err_ms"] = describe(derr, "ms")
        res["grid"]["downbeat_precision_recall_70ms"] = [round(x, 4) for x in pr(down, truth["downbeats"], lock_sample, end)]
    v1c = run_legacy_chords(audio, RATE, list(truth["beats"]))
    res["chords_v1_on_true_beats"] = chord_delays([(r["beat_start"], r["chord"]) for r in v1c], truth)
    res["chords_v2_engine"] = chord_delays(eng["chord_log"], truth)
    for k in ("chords_v1_on_true_beats", "chords_v2_engine"):
        rows = res[k]
        res[k + "_summary"] = {
            grp: {"changes": len(sel), "recognized": sum(r["delay_ms"] is not None for r in sel),
                  "delay_ms": describe([r["delay_ms"] for r in sel if r["delay_ms"] is not None], "ms")}
            for grp, sel in (("repeated", [r for r in rows if r["repeated"]]),
                             ("novel", [r for r in rows if not r["repeated"]]))}
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/eval/music")
    ap.add_argument("--no-notes", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for fid in FIXTURES + HELD_OUT:
        r = analyse(fid, not a.no_notes)
        rows.append(r)
        g = r.get("grid", {})
        print(fid, "v1", [x["lock_s"] for x in r["tempo"]["v1"]], "v2", [x["lock_s"] for x in r["tempo"]["v2"]],
              "beat p95", g.get("beat_abs_err_ms", {}).get("p95"), "down p95", g.get("downbeat_abs_err_ms", {}).get("p95"),
              "PR", g.get("beat_precision_recall_70ms"), flush=True)
    (out / "music.json").write_text(json.dumps(rows, indent=1, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
