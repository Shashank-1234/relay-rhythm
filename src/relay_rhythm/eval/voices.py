"""Synthetic voice clips (macOS `say`, local TTS) for the voice arm and the
negative corpus. Clearly labeled synthetic: not users, not evidence of human
generalization. Audio goes to runs/voices/ (git-ignored); the manifest with
hashes is committed.

    uv run python -m relay_rhythm.eval.voices
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from ..adapters.wav import read_wav, resample, write_wav
from ..fixtures.synth import LIBRARY, render_performance

OUT = Path("runs/voices")
LEAD_SILENCE_S = 0.25          # PTT pressed slightly before speaking, released 0.25 s after
TAIL_SILENCE_S = 0.25

NEGATIVE_SPEECH = [
    "that was a great take", "I think we should practice the bridge later", "what time is it",
    "my guitar needs new strings", "la la la la, la la la", "this sounds amazing",
    "did you hear that note", "let me tune up for a second", "it is so loud outside today",
    "I love this song", "okay, here we go", "remember to call mom after practice",
]
NEG_VOICES = ["Samantha", "Moira", "Daniel", "Rishi", "Karen", "Tessa"]
MUSIC_FIXTURES = ["steady_80", "steady_120", "novel_chords_110", "sparse_70", "eighths_120", "noisy_100"]


def tts(text: str, voice: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        aiff, wav = Path(d) / "t.aiff", Path(d) / "t.wav"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@16000", "-c", "1", str(aiff), str(wav)],
                       check=True, capture_output=True)
        audio, rate = read_wav(wav)
    assert rate == 16000
    pad = lambda s: np.zeros(int(s * 16000), np.float32)          # noqa: E731
    return np.concatenate([pad(LEAD_SILENCE_S), audio.astype(np.float32), pad(TAIL_SILENCE_S)])


def music_clip(fixture: str, seconds: float, offset_s: float = 6.0) -> np.ndarray:
    audio, _ = render_performance(LIBRARY[fixture])
    seg = audio[int(offset_s * 44100):int((offset_s + seconds) * 44100)]
    return resample(seg, 44100, 16000).astype(np.float32)


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)) + 1e-12)


def mix_at_snr(speech: np.ndarray, music: np.ndarray, snr_db: float) -> np.ndarray:
    """Speech-to-music RMS ratio over the whole clip; peak-normalized to
    -1 dBFS only if the sum would clip."""
    music = np.resize(music, len(speech))
    music = music * (rms(speech) / rms(music)) / (10 ** (snr_db / 20))
    out = speech + music
    peak = float(np.max(np.abs(out)))
    return (out / peak * 0.89 if peak > 0.89 else out).astype(np.float32)


def _save(path: Path, audio: np.ndarray, meta: dict) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_wav(path, audio, 16000)
    data = path.read_bytes()
    return {**meta, "path": str(path), "sha256": hashlib.sha256(data).hexdigest(),
            "seconds": round(len(audio) / 16000, 3), "synthetic": True}


def build() -> dict:
    gen = {"tts": "macOS say + afconvert LEI16@16000 mono", "os": platform.platform(),
           "lead_silence_s": LEAD_SILENCE_S, "tail_silence_s": TAIL_SILENCE_S}
    out = {"generator": gen, "splits": {}, "negatives": []}
    for split in ("dev", "final"):
        m = json.loads(Path(f"eval/manifests/{split}.json").read_text())
        rows = []
        for c in m["cases"]:
            a = tts(c["command"]["text"], c["voice"])
            rows.append(_save(OUT / split / f"{c['case_id']}.wav", a,
                              {"case_id": c["case_id"], "voice": c["voice"], "text": c["command"]["text"]}))
        out["splits"][split] = rows
    neg = []
    for i, text in enumerate(NEGATIVE_SPEECH):
        voice = NEG_VOICES[i % len(NEG_VOICES)]
        neg.append(_save(OUT / "negatives" / f"N-speech-{i:02d}.wav", tts(text, voice),
                         {"clip_id": f"N-speech-{i:02d}", "stratum": "speech_clean", "voice": voice, "text": text}))
    for i, fx in enumerate(MUSIC_FIXTURES):
        neg.append(_save(OUT / "negatives" / f"N-music-{i:02d}.wav", music_clip(fx, 3.0),
                         {"clip_id": f"N-music-{i:02d}", "stratum": "music_only", "fixture": fx}))
    for j, snr in enumerate([10.0, 0.0]):
        for i in range(6):
            text = NEGATIVE_SPEECH[(i * 2 + j) % len(NEGATIVE_SPEECH)]
            voice = NEG_VOICES[(i + 3) % len(NEG_VOICES)]
            sp = tts(text, voice)
            mixed = mix_at_snr(sp, music_clip(MUSIC_FIXTURES[i], len(sp) / 16000 + 0.1), snr)
            cid = f"N-mix{int(snr):02d}-{i:02d}"
            neg.append(_save(OUT / "negatives" / f"{cid}.wav", mixed,
                             {"clip_id": cid, "stratum": f"speech_music_{int(snr)}dB", "voice": voice, "text": text,
                              "music_fixture": MUSIC_FIXTURES[i], "snr_db": snr}))
    out["negatives"] = neg
    out["negative_minutes"] = round(sum(r["seconds"] for r in neg) / 60, 3)
    return out


def main() -> None:
    m = build()
    for split in m["splits"].values():
        for r in split:
            r.pop("path")
    for r in m["negatives"]:
        r.pop("path")
    Path("eval/manifests/voices.json").write_text(json.dumps(m, indent=1) + "\n")
    print({k: len(v) for k, v in m["splits"].items()}, "negatives", len(m["negatives"]), m["negative_minutes"], "min")


if __name__ == "__main__":
    main()
