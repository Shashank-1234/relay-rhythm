"""WAV input/output with the standard library only. Accepts decoded PCM
WAV (8/16/24/32-bit integer); rejects anything else rather than guessing.
Resampling to the engine rate happens here, never in the audio path."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np

MAX_BYTES = 25 * 1024 * 1024
MAX_SECONDS = 120.0


class WavError(ValueError):
    pass


def decode_wav(data: bytes, max_seconds: float = MAX_SECONDS) -> tuple[np.ndarray, int]:
    """Mono float32 in [-1, 1] and the file's sample rate."""
    if len(data) > MAX_BYTES:
        raise WavError(f"file larger than {MAX_BYTES} bytes")
    try:
        with wave.open(io.BytesIO(data)) as w:
            channels, width, rate, frames = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
            if w.getcomptype() != "NONE":
                raise WavError("compressed WAV not supported")
            if frames / rate > max_seconds:
                raise WavError(f"longer than {max_seconds:.0f} s")
            raw = w.readframes(frames)
    except (wave.Error, EOFError) as exc:
        raise WavError(f"not a PCM WAV file: {exc}") from exc
    if width == 1:
        pcm = (np.frombuffer(raw, np.uint8).astype(np.float32) - 128) / 128
    elif width == 2:
        pcm = np.frombuffer(raw, "<i2").astype(np.float32) / 32768
    elif width == 3:
        b = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        v = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        v = np.where(v >= 1 << 23, v - (1 << 24), v)
        pcm = v.astype(np.float32) / (1 << 23)
    elif width == 4:
        pcm = np.frombuffer(raw, "<i4").astype(np.float32) / (1 << 31)
    else:
        raise WavError(f"unsupported sample width {width}")
    pcm = pcm.reshape(-1, channels).mean(axis=1)
    return pcm.astype(np.float32), rate


def resample(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Band-limited enough for analysis and monitoring: a windowed-sinc
    anti-alias filter when downsampling, then linear interpolation. Done
    once, outside the audio path."""
    if src_rate == dst_rate:
        return audio.astype(np.float32, copy=False)
    if dst_rate < src_rate:
        cutoff = 0.45 * dst_rate / src_rate
        n = np.arange(-64, 65)
        h = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(len(n))
        audio = np.convolve(audio, h / h.sum(), mode="same")
    duration = len(audio) / src_rate
    t_dst = np.arange(int(round(duration * dst_rate))) / dst_rate
    return np.interp(t_dst, np.arange(len(audio)) / src_rate, audio).astype(np.float32)


def read_wav(path: str | Path, rate: int | None = None) -> tuple[np.ndarray, int]:
    audio, src = decode_wav(Path(path).read_bytes(), max_seconds=float("inf"))
    if rate is not None and rate != src:
        return resample(audio, src, rate), rate
    return audio, src


def encode_wav(audio: np.ndarray, rate: int) -> bytes:
    pcm = np.clip(np.round(np.asarray(audio, np.float64) * 32767), -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


def write_wav(path: str | Path, audio: np.ndarray, rate: int) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(encode_wav(audio, rate))
