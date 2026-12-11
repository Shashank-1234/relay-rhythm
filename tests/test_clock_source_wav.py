import io
import wave

import numpy as np
import pytest

from relay_rhythm.adapters.wav import WavError, decode_wav, encode_wav, resample
from relay_rhythm.engine.clock import VirtualClock, bar_samples, beat_samples
from relay_rhythm.engine.source import ArraySource


def test_virtual_clock_advances_only_by_frames():
    c = VirtualClock(44100)
    c.advance(512)
    c.advance(512)
    assert c.sample_index() == 1024
    with pytest.raises(ValueError):
        c.advance(-1)


def test_tempo_budgets():
    assert bar_samples(120) == 88200          # 2 s bar
    assert beat_samples(120) / 4 == 5512.5    # 125 ms sixteenth
    assert 512 / 44100 * 1000 == pytest.approx(11.61, abs=0.01)


def test_array_source_reads_in_order_and_pads():
    src = ArraySource(np.arange(1000, dtype=np.float32), 44100)
    blocks = []
    while (b := src.read(512)) is not None:
        blocks.append(b)
    assert [b.start_sample for b in blocks] == [0, 512]
    assert blocks[1].frames == 512 and blocks[1].pcm[488:].sum() == 0
    assert src.exhausted()


def test_wav_roundtrip_16bit():
    x = (0.5 * np.sin(np.arange(4410) / 10)).astype(np.float32)
    y, rate = decode_wav(encode_wav(x, 44100))
    assert rate == 44100 and np.abs(x - y).max() < 1e-4


def test_wav_stereo_24bit_decodes_to_mono():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(2), w.setsampwidth(3), w.setframerate(48000)
        frames = np.array([[1 << 22, -(1 << 22)]] * 10, np.int32)
        raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in frames.ravel())
        w.writeframes(raw)
    y, rate = decode_wav(buf.getvalue())
    assert rate == 48000 and len(y) == 10 and np.allclose(y, 0)


def test_wav_rejects_garbage_and_long_files():
    with pytest.raises(WavError):
        decode_wav(b"RIFF1234notawav")
    long = encode_wav(np.zeros(44100 * 3, np.float32), 44100)
    with pytest.raises(WavError):
        decode_wav(long, max_seconds=2)


def test_resample_preserves_duration_and_tone():
    t = np.arange(48000) / 48000
    x = np.sin(2 * np.pi * 440 * t).astype(np.float32)
    y = resample(x, 48000, 44100)
    assert len(y) == 44100
    spec = np.abs(np.fft.rfft(y))
    assert abs(np.argmax(spec) - 440) <= 1
