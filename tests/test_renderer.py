import numpy as np

from relay_rhythm.engine.instruments import Voice
from relay_rhythm.engine.renderer import RAMP, GainEnvelope, Mixer, db_to_lin

GAINS = {"guitar": 0.0, "bass": 0.0, "drums": 0.0}


def test_gain_change_starts_exactly_at_offset():
    env = GainEnvelope(1.0)
    out = env.render(512, [(200, 0.5)])
    assert np.all(out[:200] == 1.0)
    assert out[200] < 1.0
    assert np.isclose(out[200 + RAMP - 1], 0.5)
    assert np.all(np.isclose(out[200 + RAMP:], 0.5))


def test_ramp_continues_across_blocks():
    env = GainEnvelope(1.0)
    a = env.render(512, [(500, 0.0)])
    b = env.render(512, [])
    joined = np.concatenate([a, b])
    assert joined[499] == 1.0 and joined[500] < 1.0
    assert np.isclose(joined[500 + RAMP - 1], 0.0) and np.all(joined[500 + RAMP:] == 0.0)
    assert np.all(np.diff(joined[500:500 + RAMP]) < 0)


def test_voice_spanning_blocks_renders_once_at_exact_sample():
    m = Mixer(GAINS)
    m.add(Voice(700, "drums", np.ones(600, np.float32), 1.0, 0, 0))
    zero = np.zeros(512, np.float32)
    blocks = [m.render(s, 512, zero, {}, [])["drums"] for s in (0, 512, 1024, 1536)]
    out = np.concatenate(blocks)
    assert np.flatnonzero(out)[0] == 700 and np.flatnonzero(out)[-1] == 1299
    assert out.sum() == 600 and m.voices == []


def test_band_mute_silences_backing_not_guitar():
    m = Mixer(GAINS)
    m.add(Voice(0, "bass", np.ones(2048, np.float32), 1.0, 0, 0))
    g = np.ones(512, np.float32)
    out = m.render(0, 512, g, {}, [(0, 0.0)])
    assert np.all(out["guitar"] == 1.0)
    assert out["bass"][RAMP:].max() == 0.0


def test_drop_future_voices():
    m = Mixer(GAINS)
    for s in (100, 5000, 9000):
        m.add(Voice(s, "drums", np.ones(10, np.float32), 1.0, 0, 0))
    assert m.drop_voices_from(5000) == 2 and len(m.voices) == 1


def test_db_conversion():
    assert np.isclose(db_to_lin(-6.0206), 0.5, atol=1e-4)
