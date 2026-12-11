import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from relay_rhythm.engine.grid import GridTracker

RATE = 44100


def drive(grid, bpm, beat_time, until, block=512, start=0, onset=None, fresh=True):
    beats = []
    now = start
    est = (bpm, beat_time, 0.5)
    while now < until:
        if fresh:
            est = (bpm, beat_time, 0.5)   # a new estimate object every block
        beats += grid.update(est, now, onset)
        now += block
    return beats, now


def test_no_beats_before_lock_in():
    g = GridTracker(RATE, 4410)
    beats, _ = drive(g, 120, 0.5, RATE - 512)
    assert beats == [] and not g.locked


@pytest.mark.parametrize("bars", [8, 16, 32])
def test_no_drift_at_noninteger_period(bars):
    bpm = 97.0                       # 27278.35... samples per beat
    period = 60 * RATE / bpm
    g = GridTracker(RATE, 4410)
    beats, _ = drive(g, bpm, 0.25, int(RATE * 1.5 + bars * 4 * period))
    assert len(beats) >= bars * 4
    first = beats[0].sample
    for k, b in enumerate(beats):
        ideal = first + k * period
        assert abs(b.sample - ideal) <= 1.0, (k, b.sample, ideal)


def test_beats_are_committed_ahead_and_monotonic():
    g = GridTracker(RATE, 4410)
    beats, _ = drive(g, 120, 0.5, RATE * 10)
    samples = [b.sample for b in beats]
    assert samples == sorted(samples) and len(set(samples)) == len(samples)
    assert [b.beat_in_bar for b in beats[:5]] == [1, 2, 3, 4, 1]


def test_unlock_bumps_version():
    g = GridTracker(RATE, 4410)
    drive(g, 120, 0.5, RATE * 3)
    v = g.version
    g.update(None, RATE * 3)
    assert not g.locked and g.version == v + 1


def test_tempo_jump_bumps_version_and_keeps_spacing():
    g = GridTracker(RATE, 4410)
    beats, now = drive(g, 100, 0.3, RATE * 4)
    v = g.version
    more, _ = drive(g, 130, now / RATE, RATE * 8, start=now)
    assert g.version == v + 1
    allb = beats + more
    for a, b in zip(allb, allb[1:]):
        assert b.sample - a.sample > 0.4 * a.period


def test_first_onset_sets_downbeat():
    g = GridTracker(RATE, 4410)
    period = 60 * RATE / 120
    onset = int(0.5 * RATE + 3 * period)     # take started on what the tracker calls beat 4
    beats, _ = drive(g, 120, 0.5, RATE * 6, onset=onset)
    for b in beats:
        k = round((b.sample - onset) / period)
        assert (b.beat_in_bar == 1) == (k % 4 == 0)


@settings(max_examples=40, deadline=None)
@given(bpm=st.floats(60, 160), phase=st.floats(0, 1), block=st.sampled_from([64, 256, 512, 1024]),
       look=st.integers(600, 9000))
def test_property_beats_never_negative_or_in_the_past(bpm, phase, block, look):
    g = GridTracker(RATE, look)
    now = 0
    last = -1
    while now < RATE * 6:
        for b in g.update((bpm, phase, 0.4), now):
            assert b.sample >= now >= 0
            assert b.sample > last
            last = b.sample
        now += block
