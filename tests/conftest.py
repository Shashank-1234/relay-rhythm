import pytest

from relay_rhythm.control.service import CommandService
from relay_rhythm.engine.runner import EngineRunner
from relay_rhythm.engine.session import EngineConfig, EngineSession
from relay_rhythm.engine.source import ArraySource
from relay_rhythm.fixtures.synth import LIBRARY, render_performance

RATE = 44100


class Rig:
    def __init__(self, fid="steady_100", note_model=False, **cfg):
        self.audio, self.truth = render_performance(LIBRARY[fid])
        self.events = []
        self.session = EngineSession("s1", ArraySource(self.audio, RATE),
                                     EngineConfig(use_note_model=note_model, **cfg),
                                     sink=lambda k, p, s: self.events.append((k, s, p)))
        self.service = CommandService(sink=lambda sid, k, p: self.events.append((k, None, p)))
        self.service.register(self.session)
        self.runner = EngineRunner(self.session, "offline").start()

    def at(self, seconds):
        self.runner.advance_to(int(seconds * RATE))
        return self

    def bar_starts(self):
        return {p["bar"]: s for k, s, p in self.events if k == "bar.started"}

    def close(self):
        self.runner.stop()


@pytest.fixture
def rig():
    rigs = []

    def make(*a, **k):
        r = Rig(*a, **k)
        rigs.append(r)
        return r
    yield make
    for r in rigs:
        r.close()
