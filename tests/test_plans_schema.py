import pytest
from pydantic import TypeAdapter, ValidationError

from relay_rhythm.engine.plans import Arrangement, Operation, StartLoop

OP = TypeAdapter(Operation)


def test_operations_are_a_closed_discriminated_set():
    assert OP.validate_python({"op": "set_gain", "stem": "drums", "delta_db": -3}).stem == "drums"
    with pytest.raises(ValidationError):
        OP.validate_python({"op": "exec", "code": "rm -rf /"})
    with pytest.raises(ValidationError):
        OP.validate_python({"op": "set_gain", "stem": "vocals", "gain_db": 0})
    with pytest.raises(ValidationError):
        OP.validate_python({"op": "set_bass_style", "style": "dubstep"})
    with pytest.raises(ValidationError):
        OP.validate_python({"op": "set_gain", "stem": "bass", "gain_db": 0, "midi": "90 40 7f"})


def test_loop_bars_bounded():
    assert StartLoop(bars=8).bars == 8
    with pytest.raises(ValidationError):
        StartLoop(bars=9)
    with pytest.raises(ValidationError):
        StartLoop(bars=0)


def test_arrangement_is_immutable():
    a = Arrangement()
    with pytest.raises(ValidationError):
        a.drum_gain_db = 0
    assert a.gain_db("drums") == a.drum_gain_db
