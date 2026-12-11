"""Typed arrangement state and scheduled plans (spec 3.3). Operations are a
closed, enumerated set: no code, MIDI bytes, hardware pulses or
model-supplied timestamps. Bounds are enforced here, server side."""

from __future__ import annotations

from enum import Enum
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field

from amp.bass import BASS_STYLES

GAIN_MIN_DB = -36.0
GAIN_MAX_DB = 6.0
DEFAULT_RELATIVE_DB = 3.0          # "quieter"/"louder" without a number
MAX_LOOP_BARS = 8
STEMS = ("drums", "bass", "guitar")
# V1 arranger intensity bands (drums/arranger.py INTENSITY_LEVELS), named.
# "auto" lets the guitar's feel decide, as V1 did with intensity=None.
DRUM_LEVELS = {"calm": 0.1, "steady": 0.3, "auto": None, "driving": 0.7, "crazy": 0.9}
DRUM_LEVEL_ORDER = ["calm", "steady", "auto", "driving", "crazy"]


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SetDrumIntensity(Frozen):
    op: Literal["set_drum_intensity"] = "set_drum_intensity"
    level: Literal["calm", "steady", "auto", "driving", "crazy"] | None = None
    step: int | None = Field(None, ge=-4, le=4, description="relative change in DRUM_LEVEL_ORDER")


class SetGain(Frozen):
    op: Literal["set_gain"] = "set_gain"
    stem: Literal["drums", "bass", "guitar"]
    gain_db: float | None = Field(None, description="absolute level")
    delta_db: float | None = Field(None, description="relative change")


class SetBassStyle(Frozen):
    op: Literal["set_bass_style"] = "set_bass_style"
    style: Literal["drive", "eighths", "kick", "pedal"]


class StartLoop(Frozen):
    op: Literal["start_loop"] = "start_loop"
    bars: int = Field(ge=1, le=MAX_LOOP_BARS)


class StopLoop(Frozen):
    op: Literal["stop_loop"] = "stop_loop"


class RecallArrangement(Frozen):
    op: Literal["recall_arrangement"] = "recall_arrangement"
    arrangement_id: str


Operation = Annotated[Union[SetDrumIntensity, SetGain, SetBassStyle, StartLoop, StopLoop, RecallArrangement],
                      Field(discriminator="op")]

assert set(SetBassStyle.model_fields["style"].annotation.__args__) == set(BASS_STYLES)


GAIN_FIELD = {"drums": "drum_gain_db", "bass": "bass_gain_db", "guitar": "guitar_gain_db"}


class Arrangement(Frozen):
    drums: str = "auto"
    drum_gain_db: float = -6.0
    bass: str = "drive"
    bass_gain_db: float = -6.0
    guitar_gain_db: float = 0.0

    def gain_db(self, stem: str) -> float:
        return getattr(self, GAIN_FIELD[stem])


class PlanStatus(str, Enum):
    scheduled = "scheduled"
    committed = "committed"     # past the cutoff: events are being generated with it
    applied = "applied"
    cancelled = "cancelled"
    rejected = "rejected"
    expired = "expired"
    late = "late"


TERMINAL = {PlanStatus.applied, PlanStatus.cancelled, PlanStatus.rejected, PlanStatus.expired, PlanStatus.late}


class LoopSource(Frozen):
    """A past half-open interval [start, end) of complete bars, frozen when
    the command was received."""

    bars: int
    first_bar: int
    start_sample: int
    end_sample: int
    bar_starts: tuple[int, ...]


class ArrangementPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan_id: str
    command_id: str
    session_id: str
    epoch: int
    expected_arrangement_version: int
    beat_grid_version: int
    target_bar: int
    target_beat: int = 1
    predicted_target_sample: int
    expires_at_sample: int
    operations: list[Operation]
    resolved: Arrangement             # arrangement after the operations
    loop_source: LoopSource | None = None
    stop_loop: bool = False
    origin: str = "unknown"
    status: PlanStatus = PlanStatus.scheduled
    reason: str | None = None
    committed_target_sample: int | None = None
    actual_sample: int | None = None
