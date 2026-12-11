"""Tool input/output schemas shared by the HTTP API, the MCP server and the
model adapters. Pydantic validates every payload at the boundary."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..engine.plans import Operation


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Target(Strict):
    when: Literal["next_bar", "bar"] = "next_bar"
    bar: int | None = Field(None, ge=0, description="absolute bar number when when='bar'")


class GetStateIn(Strict):
    session_id: str


class ListRecentBarsIn(Strict):
    session_id: str
    max_bars: int = Field(8, ge=1, le=8)


class ListArrangementsIn(Strict):
    session_id: str


class PreviewPlanIn(Strict):
    session_id: str
    command_id: str
    operations: list[Operation] = Field(min_length=1, max_length=4)
    target: Target = Field(default_factory=Target)


class SchedulePlanIn(Strict):
    preview_id: str
    command_id: str


class CancelPlanIn(Strict):
    session_id: str
    plan_id: str


class PlanStatusIn(Strict):
    plan_id: str


class StopIn(Strict):
    session_id: str
    what: Literal["accompaniment", "playback"] = "accompaniment"


class ClarifyIn(Strict):
    session_id: str
    command_id: str
    kind: Literal["clarify", "refuse"]
    message: str = Field(max_length=300)


class CommandIn(Strict):
    text: str = Field(min_length=1, max_length=500)
    command_id: str | None = None
    planner: Literal["keyword", "text_llm"] = "keyword"
