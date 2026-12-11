"""The tool surface, in one place: names, typed inputs, descriptions and the
service call each makes. The HTTP API, the MCP server and the model adapters
all dispatch through `call_tool`, so they share validation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..engine.plans import Operation
from .schemas import Target
from .service import CommandService, err


class _In(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GetState(_In):
    session_id: str
    command_id: str | None = None


class ListRecentBars(_In):
    session_id: str
    max_bars: int = Field(8, ge=1, le=8)
    command_id: str | None = None


class ListArrangements(_In):
    session_id: str
    command_id: str | None = None


class PreviewPlan(_In):
    session_id: str
    command_id: str
    operations: list[Operation] = Field(min_length=1, max_length=4)
    target: Target = Field(default_factory=Target)


class SchedulePlan(_In):
    preview_id: str
    command_id: str


class CancelPlan(_In):
    session_id: str
    plan_id: str
    command_id: str | None = None


class GetPlanStatus(_In):
    plan_id: str
    command_id: str | None = None


class RespondToUser(_In):
    session_id: str
    command_id: str
    kind: Literal["clarify", "refuse"]
    message: str = Field(max_length=300)


class StopAccompaniment(_In):
    session_id: str
    command_id: str | None = None


TOOLS: dict[str, tuple[type[_In], str]] = {
    "get_state": (GetState, "Current session snapshot: bar, beat, tempo, chord, arrangement, loop, pending plans, "
                            "next feasible bar, and the allowed options. Read-only."),
    "list_recent_bars": (ListRecentBars, "The most recent complete bars (never the bar in progress) with bar "
                                         "numbers, sample bounds and chord summaries. Read-only; no audio."),
    "list_arrangements": (ListArrangements, "Arrangement history with IDs (arr-0 is the starting groove). "
                                            "Read-only."),
    "preview_plan": (PreviewPlan, "Validate operations and resolve the target bar without changing anything. "
                                  "Returns a preview_id and the resulting arrangement. Relative gain uses "
                                  "delta_db; relative drum intensity uses step."),
    "schedule_plan": (SchedulePlan, "Schedule a previewed plan to apply at its bar boundary. Idempotent per "
                                    "command_id. Returns the plan_id and status."),
    "cancel_plan": (CancelPlan, "Cancel a scheduled plan if it has not passed its commit cutoff."),
    "get_plan_status": (GetPlanStatus, "Status of a plan: scheduled, committed, applied, cancelled, rejected, "
                                       "expired or late."),
    "respond_to_user": (RespondToUser, "Ask one short clarifying question, or refuse an impossible or "
                                       "non-command request. Changes nothing."),
    "stop_accompaniment": (StopAccompaniment, "Immediately silence the backing band and cancel pending plans "
                                              "(local, not scheduled)."),
}


def call_tool(service: CommandService, name: str, args: dict) -> dict:
    if name not in TOOLS:
        return err("unknown_tool", f"no tool named {name!r}")
    model, _ = TOOLS[name]
    try:
        a = model.model_validate(args or {})
    except ValidationError as exc:
        first = exc.errors(include_url=False)[0]
        return err("invalid_arguments", f"{'.'.join(map(str, first['loc']))}: {first['msg']}")
    if name == "get_state":
        return service.get_state(a.session_id, a.command_id)
    if name == "list_recent_bars":
        return service.list_recent_bars(a.session_id, a.max_bars, a.command_id)
    if name == "list_arrangements":
        return service.list_arrangements(a.session_id, a.command_id)
    if name == "preview_plan":
        return service.preview_plan(a.session_id, a.command_id, [o.model_dump() for o in a.operations],
                                    a.target.model_dump())
    if name == "schedule_plan":
        return service.schedule_plan(a.preview_id, a.command_id)
    if name == "cancel_plan":
        return service.cancel_plan(a.session_id, a.plan_id, a.command_id)
    if name == "get_plan_status":
        return service.get_plan_status(a.plan_id, a.command_id)
    if name == "respond_to_user":
        return service.respond(a.session_id, a.command_id, a.kind, a.message)
    if name == "stop_accompaniment":
        return service.stop(a.session_id, "accompaniment", a.command_id)
    raise AssertionError(name)


def tool_schemas() -> list[dict]:
    """JSON schemas (Pydantic) for each tool's input."""
    return [{"name": n, "description": d, "input_schema": m.model_json_schema()} for n, (m, d) in TOOLS.items()]
