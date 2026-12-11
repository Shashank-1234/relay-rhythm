"""stdio MCP server for Relay Rhythm.

This process holds no musical state. Every tool forwards to the running
host's loopback tool endpoint (`relay serve`), authenticated with the
host's token, so an external MCP client and the in-app agents act on the
same authoritative session.

Environment: RELAY_API_URL (default http://127.0.0.1:8765), RELAY_API_TOKEN
or RELAY_API_TOKEN_FILE (default runs/serve/token).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

import httpx
from mcp.server.mcpserver import MCPServer

from ..engine.plans import Operation
from .schemas import Target
from .tools import TOOLS

API = os.environ.get("RELAY_API_URL", "http://127.0.0.1:8765")


def _token() -> str:
    tok = os.environ.get("RELAY_API_TOKEN")
    if tok:
        return tok
    return Path(os.environ.get("RELAY_API_TOKEN_FILE", "runs/serve/token")).read_text().strip()


_client: httpx.Client | None = None


def _call(name: str, args: dict) -> dict:
    global _client
    if _client is None:
        _client = httpx.Client(base_url=API, headers={"Authorization": f"Bearer {_token()}"}, timeout=10)
    args = {k: v for k, v in args.items() if v is not None}
    r = _client.post(f"/tools/{name}", json=args)
    if r.status_code != 200:
        return {"ok": False, "error": f"http_{r.status_code}", "message": r.text[:200]}
    return r.json()


mcp = MCPServer("relay-rhythm", instructions="Control a Relay Rhythm backing band session. Inspect state and "
                "history before planning; preview, then schedule; confirm with get_plan_status.")


@mcp.tool(description=TOOLS["get_state"][1])
def get_state(session_id: str, command_id: str | None = None) -> dict:
    return _call("get_state", locals())


@mcp.tool(description=TOOLS["list_recent_bars"][1])
def list_recent_bars(session_id: str, max_bars: int = 8, command_id: str | None = None) -> dict:
    return _call("list_recent_bars", locals())


@mcp.tool(description=TOOLS["list_arrangements"][1])
def list_arrangements(session_id: str, command_id: str | None = None) -> dict:
    return _call("list_arrangements", locals())


@mcp.tool(description=TOOLS["preview_plan"][1])
def preview_plan(session_id: str, command_id: str, operations: list[Operation], target: Target | None = None) -> dict:
    return _call("preview_plan", {"session_id": session_id, "command_id": command_id,
                                  "operations": [o.model_dump() for o in operations],
                                  "target": (target or Target()).model_dump()})


@mcp.tool(description=TOOLS["schedule_plan"][1])
def schedule_plan(preview_id: str, command_id: str) -> dict:
    return _call("schedule_plan", locals())


@mcp.tool(description=TOOLS["cancel_plan"][1])
def cancel_plan(session_id: str, plan_id: str, command_id: str | None = None) -> dict:
    return _call("cancel_plan", locals())


@mcp.tool(description=TOOLS["get_plan_status"][1])
def get_plan_status(plan_id: str, command_id: str | None = None) -> dict:
    return _call("get_plan_status", locals())


@mcp.tool(description=TOOLS["respond_to_user"][1])
def respond_to_user(session_id: str, command_id: str, kind: Literal["clarify", "refuse"], message: str) -> dict:
    return _call("respond_to_user", locals())


@mcp.tool(description=TOOLS["stop_accompaniment"][1])
def stop_accompaniment(session_id: str, command_id: str | None = None) -> dict:
    return _call("stop_accompaniment", locals())


def main() -> None:
    mcp.run("stdio")


if __name__ == "__main__":
    main()
