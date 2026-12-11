"""Synchronous wrapper around an MCP stdio client session.

Spawns `python -m relay_rhythm.control.mcp_server` (the proxy) and talks MCP
over its stdin/stdout on a private event-loop thread. Agents call
`bridge.call(name, args)`; every call is a real MCP tools/call round trip.
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time

from mcp import Client
from mcp.client.stdio import StdioServerParameters


class McpBridge:
    def __init__(self, api_url: str, token: str, timeout_s: float = 10.0):
        self.params = StdioServerParameters(
            command=sys.executable, args=["-m", "relay_rhythm.control.mcp_server"],
            env={"RELAY_API_URL": api_url, "RELAY_API_TOKEN": token,
                 "PYTHONPATH": os.pathsep.join(p for p in sys.path if p)})
        self.timeout_s = timeout_s
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client", daemon=True)
        self._client: Client | None = None
        self._cm = None
        self.calls = 0
        self.call_ms: list[float] = []

    def _run(self, coro, timeout=None):
        return asyncio.run_coroutine_threadsafe(coro, self._loop).result(timeout or self.timeout_s + 5)

    def start(self) -> "McpBridge":
        self._thread.start()

        async def connect():
            self._cm = Client(self.params, read_timeout_seconds=self.timeout_s)
            self._client = await self._cm.__aenter__()
        self._run(connect(), timeout=60)
        return self

    def list_tools(self) -> list[dict]:
        async def go():
            res = await self._client.list_tools()
            return [{"name": t.name, "description": t.description,
                     "input_schema": getattr(t, "input_schema", None) or getattr(t, "inputSchema", None)}
                    for t in res.tools]
        return self._run(go())

    def call(self, name: str, args: dict) -> dict:
        async def go():
            return await self._client.call_tool(name, args)
        t0 = time.perf_counter()
        res = self._run(go())
        self.calls += 1
        self.call_ms.append((time.perf_counter() - t0) * 1000)
        structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
        if structured is not None:
            out = structured.get("result", structured) if isinstance(structured, dict) else structured
        else:
            text = "".join(getattr(c, "text", "") for c in (res.content or []))
            try:
                out = json.loads(text)
            except json.JSONDecodeError:
                out = {"ok": False, "error": "non_json_tool_result", "message": text[:200]}
        if getattr(res, "is_error", False) or getattr(res, "isError", False):
            if isinstance(out, dict):
                out.setdefault("ok", False)
        return out

    def close(self) -> None:
        if self._cm is not None:
            try:
                self._run(self._cm.__aexit__(None, None, None), timeout=10)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)
