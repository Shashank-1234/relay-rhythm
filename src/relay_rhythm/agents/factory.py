"""Attach model-backed planners to a running host. The MCP bridge needs the
HTTP API to be up, so agents are built lazily on first use. Nothing here
spends money by itself: every model call goes through the spend ledger,
whose cap defaults to $0 (RELAY_API_BUDGET_USD)."""

from __future__ import annotations

import os
import threading

TEXT_MODEL = os.environ.get("RELAY_TEXT_MODEL", "gemini-3.8-flash")
LIVE_MODEL = os.environ.get("RELAY_LIVE_MODEL", "gemini-4-live")


class _Lazy:
    def __init__(self, build):
        self._build = build
        self._obj = None
        self._lock = threading.Lock()

    def get(self):
        with self._lock:
            if self._obj is None:
                self._obj = self._build()
            return self._obj

    def run_command(self, *a, **kw):
        return self.get().run_command(*a, **kw)

    def run_utterance(self, *a, **kw):
        return self.get().run_utterance(*a, **kw)


def attach_agents(host, api_url: str, run_id: str = "serve") -> None:
    from ..budget.ledger import SpendLedger
    from ..control.mcp_client import McpBridge
    from .backends import McpBackend
    from .live_adapter import LiveAgent
    from .text_adapter import GeminiTextModel, TextAgent

    ledger = SpendLedger()
    bridge_holder: dict = {}

    def backend():
        if "b" not in bridge_holder:
            bridge_holder["b"] = McpBackend(McpBridge(api_url, host.token).start())
        return bridge_holder["b"]

    host.agents["text_llm"] = _Lazy(lambda: TextAgent(GeminiTextModel(TEXT_MODEL), backend(), host.service,
                                                      ledger, run_id=f"{run_id}-text"))
    host.agents["voice"] = _Lazy(lambda: LiveAgent(LIVE_MODEL, backend(), host.service, ledger,
                                                   run_id=f"{run_id}-voice"))
