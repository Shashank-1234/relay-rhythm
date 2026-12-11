"""Arm B: text LLM tool planner (Gemini generateContent, manual function
calling). Also the reasoning core reused by the modular voice baseline.

Every model call is preceded by a pessimistic ledger reservation and
settled from that response's usage_metadata (per-call counts for
generateContent). Bounded to MAX_TOOL_CALLS tool calls and the service's
command deadline; no retries of paid calls.
"""

from __future__ import annotations

import json
import time

from ..budget.rates import cost_usd
from ..control.service import CommandService
from .backends import model_declarations
from .prompt import PROMPT_SHA256, SYSTEM_INSTRUCTION

MAX_TOOL_CALLS = 8
MAX_MODEL_TURNS = 9
MAX_OUTPUT_TOKENS = 1024
THINKING_BUDGET = 512
TERMINAL_TOOLS = {"respond_to_user", "stop_accompaniment"}


class ModelReply:
    def __init__(self, calls: list[dict], text: str, usage: dict, raw_content=None):
        self.calls = calls          # [{"id":..., "name":..., "args":{...}}]
        self.text = text
        self.usage = usage          # prompt/candidates/thoughts token counts
        self.raw_content = raw_content


class GeminiTextModel:
    """Thin wrapper over google-genai so tests can swap in a fake."""

    def __init__(self, model: str, api_key: str | None = None, seed: int = 7):
        from google import genai
        self.genai = genai
        self.model = model
        self.client = genai.Client(api_key=api_key)
        self.seed = seed
        self.decls = model_declarations()

    def start(self, user_text: str):
        from google.genai import types
        return [types.Content(role="user", parts=[types.Part.from_text(text=user_text)])]

    def generate(self, contents) -> ModelReply:
        from google.genai import types
        cfg = types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION, temperature=0.0, seed=self.seed,
            max_output_tokens=MAX_OUTPUT_TOKENS,
            thinking_config=types.ThinkingConfig(thinking_budget=THINKING_BUDGET),
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in self.decls])],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))
        resp = self.client.models.generate_content(model=self.model, contents=contents, config=cfg)
        content = resp.candidates[0].content if resp.candidates else None
        calls, text = [], ""
        for part in (content.parts if content and content.parts else []):
            if part.function_call:
                calls.append({"id": part.function_call.id, "name": part.function_call.name,
                              "args": dict(part.function_call.args or {})})
            elif part.text and not getattr(part, "thought", False):
                text += part.text
        u = resp.usage_metadata
        usage = {"prompt": u.prompt_token_count or 0, "candidates": u.candidates_token_count or 0,
                 "thoughts": u.thoughts_token_count or 0, "total": u.total_token_count or 0} if u else None
        return ModelReply(calls, text, usage, content)

    def extend(self, contents, reply: ModelReply, results: list[tuple[dict, dict]]):
        from google.genai import types
        if reply.raw_content is not None:
            contents.append(reply.raw_content)
        parts = [types.Part(function_response=types.FunctionResponse(id=c["id"], name=c["name"], response=r))
                 for c, r in results]
        contents.append(types.Content(role="user", parts=parts))
        return contents

    def estimate_usd(self, contents) -> float:
        approx_in = 4000 + len(json.dumps([str(c) for c in contents])) // 3
        return cost_usd(self.model, in_text=approx_in, out_text=MAX_OUTPUT_TOKENS + THINKING_BUDGET)

    def actual_usd(self, usage: dict | None) -> float | None:
        if not usage:
            return None
        return cost_usd(self.model, in_text=usage["prompt"], out_text=usage["candidates"] + usage["thoughts"])


class ScriptedModel:
    """Fake/recorded model: returns predetermined replies in order. Used in
    tests and labeled deterministic replay; never a source of model-quality
    results."""

    model = "scripted"

    def __init__(self, replies: list[dict]):
        self.replies = list(replies)

    def start(self, user_text):
        return [{"role": "user", "text": user_text}]

    def generate(self, contents) -> ModelReply:
        if not self.replies:
            return ModelReply([], "", None)
        r = self.replies.pop(0)
        calls = [{"id": f"call-{i}", **c} for i, c in enumerate(r.get("calls", []))]
        return ModelReply(calls, r.get("text", ""), r.get("usage"))

    def extend(self, contents, reply, results):
        contents.append({"model": reply.calls, "results": [r for _, r in results]})
        return contents

    def estimate_usd(self, contents):
        return 0.0

    def actual_usd(self, usage):
        return 0.0


class TextAgent:
    def __init__(self, model, backend, service: CommandService, ledger=None, run_id: str = "adhoc",
                 recorder=None, clock_ns=time.monotonic_ns):
        self.model = model
        self.backend = backend
        self.service = service
        self.ledger = ledger
        self.run_id = run_id
        self.recorder = recorder
        self.clock_ns = clock_ns

    def run_command(self, session_id: str, text: str, command_id: str | None = None,
                    reference_sample: int | None = None, received_ns: int | None = None,
                    source: str = "text_llm") -> dict:
        rec = self.service.begin_command(session_id, text, source, command_id, reference_sample, received_ns)
        if not rec.get("ok"):
            return rec
        cid = rec["command_id"]
        contents = self.model.start(text)
        trace, cost, tool_calls, error = [], 0.0, 0, None
        deadline = self.service.commands[cid].deadline_ns
        for turn in range(MAX_MODEL_TURNS):
            if self.clock_ns() > deadline:
                error = "deadline"
                break
            rid = None
            if self.ledger is not None and self.model.model != "scripted":
                rid = self.ledger.reserve(self.run_id, f"{cid}:{turn}", self.model.model,
                                          self.model.estimate_usd(contents))
            t0 = self.clock_ns()
            try:
                reply = self.model.generate(contents)
            except Exception as exc:          # no retry: count it, settle pessimistically
                if rid is not None:
                    cost += self.ledger.settle(rid, None, basis="error")
                error = f"model_error:{type(exc).__name__}:{str(exc)[:120]}"
                break
            if rid is not None:
                cost += self.ledger.settle(rid, self.model.actual_usd(reply.usage), reply.usage)
            step = {"turn": turn, "model_ms": (self.clock_ns() - t0) / 1e6, "calls": reply.calls,
                    "text": reply.text[:300], "usage": reply.usage}
            if self.recorder is not None:
                self.recorder.append({"command_id": cid, "turn": turn,
                                      "calls": [{"name": c["name"], "args": c["args"]} for c in reply.calls],
                                      "text": reply.text, "usage": reply.usage})
            if not reply.calls:
                trace.append(step)
                break
            results = []
            stop = False
            for c in reply.calls:
                tool_calls += 1
                if tool_calls > MAX_TOOL_CALLS:
                    res = {"ok": False, "error": "tool_budget", "message": "tool call limit reached"}
                    stop = True
                else:
                    res = self.backend.call(c["name"], c["args"], session_id, cid)
                results.append((c, res))
                if c["name"] in TERMINAL_TOOLS:
                    stop = True
            step["results"] = [r for _, r in results]
            trace.append(step)
            if stop:
                break
            contents = self.model.extend(contents, reply, results)
        status = self.service.command_status(cid)
        if status["status"] in ("interpreting", "previewed", "received"):
            self.service.finish_command(cid, "failed", error or "planner ended without an action or reply")
            status = self.service.command_status(cid)
        return {**status, "trace": trace, "cost_usd": round(cost, 6), "tool_call_count": tool_calls,
                "error": error, "model": self.model.model, "prompt_sha256": PROMPT_SHA256,
                "backend": self.backend.kind}
