"""A scripted stand-in for a Gemini Live session, built from real
google.genai message types. Test-only: it exercises the adapter's protocol
handling (activity signals, tool call ids, responses, turn completion,
usage) without a network or key. Never a source of model-quality results."""

from __future__ import annotations

import asyncio

from google.genai import types


class FakeLive:
    def __init__(self, script: list[dict], usage_per_turn: dict | None = None, cumulative: bool = True):
        """script: list of {"name":..., "args":{...}} calls issued one per
        tool round after speech ends; args values may be callables taking the
        previous tool result."""
        self.script = list(script)
        self.q: asyncio.Queue = asyncio.Queue()
        self.sent_audio = 0
        self.activity = []
        self.responses = []
        self.usage = usage_per_turn or {"prompt": 1000, "response": 50}
        self.cumulative = cumulative
        self._turns = 0
        self._last = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def send_realtime_input(self, audio=None, activity_start=None, activity_end=None, **kw):
        if audio is not None:
            self.sent_audio += len(audio.data)
        if activity_start is not None:
            self.activity.append("start")
        if activity_end is not None:
            self.activity.append("end")
            await self._next()

    async def send_tool_response(self, function_responses):
        self.responses += function_responses
        self._last = function_responses[-1].response
        await self._next()

    def _usage(self):
        self._turns += 1
        k = self._turns if self.cumulative else 1
        return types.UsageMetadata(prompt_token_count=self.usage["prompt"] * k,
                                   response_token_count=self.usage["response"] * k,
                                   total_token_count=(self.usage["prompt"] + self.usage["response"]) * k,
                                   prompt_tokens_details=[types.ModalityTokenCount(modality="TEXT",
                                                                                   token_count=self.usage["prompt"] * k)],
                                   response_tokens_details=[types.ModalityTokenCount(modality="AUDIO",
                                                                                     token_count=self.usage["response"] * k)])

    async def _next(self):
        if self.script:
            step = self.script.pop(0)
            args = {k: (v(self._last) if callable(v) else v) for k, v in step.get("args", {}).items()}
            fc = types.FunctionCall(id=f"fc-{len(self.responses)}", name=step["name"], args=args)
            await self.q.put(types.LiveServerMessage(tool_call=types.LiveServerToolCall(function_calls=[fc])))
        else:
            await self.q.put(types.LiveServerMessage(server_content=types.LiveServerContent(
                model_turn=types.Content(parts=[types.Part(inline_data=types.Blob(data=b"\0" * 960,
                                                                                  mime_type="audio/pcm"))]),
                turn_complete=True), usage_metadata=self._usage()))

    async def receive(self):
        while True:
            msg = await self.q.get()
            yield msg
            if msg.server_content is not None and msg.server_content.turn_complete:
                return
