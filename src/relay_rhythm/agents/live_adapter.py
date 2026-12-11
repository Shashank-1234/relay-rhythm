"""Arm C: native voice agent over the Gemini Live API.

Per utterance (push-to-talk):
1. Open a fresh Live connection *before* the utterance starts (no stale
   context from earlier cases; the handshake is timed separately as cold
   start). Automatic VAD is disabled: the client sends activity_start /
   activity_end, i.e. PTT press / release.
2. Stream 16 kHz s16le mono chunks paced at their real duration. The speech
   end time is when the final chunk is sent (its last sample has been
   "captured" by then under pacing).
3. Each function call is checked against the tool list and forwarded through
   the backend (flagship: MCP). Responses go back with the same call id.
4. Model audio is required by native-audio models; it is counted and
   discarded (never played over the music). It is billable and budgeted.

Every call is reserved pessimistically in the ledger and settled from
usage_metadata. All raw usage snapshots are recorded so cumulative versus
per-turn semantics can be verified against real responses.
"""

from __future__ import annotations

import asyncio
import os
import time

import numpy as np

from ..budget.rates import AUDIO_TOKENS_PER_SECOND, cost_usd
from ..control.service import CommandService
from .backends import model_declarations
from .prompt import PROMPT_SHA256, SYSTEM_INSTRUCTION

CHUNK_MS = 100
MAX_TOOL_CALLS = 8
POST_SPEECH_TIMEOUT_S = 15.0
SETTLE_GRACE_S = 1.5        # after a terminal tool, wait this long for turn_complete
TERMINAL = {"respond_to_user", "stop_accompaniment", "schedule_plan", "cancel_plan"}


def pessimistic_usd(model: str, speech_s: float, max_tool_calls: int = MAX_TOOL_CALLS) -> float:
    """Upper bound used for the reservation (see docs/decisions.md):
    audio in at 32 tok/s + 2 s margin, context re-billed on every model step
    (up to tool calls + 1 steps of 10k text tokens), up to 20 s of audio out
    and 1k text/thinking tokens per step."""
    steps = max_tool_calls + 1
    return cost_usd(model, in_audio=(speech_s + 2) * AUDIO_TOKENS_PER_SECOND, in_text=steps * 10_000,
                    out_text=steps * 1_000, out_audio=20 * 25)


def settle_usd(model: str, snapshots: list[dict]) -> tuple[float | None, str]:
    """Cost from usage snapshots. If token counts never decrease across the
    snapshots they are treated as cumulative (use the last); otherwise as
    per-turn deltas (sum). The rule is recorded with the result."""
    if not snapshots:
        return None, "no_usage"
    totals = [s.get("total", 0) for s in snapshots]
    cumulative = all(b >= a for a, b in zip(totals, totals[1:])) and len(snapshots) > 1
    use = [snapshots[-1]] if cumulative else snapshots
    agg = {"in_text": 0, "in_audio": 0, "out_text": 0, "out_audio": 0}
    for s in use:
        for k in agg:
            agg[k] += s.get(k, 0)
    return cost_usd(model, **agg), ("cumulative_last" if cumulative else "sum_of_deltas")


def _usage_snapshot(u) -> dict:
    def by_modality(details):
        out = {"TEXT": 0, "AUDIO": 0}
        for d in details or []:
            m = str(getattr(d, "modality", "")).split(".")[-1].upper()
            out["AUDIO" if "AUDIO" in m else "TEXT"] += d.token_count or 0
        return out
    p = by_modality(u.prompt_tokens_details)
    r = by_modality(u.response_tokens_details)
    prompt, resp = u.prompt_token_count or 0, u.response_token_count or 0
    # Unattributed tokens are billed at the higher rate of their direction
    p["AUDIO"] += max(0, prompt - p["TEXT"] - p["AUDIO"])
    r["AUDIO"] += max(0, resp - r["TEXT"] - r["AUDIO"])
    return {"prompt": prompt, "response": resp, "thoughts": u.thoughts_token_count or 0,
            "tool_use_prompt": u.tool_use_prompt_token_count or 0, "total": u.total_token_count or 0,
            "in_text": p["TEXT"] + (u.tool_use_prompt_token_count or 0), "in_audio": p["AUDIO"],
            "out_text": r["TEXT"] + (u.thoughts_token_count or 0), "out_audio": r["AUDIO"]}


class LiveAgent:
    def __init__(self, model: str, backend, service: CommandService, ledger=None, run_id: str = "adhoc",
                 api_key: str | None = None, connect=None, pace: bool = True, chunk_ms: int = CHUNK_MS,
                 subcap_usd: float | None = None, subcap_prefix: str | None = None):
        self.model = model
        self.backend = backend
        self.service = service
        self.ledger = ledger
        self.run_id = run_id
        self.pace = pace
        self.chunk_ms = chunk_ms
        self.subcap = (subcap_usd, subcap_prefix)
        self._connect = connect
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")

    def _config(self):
        from google.genai import types
        return types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction=SYSTEM_INSTRUCTION,
            tools=[types.Tool(function_declarations=[types.FunctionDeclaration(**d) for d in model_declarations()])],
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(disabled=True)),
            input_audio_transcription=types.AudioTranscriptionConfig(),
            output_audio_transcription=types.AudioTranscriptionConfig(),
            temperature=0.0, max_output_tokens=1024)

    def connect(self):
        if self._connect is not None:
            return self._connect()
        from google import genai
        client = genai.Client(api_key=self.api_key, http_options={"api_version": "v1beta"})
        return client.aio.live.connect(model=self.model, config=self._config())

    def run_utterance(self, session_id: str, pcm16: np.ndarray, command_id: str | None = None,
                      engine_reference_sample: int | None = None, armed: bool = True,
                      before_press=None) -> dict:
        """pcm16: int16 mono at 16 kHz containing the whole PTT window."""
        if not armed:
            # PTT not pressed: nothing is sent anywhere, nothing can change.
            return {"status": "not_armed", "provider_request": False, "cost_usd": 0.0}
        speech_s = len(pcm16) / 16000
        rid = None
        if self.ledger is not None:
            rid = self.ledger.reserve(self.run_id, command_id or "utt", self.model,
                                      pessimistic_usd(self.model, speech_s), self.subcap[0], self.subcap[1])
        result = {"model": self.model, "prompt_sha256": PROMPT_SHA256, "backend": self.backend.kind,
                  "speech_s": round(speech_s, 3), "provider_request": True}
        try:
            result.update(asyncio.run(self._run(session_id, pcm16, command_id, engine_reference_sample,
                                                before_press)))
        except Exception as exc:
            result.setdefault("error", f"{type(exc).__name__}: {str(exc)[:200]}")
        usd, rule = settle_usd(self.model, result.get("usage_snapshots", []))
        if self.ledger is not None and rid is not None:
            basis = "usage_metadata:" + rule if usd is not None else "pessimistic"
            if result.get("error") and usd is not None:
                basis += "+error"
            usd = self.ledger.settle(rid, usd, {"snapshots": result.get("usage_snapshots", [])}, basis)
        result["cost_usd"] = round(usd or 0.0, 6)
        result["usage_rule"] = rule
        cid = result.get("command_id")
        if cid:
            st = self.service.command_status(cid)
            if st["status"] in ("received", "interpreting", "previewed"):
                self.service.finish_command(cid, "failed", result.get("error") or "no action or reply")
                st = self.service.command_status(cid)
            result.update({"status": st["status"], "plan_id": st["plan_id"], "message": st["message"],
                           "stages_ns": st["stages_ns"]})
        return result

    async def _run(self, session_id, pcm16, command_id, ref_sample, before_press=None) -> dict:
        from google.genai import types
        out = {"tool_calls": [], "usage_snapshots": [], "audio_out_bytes": 0, "cancelled_ids": [],
               "input_transcript": "", "output_transcript": "", "timeline_ns": {}}
        tl = out["timeline_ns"]
        tl["connect_start"] = time.monotonic_ns()
        async with self.connect() as live:
            tl["connected"] = time.monotonic_ns()
            out["handshake_ms"] = (tl["connected"] - tl["connect_start"]) / 1e6
            if before_press is not None:          # warm session: wait for the scripted PTT moment
                await asyncio.to_thread(before_press)
            rec = self.service.begin_command(session_id, "<voice>", "voice", command_id, ref_sample,
                                             received_ns=time.monotonic_ns())
            cid = rec["command_id"]
            out["command_id"] = cid
            done = asyncio.Event()
            speech_ended = asyncio.Event()
            state = {"terminal_at": None, "tool_calls": 0}

            async def receiver():
                while not done.is_set():
                    async for msg in live.receive():
                        if msg.usage_metadata is not None:
                            out["usage_snapshots"].append(_usage_snapshot(msg.usage_metadata))
                        sc = msg.server_content
                        if sc is not None:
                            if sc.model_turn and sc.model_turn.parts:
                                for part in sc.model_turn.parts:
                                    if part.inline_data and part.inline_data.data:
                                        out["audio_out_bytes"] += len(part.inline_data.data)
                            if sc.input_transcription and sc.input_transcription.text:
                                out["input_transcript"] += sc.input_transcription.text
                            if sc.output_transcription and sc.output_transcription.text:
                                out["output_transcript"] += sc.output_transcription.text
                            if sc.turn_complete and speech_ended.is_set():
                                tl.setdefault("turn_complete", time.monotonic_ns())
                                if state["terminal_at"] is not None or not out["tool_calls"]:
                                    done.set()
                        if msg.tool_call_cancellation is not None:
                            out["cancelled_ids"] += list(msg.tool_call_cancellation.ids or [])
                        if msg.tool_call is not None:
                            responses = []
                            for fc in msg.tool_call.function_calls or []:
                                state["tool_calls"] += 1
                                t_req = time.monotonic_ns()
                                tl.setdefault("first_tool_request", t_req)
                                if state["tool_calls"] > MAX_TOOL_CALLS:
                                    res = {"ok": False, "error": "tool_budget", "message": "tool call limit"}
                                else:
                                    res = await asyncio.to_thread(self.backend.call, fc.name, dict(fc.args or {}),
                                                                  session_id, cid)
                                t_ret = time.monotonic_ns()
                                out["tool_calls"].append({"id": fc.id, "name": fc.name, "args": dict(fc.args or {}),
                                                          "ok": res.get("ok"), "error": res.get("error"),
                                                          "request_ns": t_req, "return_ns": t_ret,
                                                          "before_speech_end": not speech_ended.is_set()})
                                if fc.name in TERMINAL and res.get("ok", True):
                                    state["terminal_at"] = t_ret
                                responses.append(types.FunctionResponse(id=fc.id, name=fc.name, response=res))
                            await live.send_tool_response(function_responses=responses)
                        if done.is_set():
                            break
                    else:
                        await asyncio.sleep(0)

            recv = asyncio.create_task(receiver())
            await live.send_realtime_input(activity_start=types.ActivityStart())
            tl["ptt_press"] = time.monotonic_ns()
            step = int(16000 * self.chunk_ms / 1000)
            t0 = time.monotonic()
            for k, i in enumerate(range(0, len(pcm16), step)):
                if self.pace:
                    # chunk k is complete (captured) at t0 + (k+1)*chunk duration
                    delay = t0 + (k + 1) * self.chunk_ms / 1000 * min(1.0, (len(pcm16) - i) / step) - time.monotonic()
                    if delay > 0:
                        await asyncio.sleep(delay)
                chunk = pcm16[i:i + step].astype("<i2").tobytes()
                await live.send_realtime_input(audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000"))
            tl["speech_end"] = time.monotonic_ns()
            await live.send_realtime_input(activity_end=types.ActivityEnd())
            tl["ptt_release_sent"] = time.monotonic_ns()
            self.service.commands[cid].deadline_ns = tl["speech_end"] + int(POST_SPEECH_TIMEOUT_S * 1e9)
            speech_ended.set()

            async def watchdog():
                while not done.is_set():
                    now = time.monotonic_ns()
                    if now > tl["speech_end"] + POST_SPEECH_TIMEOUT_S * 1e9:
                        out["error"] = "timeout"
                        done.set()
                    elif state["terminal_at"] and now > state["terminal_at"] + SETTLE_GRACE_S * 1e9:
                        done.set()
                    await asyncio.sleep(0.02)
            wd = asyncio.create_task(watchdog())
            await done.wait()
            recv.cancel()
            wd.cancel()
            for t in (recv, wd):
                try:
                    await t
                except (asyncio.CancelledError, Exception):
                    pass
        tl["closed"] = time.monotonic_ns()
        return out
