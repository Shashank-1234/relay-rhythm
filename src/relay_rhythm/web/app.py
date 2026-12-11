"""FastAPI app: thin browser UI, session API, SSE status and the
token-protected tool endpoint the MCP proxy calls. Bind to localhost only;
remote use needs auth/TLS in front (not provided)."""

from __future__ import annotations

import asyncio
import hmac
import json
import queue
from pathlib import Path

import numpy as np

from fastapi import Body, FastAPI, File, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from ..adapters.wav import WavError, decode_wav, encode_wav, resample
from ..control.keyword import run_keyword
from ..control.tools import call_tool, tool_schemas
from ..fixtures.synth import LIBRARY
from .host import Host

STATIC = Path(__file__).parent / "static"


class NewSession(BaseModel):
    fixture: str = "demo"
    mode: str = Field("paced", pattern="^(paced|offline)$")
    autoplay: bool = False
    tail_s: float = Field(4.0, ge=0, le=60)


class CommandBody(BaseModel):
    text: str = Field(min_length=1, max_length=500)
    planner: str = Field("keyword", pattern="^(keyword|text_llm)$")
    command_id: str | None = Field(None, max_length=64)


def create_app(host: Host) -> FastAPI:
    app = FastAPI(title="Relay Rhythm V2", version="2.0.0")
    app.state.host = host

    def hosted(sid: str):
        h = host.get(sid)
        if h is None:
            raise HTTPException(404, "no such session")
        return h

    def check_token(authorization: str | None):
        want = f"Bearer {host.token}"
        if not authorization or not hmac.compare_digest(authorization, want):
            raise HTTPException(401, "missing or bad token")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/fixtures")
    def fixtures():
        return {"fixtures": sorted(LIBRARY), "note": "procedurally generated synthetic guitar"}

    @app.post("/sessions")
    async def new_session(request: Request):
        ctype = request.headers.get("content-type", "")
        try:
            if ctype.startswith("multipart/"):
                form = await request.form()
                f = form.get("file")
                if f is None:
                    raise HTTPException(400, "file field required")
                data = await f.read()
                return host.create_session(wav=data, mode=str(form.get("mode", "paced")))
            body = NewSession.model_validate(await request.json() if await request.body() else {})
            return host.create_session(fixture=body.fixture, mode=body.mode, autoplay=body.autoplay,
                                       tail_s=body.tail_s)
        except (ValueError, WavError) as exc:
            raise HTTPException(400, str(exc))

    @app.get("/sessions")
    def list_sessions():
        return {"sessions": [{"session_id": sid, **h.meta, "transport": h.session.transport,
                              "finished": h.session.finished} for sid, h in host.sessions.items()]}

    @app.get("/sessions/{sid}/state")
    def state(sid: str):
        h = hosted(sid)
        snap = dict(h.session.snapshot())
        snap["seconds"] = round(snap["sample_index"] / h.session.rate, 3)
        snap["finished"] = h.session.finished
        return snap

    @app.post("/sessions/{sid}/play")
    def play(sid: str):
        h = hosted(sid)
        if h.runner.mode == "offline":
            h.runner.run_to_end(timeout=300)
            return {"ok": True, "finished": True}
        return h.session.post("resume").result(timeout=2)

    @app.post("/sessions/{sid}/pause")
    def pause(sid: str):
        return hosted(sid).session.post("pause").result(timeout=2)

    @app.post("/sessions/{sid}/seek")
    def seek(sid: str, seconds: float = Body(..., embed=True)):
        h = hosted(sid)
        return h.session.post("seek", int(seconds * h.session.rate)).result(timeout=5)

    @app.post("/sessions/{sid}/stop")
    def stop(sid: str, what: str = Body("accompaniment", embed=True)):
        hosted(sid)
        if what not in ("accompaniment", "playback"):
            raise HTTPException(400, "what must be accompaniment or playback")
        return host.service.stop(sid, what)

    @app.post("/sessions/{sid}/resume_accompaniment")
    def resume_acc(sid: str):
        hosted(sid)
        return host.service.resume_accompaniment(sid)

    @app.post("/sessions/{sid}/commands")
    async def command(sid: str, body: CommandBody, idempotency_key: str | None = Header(None)):
        hosted(sid)
        cid = body.command_id or idempotency_key
        if cid and cid in host.service.commands:
            return host.service.command_status(cid)
        if body.planner == "keyword":
            out = await asyncio.to_thread(run_keyword, host.service, sid, body.text, cid)
        else:
            agent = host.agents.get("text_llm")
            if agent is None:
                raise HTTPException(503, "text LLM planner not configured (needs GEMINI_API_KEY and budget)")
            out = await asyncio.to_thread(agent.run_command, sid, body.text, cid)
        return JSONResponse(json.loads(json.dumps(out, default=str)))

    @app.post("/sessions/{sid}/voice")
    async def voice(sid: str, request: Request, ptt_sample: int | None = None):
        """Push-to-talk utterance as a WAV body (the browser encodes its mic
        capture). Voice audio is held in memory for this call only: never
        journaled, mirrored to Kafka or written to disk."""
        hosted(sid)
        agent = host.agents.get("voice")
        if agent is None:
            raise HTTPException(503, "voice agent not configured (needs GEMINI_API_KEY and budget)")
        try:
            audio, rate = decode_wav(await request.body(), max_seconds=15)
        except WavError as exc:
            raise HTTPException(400, str(exc))
        pcm = (np.clip(resample(audio, rate, 16000), -1, 1) * 32767).astype(np.int16)
        out = await asyncio.to_thread(agent.run_utterance, sid, pcm, None, ptt_sample)
        out.pop("usage_snapshots", None)
        return JSONResponse(json.loads(json.dumps(out, default=str)))

    @app.get("/sessions/{sid}/commands/{cid}")
    def command_status(sid: str, cid: str):
        hosted(sid)
        return host.service.command_status(cid)

    @app.get("/sessions/{sid}/timeline")
    def timeline(sid: str):
        h = hosted(sid)
        q = lambda eng: {"bars": [b.summary() for b in eng.bars], "applied": list(eng.applied_log),
                         "plans": [p.model_dump(mode="json", exclude={"resolved", "loop_source"})
                                   for p in eng.plans.values()],
                         "arrangements": list(eng.arr_history)}
        return h.session.post("query", q).result(timeout=2)

    @app.get("/sessions/{sid}/events")
    async def events(sid: str, request: Request):
        hosted(sid)
        q = host.subscribe(sid)

        async def gen():
            try:
                yield "retry: 2000\n\n"
                while not await request.is_disconnected():
                    try:
                        rec = q.get_nowait()
                    except queue.Empty:
                        await asyncio.sleep(0.05)
                        continue
                    yield f"event: {rec['type']}\ndata: {json.dumps(rec, default=str)}\n\n"
            finally:
                host.unsubscribe(sid, q)
        return StreamingResponse(gen(), media_type="text/event-stream")

    @app.get("/sessions/{sid}/render.wav")
    def render_wav(sid: str, stem: str = "mix"):
        h = hosted(sid)
        get = (lambda eng: eng.mix()) if stem == "mix" else (lambda eng: eng.stem_arrays()[stem])
        if stem not in ("mix", "guitar", "bass", "drums"):
            raise HTTPException(400, "stem must be mix, guitar, bass or drums")
        audio = h.session.post("query", get).result(timeout=10)
        return Response(encode_wav(audio, h.session.rate), media_type="audio/wav",
                        headers={"Content-Disposition": f'attachment; filename="{sid}-{stem}.wav"'})

    # ---- tool endpoint for the MCP proxy and other local clients (token required)
    @app.get("/tools")
    def tools(authorization: str | None = Header(None)):
        check_token(authorization)
        return {"tools": tool_schemas()}

    @app.post("/tools/{name}")
    async def tool(name: str, args: dict = Body(default={}), authorization: str | None = Header(None)):
        check_token(authorization)
        out = await asyncio.to_thread(call_tool, host.service, name, args)
        return JSONResponse(json.loads(json.dumps(out, default=str)))

    return app
