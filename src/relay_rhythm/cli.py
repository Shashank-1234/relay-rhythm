"""`relay` command line: render, serve, eval, replay, mcp, budget."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


def _load_input(args):
    from .adapters.wav import read_wav
    from .fixtures.synth import LIBRARY, pcm_sha256, render_performance
    if args.wav:
        audio, rate = read_wav(args.wav, 44100)
        return audio, {"input": str(args.wav), "synthetic": False, "pcm_sha256": pcm_sha256(audio)}
    audio, truth = render_performance(LIBRARY[args.fixture])
    return audio, {"input": f"fixture:{args.fixture}", "synthetic": True, "pcm_sha256": pcm_sha256(audio),
                   "truth_downbeats": truth["downbeats"], "truth_beats": truth["beats"]}


def cmd_render(args) -> int:
    from .adapters.wav import write_wav
    from .control.keyword import run_keyword
    from .control.service import CommandService
    from .engine.runner import EngineRunner
    from .engine.session import EngineConfig, EngineSession
    from .engine.source import ArraySource

    audio, meta = _load_input(args)
    events = []
    session = EngineSession("render", ArraySource(audio, 44100),
                            EngineConfig(use_note_model=not args.no_notes, tail_s=args.tail,
                                         lookahead_ms=args.lookahead_ms),
                            sink=lambda k, p, s: events.append({"type": k, "sample": s, **p}))
    service = CommandService(sink=lambda sid, k, p: events.append({"type": k, "sample": session.now, **p}))
    service.register(session)
    runner = EngineRunner(session, "offline").start()
    results = []
    try:
        for spec in sorted(args.command or [], key=lambda c: float(c.split(":", 1)[0])):
            at, text = spec.split(":", 1)
            runner.advance_to(int(float(at) * 44100))
            out = run_keyword(service, "render", text.strip())
            out.pop("trace", None)
            results.append({"at_s": float(at), "text": text.strip(), **out})
            print(f"[{float(at):6.2f}s] {text.strip()!r} -> {out['status']}"
                  + (f" ({out['message']})" if out.get("message") else "")
                  + (f" plan {out['plan_id']}" if out.get("plan_id") else ""))
        runner.run_to_end()
    finally:
        runner.stop()
    for r in results:
        if r.get("command_id"):
            r["final"] = service.command_status(r["command_id"])["status"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stems = session.stem_arrays()
    mix = session.mix()
    files = {"dry.wav": stems["guitar"], "bass.wav": stems["bass"], "drums.wav": stems["drums"], "mix.wav": mix}
    hashes = {}
    for name, data in files.items():
        write_wav(out / name, data, 44100)
        hashes[name] = hashlib.sha256((out / name).read_bytes()).hexdigest()
    peak = float(np.abs(mix).max())
    timeline = {"meta": {**{k: v for k, v in meta.items() if not k.startswith("truth")}, "sample_rate": 44100,
                         "block": session.config.block, "lookahead_ms": session.config.lookahead_ms,
                         "mix_peak": round(peak, 4), "clipped_samples": int(np.sum(np.abs(mix) >= 1.0)),
                         "files_sha256": hashes, "label": "software render; synthetic input" if meta["synthetic"]
                         else "software render"},
                "commands": results, "applied": session.applied_log,
                "bars": [b.summary() for b in session.bars], "events": events,
                "final_state": session.snapshot()}
    (out / "timeline.json").write_text(json.dumps(timeline, indent=1, default=str))
    print(f"wrote {out}/dry.wav bass.wav drums.wav mix.wav timeline.json  "
          f"({len(mix) / 44100:.1f}s, peak {peak:.2f}, {len(session.applied_log)} plans applied)")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="relay", description="Relay Rhythm V2")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("render", help="offline render of a fixture or WAV with optional scripted commands")
    r.add_argument("--fixture", default="demo")
    r.add_argument("--wav")
    r.add_argument("--out", default="out/render")
    r.add_argument("--command", action="append", help="'SECONDS:text', e.g. '12:loop the last four bars'")
    r.add_argument("--tail", type=float, default=0.0, help="seconds to keep rendering after the input ends")
    r.add_argument("--lookahead-ms", type=float, default=100.0)
    r.add_argument("--no-notes", action="store_true", help="skip Basic Pitch (spectral chords only)")
    r.set_defaults(fn=cmd_render)

    from . import cli_more
    cli_more.add_commands(sub)
    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
