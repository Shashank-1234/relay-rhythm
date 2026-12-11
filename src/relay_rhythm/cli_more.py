"""Subcommands beyond render."""

from __future__ import annotations

import os


def cmd_serve(args) -> int:
    import uvicorn

    from .web.app import create_app
    from .web.host import Host
    publisher = None
    if args.kafka:
        from .events.kafka import KafkaPublisher
        publisher = KafkaPublisher(args.kafka)
    host = Host(args.runs, publisher=publisher, audio_device=args.audio)
    tok = host.write_token(os.path.join(args.runs, "token"))
    if args.agent:
        from .agents.factory import attach_agents
        attach_agents(host, f"http://127.0.0.1:{args.port}")
    print(f"Relay Rhythm on http://127.0.0.1:{args.port}  (tool token in {tok})")
    try:
        uvicorn.run(create_app(host), host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        host.close()
    return 0


def cmd_mcp(args) -> int:
    from .control.mcp_server import main
    main()
    return 0


def cmd_budget(args) -> int:
    import json

    from .budget.ledger import SpendLedger
    led = SpendLedger()
    print(json.dumps({**led.summary(args.run or ""), "remaining_usd": round(led.remaining(), 4),
                      "ledger": str(led.path)}, indent=1))
    return 0


def add_commands(sub) -> None:
    b = sub.add_parser("budget", help="show the persistent spend ledger")
    b.add_argument("--run", help="run id prefix")
    b.set_defaults(fn=cmd_budget)
    s = sub.add_parser("serve", help="run the local app/API (localhost only)")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--runs", default="runs/serve")
    s.add_argument("--audio", action="store_true", help="also play through the default audio device")
    s.add_argument("--kafka", help="bootstrap servers, e.g. localhost:9092 (journal mirrors to Kafka)")
    s.add_argument("--agent", action="store_true", help="attach the text LLM planner (needs key and budget)")
    s.set_defaults(fn=cmd_serve)
    m = sub.add_parser("mcp", help="stdio MCP server proxying to a running `relay serve`")
    m.set_defaults(fn=cmd_mcp)
