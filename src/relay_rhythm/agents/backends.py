"""Where agent tool calls go. McpBackend is the flagship path (real MCP
tools/call to the proxy of the authoritative service); DirectBackend calls
the same service in-process and is the labeled baseline."""

from __future__ import annotations

import copy

from ..control.tools import TOOLS, call_tool, tool_schemas
from .prompt import HIDDEN_ARGS


def _inline_refs(schema: dict) -> dict:
    """Inline $defs/$ref and drop keywords provider schemas reject."""
    defs = schema.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(copy.deepcopy(defs[node["$ref"].split("/")[-1]]))
            out = {}
            for k, v in node.items():
                if k in ("$defs", "title", "discriminator", "additionalProperties"):
                    continue
                if k == "oneOf":
                    k = "anyOf"
                out[k] = walk(v)
            props = out.get("properties", {})
            if isinstance(props.get("op"), dict) and "const" in props["op"]:
                out["required"] = sorted(set(out.get("required", [])) | {"op"})
                props["op"].pop("default", None)
            return out
        if isinstance(node, list):
            return [walk(x) for x in node]
        return node
    return walk(schema)


def model_declarations() -> list[dict]:
    """Function declarations for the model: the tool schemas with the IDs the
    adapter injects removed, refs inlined."""
    out = []
    for t in tool_schemas():
        s = _inline_refs(t["input_schema"])
        props = {k: v for k, v in s.get("properties", {}).items() if k not in HIDDEN_ARGS}
        req = [r for r in s.get("required", []) if r not in HIDDEN_ARGS]
        params = {"type": "object", "properties": props}
        if req:
            params["required"] = req
        out.append({"name": t["name"], "description": t["description"], "parameters_json_schema": params})
    return out


class _Backend:
    kind = "abstract"

    def inject(self, name: str, args: dict, session_id: str, command_id: str) -> dict:
        args = dict(args or {})
        fields = TOOLS[name][0].model_fields
        if "session_id" in fields:
            args["session_id"] = session_id
        if "command_id" in fields:
            args["command_id"] = command_id
        return args


class DirectBackend(_Backend):
    kind = "direct"

    def __init__(self, service):
        self.service = service

    def call(self, name, args, session_id, command_id):
        if name not in TOOLS:
            return {"ok": False, "error": "unknown_tool", "message": f"no tool {name}"}
        return call_tool(self.service, name, self.inject(name, args, session_id, command_id))


class McpBackend(_Backend):
    kind = "mcp"

    def __init__(self, bridge):
        self.bridge = bridge
        self.names = {t["name"] for t in bridge.list_tools()}

    def call(self, name, args, session_id, command_id):
        if name not in self.names:
            return {"ok": False, "error": "unknown_tool", "message": f"no tool {name}"}
        return self.bridge.call(name, self.inject(name, args, session_id, command_id))
