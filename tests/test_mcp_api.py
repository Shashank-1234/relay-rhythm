"""External MCP client against the same live session the API serves."""

import time

import httpx
import pytest

from relay_rhythm.control.mcp_client import McpBridge
from relay_rhythm.web.host import Host
from relay_rhythm.web.server import BackgroundServer


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    host = Host(tmp_path_factory.mktemp("serve"), use_note_model=False)
    srv = BackgroundServer(host).start()
    host.create_session(fixture="steady_100", mode="offline", session_id="s1")
    host.get("s1").runner.advance_to(12 * 44100)
    bridge = McpBridge(srv.url, host.token).start()
    yield host, srv, bridge
    bridge.close()
    srv.stop()
    host.close()


def test_mcp_discovers_tools(stack):
    _, _, bridge = stack
    names = {t["name"] for t in bridge.list_tools()}
    assert {"get_state", "list_recent_bars", "list_arrangements", "preview_plan", "schedule_plan",
            "cancel_plan", "get_plan_status", "respond_to_user", "stop_accompaniment"} <= names


def test_mcp_reads_same_session_and_schedules(stack):
    host, _, bridge = stack
    st = bridge.call("get_state", {"session_id": "s1"})
    assert st["ok"] and st["state"]["session_id"] == "s1"
    assert st["state"]["sample_index"] == host.get("s1").session.now
    bars = bridge.call("list_recent_bars", {"session_id": "s1", "max_bars": 4})
    assert bars["count"] >= 2
    pv = bridge.call("preview_plan", {"session_id": "s1", "command_id": "mcp-1",
                                      "operations": [{"op": "set_gain", "stem": "drums", "delta_db": -3}]})
    assert pv["ok"], pv
    sc = bridge.call("schedule_plan", {"preview_id": pv["preview_id"], "command_id": "mcp-1"})
    assert sc["ok"] and sc["status"] == "scheduled"
    host.get("s1").runner.advance_to(int((pv["predicted_target_s"] + 0.5) * 44100))
    stt = bridge.call("get_plan_status", {"plan_id": sc["plan_id"]})
    assert stt["status"] == "applied"
    assert host.get("s1").session.arrangement.drum_gain_db == -9.0


def test_mcp_wrong_session_and_bad_args(stack):
    _, _, bridge = stack
    assert bridge.call("get_state", {"session_id": "nope"})["error"] == "unknown_session"
    bad = bridge.call("preview_plan", {"session_id": "s1", "command_id": "mcp-2",
                                       "operations": [{"op": "set_gain", "stem": "drums", "gain_db": 40}]})
    assert bad["ok"] is False


def test_tool_endpoint_requires_token(stack):
    _, srv, _ = stack
    r = httpx.post(srv.url + "/tools/get_state", json={"session_id": "s1"})
    assert r.status_code == 401
    r = httpx.post(srv.url + "/tools/get_state", json={"session_id": "s1"},
                   headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401


def test_http_api_commands_and_render(stack):
    host, srv, _ = stack
    c = httpx.post(srv.url + "/sessions/s1/commands", json={"text": "bass quieter"}, timeout=10).json()
    assert c["status"] in ("scheduled", "failed", "refused"), c
    wav = httpx.get(srv.url + "/sessions/s1/render.wav", timeout=10)
    assert wav.status_code == 200 and wav.content[:4] == b"RIFF"
    st = httpx.get(srv.url + "/sessions/s1/state").json()
    assert st["session_id"] == "s1"
