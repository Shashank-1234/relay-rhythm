import numpy as np

from relay_rhythm.agents.backends import DirectBackend
from relay_rhythm.agents.fake_live import FakeLive
from relay_rhythm.agents.live_adapter import LiveAgent, pessimistic_usd, settle_usd


def speech(seconds=1.0):
    return (np.sin(np.arange(int(16000 * seconds)) / 5) * 8000).astype(np.int16)


def test_live_ptt_flow_schedules_via_tools(rig):
    r = rig().at(14)
    script = [{"name": "get_state", "args": {}},
              {"name": "preview_plan", "args": {"operations": [{"op": "set_gain", "stem": "drums", "delta_db": -3}]}},
              {"name": "schedule_plan", "args": {"preview_id": lambda last: last["preview_id"]}}]
    fake = FakeLive(script)
    agent = LiveAgent("gemini-4-live", DirectBackend(r.service), r.service, connect=lambda: fake, pace=True)
    out = agent.run_utterance("s1", speech(0.5))
    assert fake.activity == ["start", "end"] and fake.sent_audio == 16000
    assert out["status"] == "scheduled", out
    assert [t["name"] for t in out["tool_calls"]] == ["get_state", "preview_plan", "schedule_plan"]
    assert [fr.id for fr in fake.responses] == ["fc-0", "fc-1", "fc-2"]      # ids round-trip
    assert not any(t["before_speech_end"] for t in out["tool_calls"])
    tl = out["timeline_ns"]
    assert tl["speech_end"] - tl["ptt_press"] >= 0.45e9                        # paced, not one burst
    assert out["stages_ns"]["scheduled"] > tl["speech_end"]


def test_unarmed_ptt_sends_nothing(rig):
    r = rig().at(14)
    called = []
    agent = LiveAgent("gemini-4-live", DirectBackend(r.service), r.service, connect=lambda: called.append(1))
    out = agent.run_utterance("s1", speech(), armed=False)
    assert out["provider_request"] is False and called == [] and r.session.arr_version == 0


def test_usage_semantics_rule():
    cum = [{"total": 100, "in_text": 90, "out_audio": 10}, {"total": 250, "in_text": 220, "out_audio": 30}]
    usd, rule = settle_usd("gemini-4-live", cum)
    assert rule == "cumulative_last"
    deltas = [{"total": 100, "in_text": 90, "out_audio": 10}, {"total": 60, "in_text": 50, "out_audio": 10}]
    assert settle_usd("gemini-4-live", deltas)[1] == "sum_of_deltas"
    assert settle_usd("gemini-4-live", [])[0] is None
    assert pessimistic_usd("gemini-4-live", 3.0) > 0.05
