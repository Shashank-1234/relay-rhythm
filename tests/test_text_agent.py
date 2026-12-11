from relay_rhythm.agents.backends import DirectBackend, model_declarations
from relay_rhythm.agents.text_adapter import ScriptedModel, TextAgent


def test_declarations_hide_ids_and_require_op():
    for d in model_declarations():
        props = d["parameters_json_schema"]["properties"]
        assert "session_id" not in props and "command_id" not in props
        assert "$ref" not in str(d) and "$defs" not in str(d)
    pv = next(d for d in model_declarations() if d["name"] == "preview_plan")
    for branch in pv["parameters_json_schema"]["properties"]["operations"]["items"]["anyOf"]:
        assert "op" in branch["required"]


def test_scripted_agent_loops_and_tracks_tools(rig):
    r = rig().at(20)
    script = [
        {"calls": [{"name": "get_state", "args": {}}, {"name": "list_recent_bars", "args": {"max_bars": 4}}]},
        {"calls": [{"name": "preview_plan", "args": {"operations": [{"op": "start_loop", "bars": 4},
                                                                    {"op": "set_gain", "stem": "drums",
                                                                     "delta_db": -3}]}}]},
    ]
    agent = TextAgent(ScriptedModel(script), DirectBackend(r.service), r.service)
    out = agent.run_command("s1", "loop the last four bars and make the drums quieter")
    # The scripted model stopped after preview: no schedule -> failed, nothing applied
    assert out["status"] == "failed" and out["tool_call_count"] == 3
    assert r.session.arr_version == 0


def test_scripted_agent_full_success(rig):
    r = rig().at(20)
    pv_args = {"operations": [{"op": "set_gain", "stem": "bass", "delta_db": 3}]}
    script = [{"calls": [{"name": "get_state", "args": {}}]},
              {"calls": [{"name": "preview_plan", "args": pv_args}]},
              {"calls": [{"name": "schedule_plan", "args": {"preview_id": "PV"}}]}]

    class Fill(ScriptedModel):
        def extend(self, contents, reply, results):
            for _, res in results:
                if "preview_id" in res and self.replies:
                    self.replies[0]["calls"][0]["args"]["preview_id"] = res["preview_id"]
            return super().extend(contents, reply, results)
    agent = TextAgent(Fill(script), DirectBackend(r.service), r.service)
    out = agent.run_command("s1", "bass up a bit")
    assert out["status"] == "scheduled"
    r.at(26)
    assert r.service.command_status(out["command_id"])["status"] == "applied"


def test_unknown_function_rejected_and_tool_budget(rig):
    r = rig().at(14)
    script = [{"calls": [{"name": "rm_rf", "args": {}}]}] + [{"calls": [{"name": "get_state", "args": {}}]}] * 9
    agent = TextAgent(ScriptedModel(script), DirectBackend(r.service), r.service)
    out = agent.run_command("s1", "do something weird")
    assert out["trace"][0]["results"][0]["error"] == "unknown_tool"
    assert out["tool_call_count"] <= 9 and out["status"] == "failed"
