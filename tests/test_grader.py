"""Grader sanity: correct offline outcomes pass, tampered ones fail."""

import copy

from relay_rhythm.control.keyword import run_keyword
from relay_rhythm.control.service import CommandService
from relay_rhythm.engine.runner import EngineRunner
from relay_rhythm.engine.session import EngineConfig, EngineSession
from relay_rhythm.engine.source import ArraySource
from relay_rhythm.eval.cases import QUIETER, case, nomut, plan
from relay_rhythm.eval.grader import grade
from relay_rhythm.eval.metrics import pct, wilson
from relay_rhythm.fixtures.synth import LIBRARY, render_performance


def offline(fixture, at, text):
    audio, _ = render_performance(LIBRARY[fixture])
    events = []
    seq = iter(range(1, 10**6))
    sink = lambda k, p, s: events.append({"type": k, "payload": p, "sample_index": s, "seq": next(seq)})
    eng = EngineSession("t", ArraySource(audio, 44100), EngineConfig(use_note_model=False, tail_s=4), sink=sink)
    svc = CommandService(sink=lambda sid, k, p: events.append({"type": k, "payload": p, "sample_index": eng.now,
                                                               "seq": next(seq)}))
    svc.register(eng)
    r = EngineRunner(eng, "offline").start()
    r.advance_to(int(at * 44100))
    run_keyword(svc, "t", text, "cmd")
    r.run_to_end()
    r.stop()
    return events


def test_loop_case_passes_and_wrong_rubric_fails():
    ev = offline("demo", 20, "loop the last four bars")
    good = case("t1", "loop", "demo", 20, "x", [plan(loop=["start", 4])])
    assert grade(good, ev, "cmd", [])["success"]
    wrong = case("t2", "loop", "demo", 20, "x", [plan(loop=["start", 2])])
    assert not grade(wrong, ev, "cmd", [])["success"]


def test_gain_case_and_forbidden_change_detection():
    ev = offline("steady_120", 12, "drums quieter")
    assert grade(case("t3", "s", "steady_120", 12, "x", [plan({"drum_gain_db": QUIETER})]), ev, "cmd", [])["success"]
    assert not grade(case("t4", "s", "steady_120", 12, "x", [nomut()]), ev, "cmd", [])["success"]
    tampered = copy.deepcopy(ev)
    for e in tampered:
        if e["type"] == "plan.scheduled":
            e["payload"]["resolved"]["bass"] = "pedal"          # side effect the rubric forbids
    g = grade(case("t5", "s", "steady_120", 12, "x", [plan({"drum_gain_db": QUIETER})]), tampered, "cmd", [])
    assert not g["success"] and "forbidden change" in str(g["reasons"])


def test_late_target_is_caught():
    ev = offline("steady_120", 12, "drums quieter")
    for e in ev:
        if e["type"] == "plan.applied":
            e["payload"]["committed_target_sample"] += 44100      # a bar later than next feasible
    g = grade(case("t6", "s", "steady_120", 12, "x", [plan({"drum_gain_db": QUIETER})]), ev, "cmd", [])
    assert not g["success"] and "next feasible" in str(g["reasons"])


def test_stats():
    assert pct([5, 1, 3, 2, 4], 0.95) == 5 and pct(list(range(1, 101)), 0.95) == 95
    lo, hi = wilson(45, 50)
    assert 0.78 < lo < 0.79 and 0.95 < hi < 0.96
