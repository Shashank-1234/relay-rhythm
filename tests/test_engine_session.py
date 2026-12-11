import sys

import numpy as np
import pytest

from relay_rhythm.control.keyword import run_keyword

RATE = 44100


def first_change(a, b, tol=1e-7):
    d = np.flatnonzero(np.abs(a - b) > tol)
    return int(d[0]) if len(d) else None


def test_offline_render_needs_no_devices(rig):
    r = rig("demo", note_model=True)
    r.runner.run_to_end()
    for mod in ("cv2", "mediapipe", "serial", "mido", "rtmidi", "sounddevice"):
        assert mod not in sys.modules, mod
    st = r.session.stem_arrays()
    n = len(r.audio)
    assert all(abs(len(v) - n) < 512 for v in st.values())
    assert np.abs(st["drums"]).max() > 0.05 and np.abs(st["bass"]).max() > 0.02
    mix = r.session.mix()
    assert np.abs(mix).max() < 0.99                  # headroom, no clipping
    assert np.abs(st["guitar"][:n] - r.audio[:len(st['guitar'][:n])]).max() < 1e-6   # dry passes through


def test_drums_quieter_applies_exactly_at_next_bar(rig):
    ref = rig()
    ref.runner.run_to_end()
    r = rig().at(12)
    out = run_keyword(r.service, "s1", "make the drums quieter")
    assert out["status"] == "scheduled", out
    plan = r.service.get_plan_status(out["plan_id"])
    r.runner.run_to_end()
    plan = r.service.get_plan_status(out["plan_id"])
    assert plan["status"] == "applied"
    intended = ref.bar_starts()[plan["target_bar"]]           # from the control run's grid, independently
    edge = first_change(ref.session.stem_arrays()["drums"], r.session.stem_arrays()["drums"])
    assert intended == plan["actual_sample"]
    # The kick starting on the downbeat has a zero first sample (attack ramp),
    # so the audible drum change can only show from the next sample.
    assert 0 <= edge - intended <= 1
    assert r.session.arrangement.drum_gain_db == -9.0
    assert first_change(ref.session.stem_arrays()["bass"], r.session.stem_arrays()["bass"]) is None


def test_guitar_gain_probe_edge_is_sample_exact(rig):
    ref = rig()
    ref.runner.run_to_end()
    r = rig().at(12)
    rec = r.service.begin_command("s1", "guitar down", "test")
    pv = r.service.preview_plan("s1", rec["command_id"], [{"op": "set_gain", "stem": "guitar", "delta_db": -6}])
    sc = r.service.schedule_plan(pv["preview_id"], rec["command_id"])
    r.runner.run_to_end()
    intended = ref.bar_starts()[sc["target_bar"]]
    edge = first_change(ref.session.stem_arrays()["guitar"], r.session.stem_arrays()["guitar"])
    assert edge == intended


def test_explicit_bar_too_soon_is_refused(rig):
    r = rig().at(12)
    nb = r.session.snapshot()["next_bar"]
    out = run_keyword(r.service, "s1", f"drums quieter at bar {nb - 1}")
    assert out["status"] == "clarified" and "too soon" in out["message"]
    assert r.session.arr_version == 0


def test_late_plan_never_executes_immediately(rig):
    r = rig().at(12)
    rec = r.service.begin_command("s1", "x", "test")
    pv = r.service.preview_plan("s1", rec["command_id"], [{"op": "set_gain", "stem": "bass", "delta_db": -3}])
    target = pv["predicted_target_sample"]
    r.runner.advance_to(target - 1000)                     # inside the 100 ms lookahead
    sc = r.service.schedule_plan(pv["preview_id"], rec["command_id"])
    assert not sc["ok"] and sc["status"] in ("late", "expired")
    r.runner.run_to_end()
    assert r.session.arr_version == 0


def test_duplicate_schedule_is_idempotent(rig):
    r = rig().at(12)
    rec = r.service.begin_command("s1", "x", "test")
    pv = r.service.preview_plan("s1", rec["command_id"], [{"op": "set_gain", "stem": "drums", "delta_db": -3}])
    a = r.service.schedule_plan(pv["preview_id"], rec["command_id"])
    b = r.service.schedule_plan(pv["preview_id"], rec["command_id"])
    assert a["plan_id"] == b["plan_id"] and b["duplicate"]
    pv2 = r.service.preview_plan("s1", rec["command_id"], [{"op": "set_gain", "stem": "drums", "delta_db": -6}])
    c = r.service.schedule_plan(pv2["preview_id"], rec["command_id"])
    assert c["error"] == "duplicate_command_conflict"
    r.runner.run_to_end()
    assert r.session.arrangement.drum_gain_db == -9.0 and len(r.session.applied_log) == 1


def test_cancel_before_cutoff_and_after_apply(rig):
    r = rig().at(12)
    out = run_keyword(r.service, "s1", "bass louder")
    c = run_keyword(r.service, "s1", "actually cancel that")
    assert c["status"] == "cancelled"
    r.at(20)
    assert r.session.arr_version == 0
    out = run_keyword(r.service, "s1", "bass louder")
    r.at(26)
    late = r.service.cancel_plan("s1", out["plan_id"])
    assert not late["ok"] and late["status"] == "applied"


def test_conflicting_pending_plan_rejected(rig):
    r = rig().at(12)
    rec = r.service.begin_command("s1", "a", "test")
    pv = r.service.preview_plan("s1", rec["command_id"], [{"op": "set_gain", "stem": "drums", "delta_db": -3}])
    assert r.service.schedule_plan(pv["preview_id"], rec["command_id"])["ok"]
    # A direct API call (not a new voice turn) cannot silently replace it
    pv2 = r.service.preview_plan("s1", "other", [{"op": "set_gain", "stem": "bass", "delta_db": -3}])
    out = r.service.schedule_plan(pv2["preview_id"], "other")
    assert not out["ok"] and out["reason"].startswith("conflict_pending")


def test_impossible_gain_rejected_without_clamping(rig):
    r = rig().at(12)
    out = run_keyword(r.service, "s1", "set the drums to 500 percent")
    assert out["status"] == "refused" and "allowed" in out["message"]
    assert r.session.arr_version == 0


def test_loop_needs_history(rig):
    r = rig().at(8)
    out = run_keyword(r.service, "s1", "loop the last eight bars")
    assert out["status"] == "clarified" and "complete bars" in out["message"]


def test_loop_replays_exact_source_and_backing_once_per_wrap(rig):
    r = rig(tail_s=30).at(20)
    out = run_keyword(r.service, "s1", "loop the last four bars")
    assert out["status"] == "scheduled", out
    r.runner.run_to_end()
    plan = r.session.plans[out["plan_id"]]
    src = plan.loop_source
    T, L = plan.actual_sample, src.end_sample - src.start_sample
    g = r.session.stem_arrays()["guitar"]
    end = len(g)
    wraps = (end - T) // L
    assert wraps >= 2
    for w in range(wraps):
        seg = g[T + w * L:T + (w + 1) * L]
        assert np.array_equal(seg, r.audio[src.start_sample:src.end_sample]), w   # no drift, sample exact
    d = r.session.stem_arrays()["drums"]
    b = r.session.stem_arrays()["bass"]
    tail = 30000      # decays from the previous wrap overlap the start of the next
    assert np.allclose(d[T + L + tail:T + 2 * L], d[T + 2 * L + tail:T + 3 * L], atol=1e-6) if wraps >= 3 else True
    # Backing is replayed once: same energy per wrap, not doubled
    e1 = np.sum(b[T + L:T + 2 * L] ** 2)
    e0 = np.sum(b[T - L:T] ** 2)
    assert 0.5 < e1 / e0 < 1.5


def test_stop_loop_returns_to_live(rig):
    r = rig("steady_120").at(18)
    assert run_keyword(r.service, "s1", "loop the last two bars")["status"] == "scheduled"
    r.at(26)
    assert r.session.snapshot()["loop"]["status"] == "looping"
    out = run_keyword(r.service, "s1", "stop the loop")
    assert out["status"] == "scheduled", out
    r.at(32)
    assert r.session.snapshot()["loop"]["status"] == "idle"
    assert r.session.plans[out["plan_id"]].status.value == "applied"


def test_wrong_session_and_superseded_commands(rig):
    r = rig().at(12)
    assert r.service.get_state("nope")["error"] == "unknown_session"
    old = r.service.begin_command("s1", "first", "voice")
    pv = r.service.preview_plan("s1", old["command_id"], [{"op": "set_gain", "stem": "drums", "delta_db": -3}])
    r.service.begin_command("s1", "second", "voice")          # newer turn supersedes
    out = r.service.schedule_plan(pv["preview_id"], old["command_id"])
    assert out["error"] == "command_inactive"


def test_local_stop_cancels_pending_and_mutes_backing(rig):
    r = rig().at(12)
    out = run_keyword(r.service, "s1", "drums louder")
    s = run_keyword(r.service, "s1", "stop")
    assert s["status"] == "applied"
    assert r.session.plans[out["plan_id"]].status.value == "cancelled"
    r.at(14)
    d = r.session.stem_arrays()["drums"]
    assert np.abs(d[int(12.1 * RATE):]).max() == 0


def test_seek_starts_new_epoch_and_invalidates_plans(rig):
    r = rig().at(12)
    out = run_keyword(r.service, "s1", "drums quieter")
    r.session.post("seek", 0).result(timeout=2)
    assert r.session.epoch == 2
    assert r.session.plans[out["plan_id"]].status.value == "expired"
    r.at(20)
    assert r.session.arr_version == 0


def test_recall_previous_arrangement(rig):
    r = rig().at(12)
    run_keyword(r.service, "s1", "drums much quieter")
    r.at(17)
    out = run_keyword(r.service, "s1", "go back to the groove we had before")
    assert out["status"] == "scheduled", out
    r.at(23)
    assert r.session.arrangement.drum_gain_db == -6.0
