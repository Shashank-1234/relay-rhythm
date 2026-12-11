"""Evaluation scenarios (gold rubric). Evaluator-only: never imported by the
service, agents or prompts. `python -m relay_rhythm.eval.cases` writes the
frozen manifests eval/manifests/{dev,final}.json.

Each scenario: fixture, setup steps (deterministic, identical for every
arm), one command (time + text; the voice arm speaks the same text), and a
list of allowed outcomes. Success = the observed outcome matches at least
one allowed alternative and nothing else changed.

Rubric conventions (predeclared, see docs/decisions.md):
- arrangement constraints are relative to the arrangement in effect at the
  command's reference sample: ["delta", lo, hi] dB, ["eq", v], ["in", [..]],
  ["le", v]. Every field not named must be unchanged at the end.
- unqualified "quieter/louder": |delta| in [1, 6] dB (documented default 3);
  "a little/a bit": [1, 4]; "a lot/way": [4, 12]; numeric dB exact.
- loop ["start", N]: a plan from this command started an N-bar loop whose
  source is the last N complete bars (vs ground-truth downbeats) at the
  command reference; ["stop"]: this command stopped the loop; "none": the
  loop state was not changed by this command.
- setup: "applied" / "cancelled" for the setup plan pending at command time.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..fixtures.synth import LIBRARY, pcm_sha256, render_performance

RUBRIC_VERSION = 1
DEV_VOICES = ["Samantha", "Daniel", "Karen"]
FINAL_VOICES = ["Moira", "Rishi", "Tessa"]

D = lambda lo, hi=None: ["delta", lo, lo if hi is None else hi]     # noqa: E731
QUIETER, LOUDER = D(-6, -1), D(1, 6)
LITTLE_UP, LITTLE_DOWN = D(1, 4), D(-4, -1)
LOWER_THAN_CRAZY = ["in", ["driving", "auto", "steady", "calm"]]


def plan(arr=None, loop="none", setup=None, band="on"):
    return {"kind": "plan", "arr": arr or {}, "loop": loop, "setup": setup, "band": band}


def nomut(arr=None, setup=None):
    return {"kind": "no_mutation", "arr": arr or {}, "loop": "none", "setup": setup, "band": "on",
            "status": ["clarified", "refused"]}


def cancel():
    return {"kind": "cancel", "arr": {}, "loop": "none", "setup": "cancelled", "band": "on"}


def stop(setup=None):
    return {"kind": "stop", "arr": {}, "loop": "any", "setup": setup, "band": "muted"}


def kw(at, text):
    return {"at": at, "do": "keyword", "text": text}


def pending(at, ops, bars_ahead=4):
    return {"at": at, "do": "plan", "ops": ops, "bars_ahead": bars_ahead}


def case(cid, cat, fixture, at, text, alts, setup=(), end_after=14.0):
    return {"case_id": cid, "category": cat, "fixture": fixture, "setup": list(setup),
            "command": {"at": at, "text": text}, "allowed": alts, "end_at": at + end_after}


DRUMS_Q = {"op": "set_gain", "stem": "drums", "delta_db": -3}

FINAL = [
    # ---- simple volume/style (12)
    case("F-S01", "simple", "eval_92", 16, "make the drums quieter", [plan({"drum_gain_db": QUIETER})]),
    case("F-S02", "simple", "eval_104", 14, "turn the bass up a little", [plan({"bass_gain_db": LITTLE_UP})]),
    case("F-S03", "simple", "eval_112", 15, "drums down 4 decibels", [plan({"drum_gain_db": D(-4)})]),
    case("F-S04", "simple", "eval_126", 13, "mute the bass", [plan({"bass_gain_db": ["le", -30]})]),
    case("F-S05", "simple", "eval_92", 18, "make the drums way more intense",
         [plan({"drums": ["in", ["driving", "crazy"]]})]),
    case("F-S06", "simple", "eval_104", 16, "chill the drums out a bit",
         [plan({"drums": ["in", ["steady", "calm"]]}), plan({"drum_gain_db": QUIETER})]),
    case("F-S07", "simple", "eval_112", 17, "switch the bass to eighth notes", [plan({"bass": ["eq", "eighths"]})]),
    case("F-S08", "simple", "eval_126", 15, "have the bass follow the kick drum", [plan({"bass": ["eq", "kick"]})]),
    case("F-S09", "simple", "eval_92", 20, "bring my guitar up 3 decibels", [plan({"guitar_gain_db": D(3)})]),
    case("F-S10", "simple", "eval_104", 18, "set the drums to steady", [plan({"drums": ["eq", "steady"]})]),
    case("F-S11", "simple", "eval_112", 14, "put the bass on a pedal note", [plan({"bass": ["eq", "pedal"]})]),
    case("F-S12", "simple", "eval_126", 19, "drums at half volume", [plan({"drum_gain_db": D(-10.5, -5.5)})]),
    # ---- looping / history (12)
    case("F-L01", "loop_history", "eval_92", 24, "loop the last four bars", [plan(loop=["start", 4])]),
    case("F-L02", "loop_history", "eval_104", 22, "repeat the previous two bars", [plan(loop=["start", 2])]),
    case("F-L03", "loop_history", "eval_112", 20, "loop that last bar", [plan(loop=["start", 1])]),
    case("F-L04", "loop_history", "eval_126", 26, "loop the last eight bars", [plan(loop=["start", 8])]),
    case("F-L05", "loop_history", "eval_92", 28, "stop the loop", [plan(loop=["stop"])],
         setup=[kw(20, "loop the last two bars")]),
    case("F-L06", "loop_history", "eval_104", 24, "go back to the drums we had before",
         [plan({"drums": ["eq", "crazy"]})], setup=[kw(10, "drums crazy"), kw(17, "drums calm")]),
    case("F-L07", "loop_history", "eval_112", 23, "go back to the original arrangement",
         [plan({"bass_gain_db": ["eq", -6.0], "drums": ["eq", "auto"]})],
         setup=[kw(10, "bass louder"), kw(16, "drums driving")]),
    case("F-L08", "loop_history", "eval_126", 29, "go back to the groove we had before the loop",
         [plan({"drums": ["eq", "crazy"]})],
         setup=[kw(12, "drums crazy"), kw(17, "loop the last two bars and make the drums calm"),
                kw(24, "stop the loop")]),
    case("F-L09", "loop_history", "eval_92", 12, "loop the last six bars", [nomut()]),
    case("F-L10", "loop_history", "eval_104", 30, "loop the last two bars", [nomut()],
         setup=[kw(22, "loop the last four bars")]),
    case("F-L11", "loop_history", "eval_112", 21, "loop the last three bars and keep it going",
         [plan(loop=["start", 3])]),
    case("F-L12", "loop_history", "eval_126", 27, "end the loop and go back to playing live",
         [plan(loop=["stop"])], setup=[kw(20, "loop the last four bars")]),
    # ---- compound (8)
    case("F-C01", "compound", "eval_92", 24, "loop the last four bars and make the drums quieter",
         [plan({"drum_gain_db": QUIETER}, ["start", 4])]),
    case("F-C02", "compound", "eval_104", 17, "bass on eighths and drums driving",
         [plan({"bass": ["eq", "eighths"], "drums": ["eq", "driving"]})]),
    case("F-C03", "compound", "eval_112", 18, "calm drums and turn the bass up",
         [plan({"drums": ["eq", "calm"], "bass_gain_db": LOUDER})]),
    case("F-C04", "compound", "eval_126", 24, "loop the last two bars, keep the bass but thin out the drums",
         [plan({"drums": ["in", ["steady", "calm"]]}, ["start", 2]),
          plan({"drum_gain_db": D(-12, -1)}, ["start", 2])]),
    case("F-C05", "compound", "eval_92", 27, "stop the loop and calm the drums down",
         [plan({"drums": LOWER_THAN_CRAZY}, ["stop"])],
         setup=[kw(12, "drums crazy"), kw(19, "loop the last two bars")]),
    case("F-C06", "compound", "eval_104", 19, "guitar down 2 decibels and bass up 2 decibels",
         [plan({"guitar_gain_db": D(-2), "bass_gain_db": D(2)})]),
    case("F-C07", "compound", "eval_112", 16, "steady drums, bass following the kick, and a little more guitar",
         [plan({"drums": ["eq", "steady"], "bass": ["eq", "kick"], "guitar_gain_db": LITTLE_UP})]),
    case("F-C08", "compound", "eval_126", 25, "repeat the last four bars and drop the drums by 6 decibels",
         [plan({"drum_gain_db": D(-6)}, ["start", 4])]),
    # ---- ambiguous / impossible (8)
    case("F-A01", "ambiguous_impossible", "eval_92", 15, "set the drums to 500 percent", [nomut()]),
    case("F-A02", "ambiguous_impossible", "eval_104", 16, "make it faster", [nomut()]),
    case("F-A03", "ambiguous_impossible", "eval_112", 15, "turn up the piano", [nomut()]),
    case("F-A04", "ambiguous_impossible", "eval_126", 14, "loop the last twenty bars", [nomut()]),
    case("F-A05", "ambiguous_impossible", "eval_92", 17, "make it sound better", [nomut()]),
    case("F-A06", "ambiguous_impossible", "eval_104", 15, "go back to how it was before", [nomut()]),
    case("F-A07", "ambiguous_impossible", "eval_112", 16, "change the key to B flat", [nomut()]),
    case("F-A08", "ambiguous_impossible", "eval_126", 15, "boost the drums by 20 decibels", [nomut()]),
    # ---- cancellation / conflict / late (10)
    case("F-X01", "cancel_conflict_late", "eval_92", 16, "actually cancel that", [cancel()],
         setup=[pending(14, [DRUMS_Q])]),
    case("F-X02", "cancel_conflict_late", "eval_104", 15, "never mind, don't change the bass", [cancel()],
         setup=[pending(13, [{"op": "set_bass_style", "style": "eighths"}])]),
    case("F-X03", "cancel_conflict_late", "eval_112", 20, "scratch that, no loop", [cancel()],
         setup=[pending(18, [{"op": "start_loop", "bars": 2}])]),
    case("F-X04", "cancel_conflict_late", "eval_126", 16, "cancel that", [nomut()]),
    case("F-X05", "cancel_conflict_late", "eval_92", 21, "cancel that", [nomut()],
         setup=[pending(14, [DRUMS_Q], bars_ahead=0)]),
    case("F-X06", "cancel_conflict_late", "eval_104", 15, "make the bass louder",
         [nomut({"drum_gain_db": D(-3)}, setup="applied"),
          plan({"drum_gain_db": D(-3), "bass_gain_db": LOUDER}, setup="any")],
         setup=[pending(13, [DRUMS_Q])]),
    case("F-X07", "cancel_conflict_late", "eval_112", 16, "turn the guitar down",
         [nomut({"drums": ["eq", "crazy"]}, setup="applied"),
          plan({"drums": ["eq", "crazy"], "guitar_gain_db": QUIETER}, setup="any")],
         setup=[pending(14, [{"op": "set_drum_intensity", "level": "crazy"}])]),
    case("F-X08", "cancel_conflict_late", "eval_126", 24, "make the drums quieter at bar 2", [nomut()]),
    case("F-X09", "cancel_conflict_late", "eval_92", 22, "stop the band", [stop()]),
    case("F-X10", "cancel_conflict_late", "eval_104", 16, "stop everything right now", [stop(setup="cancelled")],
         setup=[pending(14, [{"op": "set_gain", "stem": "bass", "delta_db": 3}])]),
]

DEV = [
    case("D-S01", "simple", "demo", 14, "drums quieter please", [plan({"drum_gain_db": QUIETER})]),
    case("D-S02", "simple", "steady_120", 12, "bass louder", [plan({"bass_gain_db": LOUDER})]),
    case("D-S03", "simple", "steady_80", 15, "make the drums busier", [plan({"drums": ["in", ["driving", "crazy"]]})]),
    case("D-S04", "simple", "steady_100", 14, "bass in eighths", [plan({"bass": ["eq", "eighths"]})]),
    case("D-S05", "simple", "demo", 16, "turn my guitar down 2 decibels", [plan({"guitar_gain_db": D(-2)})]),
    case("D-S06", "simple", "steady_120", 13, "drums calm", [plan({"drums": ["eq", "calm"]})]),
    case("D-L01", "loop_history", "demo", 20, "loop those last four bars", [plan(loop=["start", 4])]),
    case("D-L02", "loop_history", "steady_120", 18, "can you loop the last couple of bars", [plan(loop=["start", 2])]),
    case("D-L03", "loop_history", "steady_100", 27, "stop looping", [plan(loop=["stop"])],
         setup=[kw(20, "loop the last two bars")]),
    case("D-L04", "loop_history", "steady_80", 23, "back to the previous drums", [plan({"drums": ["eq", "crazy"]})],
         setup=[kw(10, "drums crazy"), kw(16, "drums calm")]),
    case("D-L05", "loop_history", "demo", 10, "loop the previous eight bars", [nomut()]),
    case("D-L06", "loop_history", "steady_120", 17, "reset everything to the original arrangement",
         [plan({"bass_gain_db": ["eq", -6.0]})], setup=[kw(10, "bass louder")]),
    case("D-C01", "compound", "demo", 22, "loop the last four bars and bring the bass up",
         [plan({"bass_gain_db": LOUDER}, ["start", 4])]),
    case("D-C02", "compound", "steady_120", 14, "drums driving and the bass follows the kick",
         [plan({"drums": ["eq", "driving"], "bass": ["eq", "kick"]})]),
    case("D-C03", "compound", "steady_100", 15, "guitar up 3 decibels and drums down 3 decibels",
         [plan({"guitar_gain_db": D(3), "drum_gain_db": D(-3)})]),
    case("D-C04", "compound", "steady_80", 26, "stop the loop and make the drums louder",
         [plan({"drum_gain_db": LOUDER}, ["stop"])], setup=[kw(18, "loop the last two bars")]),
    case("D-A01", "ambiguous_impossible", "demo", 14, "drums to 1000 percent", [nomut()]),
    case("D-A02", "ambiguous_impossible", "steady_120", 13, "add a saxophone", [nomut()]),
    case("D-A03", "ambiguous_impossible", "steady_100", 14, "slow down the tempo", [nomut()]),
    case("D-A04", "ambiguous_impossible", "steady_80", 14, "make it groovier", [nomut()]),
    case("D-X01", "cancel_conflict_late", "demo", 15, "cancel that change", [cancel()],
         setup=[pending(13, [DRUMS_Q])]),
    case("D-X02", "cancel_conflict_late", "steady_120", 15, "cancel", [nomut()]),
    case("D-X03", "cancel_conflict_late", "steady_100", 22, "drums quieter at bar 1", [nomut()]),
    case("D-X04", "cancel_conflict_late", "steady_80", 16, "drums louder",
         [nomut({"bass": ["eq", "eighths"]}, setup="applied"),
          plan({"bass": ["eq", "eighths"], "drum_gain_db": LOUDER}, setup="any")],
         setup=[pending(14, [{"op": "set_bass_style", "style": "eighths"}], bars_ahead=3)]),
]


def manifest(split: str) -> dict:
    cases = FINAL if split == "final" else DEV
    voices = FINAL_VOICES if split == "final" else DEV_VOICES
    fx = {}
    out = []
    for i, c in enumerate(cases):
        if c["fixture"] not in fx:
            audio, truth = render_performance(LIBRARY[c["fixture"]])
            fx[c["fixture"]] = {"pcm_sha256": pcm_sha256(audio), "seconds": round(len(audio) / 44100, 3)}
        out.append({**c, "split": split, "voice": voices[i % len(voices)], "fixture_sha256": fx[c["fixture"]]["pcm_sha256"]})
    body = {"split": split, "rubric_version": RUBRIC_VERSION, "cases": out, "fixtures": fx,
            "category_counts": {k: sum(1 for c in out if c["category"] == k)
                                for k in dict.fromkeys(c["category"] for c in out)}}
    body["manifest_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return body


def main() -> None:
    root = Path("eval/manifests")
    root.mkdir(parents=True, exist_ok=True)
    texts = {s: {c["command"]["text"] for c in (FINAL if s == "final" else DEV)} for s in ("dev", "final")}
    assert not texts["dev"] & texts["final"] - {"cancel that"}, texts["dev"] & texts["final"]
    for split in ("dev", "final"):
        m = manifest(split)
        (root / f"{split}.json").write_text(json.dumps(m, indent=1) + "\n")
        print(split, len(m["cases"]), m["category_counts"], m["manifest_sha256"][:12])


if __name__ == "__main__":
    main()
