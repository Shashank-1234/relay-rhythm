"""Arm A: deterministic keyword planner over the same tools as the agents.

It knows only what is coded here: volume words, drum intensity words, bass
style names, "loop the last N bars", "stop the loop", "cancel", "stop" and
"back to the previous groove". Anything else gets a clarification. It never
sees evaluation labels.
"""

from __future__ import annotations

import math
import re

from .service import CommandService

NUMBERS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
           "a": 1, "single": 1, "couple": 2, "nine": 9, "ten": 10, "twelve": 12, "sixteen": 16,
           "twenty": 20}
STEM_WORDS = {"drums": ["drum", "drums", "beat", "percussion", "kit"],
              "bass": ["bass", "bassline", "bass line", "low end"],
              "guitar": ["guitar", "my playing", "me"]}
QUIETER = ["quieter", "softer", "lower", "turn down", "down", "less loud", "back off", "volume down", "reduce"]
LOUDER = ["louder", "turn up", "up", "boost", "raise", "more volume", "volume up", "pump"]
CALMER = ["calmer", "calm down", "chill", "simpler", "sparser", "sparse", "thinner", "thin", "lighter", "less busy",
          "relax", "mellow"]
BUSIER = ["busier", "more energy", "harder", "more intense", "wilder", "intense", "more drive", "kick it up",
          "energetic", "fuller", "build"]
LEVEL_WORDS = {"calm": "calm", "steady": "steady", "driving": "driving", "crazy": "crazy", "auto": "auto",
               "normal": "auto", "default": "auto"}
BASS_STYLES = {"eighths": "eighths", "eighth notes": "eighths", "eighth": "eighths", "pedal": "pedal",
               "drive": "drive", "driving": "drive", "kick": "kick", "follow the kick": "kick"}


def _has(text: str, words) -> bool:
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)


def _stem(text: str) -> str | None:
    found = [s for s, ws in STEM_WORDS.items() if _has(text, ws)]
    return found[0] if len(found) == 1 else ("drums" if "drums" in found else (found[0] if found else None))


RECALL_ORIGINAL = ["original", "reset", "from the start", "default arrangement", "how it started"]
RECALL_PREVIOUS = ["go back", "like before", "previous groove", "back to before", "as it was", "undo", "revert",
                   "back to the previous", "had before", "previous drums", "previous arrangement"]


def parse(text: str) -> dict:
    """Text -> {"kind": ..., ...}. Pure; no engine access. Compound commands
    are split into clauses ("and", "but", commas) and merged; a clause that
    yields nothing (e.g. "keep the bass") is ignored if another clause acts."""
    t = text.lower().strip().rstrip(".!?")
    clauses = [c for c in re.split(r",|;|\band\b|\bbut\b|\bthen\b", t) if c.strip()]
    if len(clauses) <= 1:
        return _parse_clause(t)
    parts = [_parse_clause(c) for c in clauses]
    for kind in ("local_stop", "cancel"):
        if any(p["kind"] == kind for p in parts):
            return next(p for p in parts if p["kind"] == kind)
    acting = [p for p in parts if p["kind"] != "clarify"]
    if not acting:
        return parts[0]
    ops, seen = [], set()
    for p in acting:
        for op in p.get("ops", []):
            key = (op["op"], op.get("stem"))
            if key not in seen:
                seen.add(key)
                ops.append(op)
    recall = next((p for p in acting if p["kind"] == "recall_previous"), None)
    if recall is not None:
        return {**recall, "ops": ops}
    target = next((p["target"] for p in acting if p.get("target", {}).get("when") == "bar"), {"when": "next_bar"})
    return {"kind": "plan", "ops": ops, "target": target}


def _parse_clause(text: str) -> dict:
    t = " " + text.lower().strip().rstrip(".!?") + " "
    t = re.sub(r"[,;]", " ", t)
    if re.fullmatch(r"\s*(stop|stop everything|stop the band|stop it|halt|kill it)\s*", t):
        return {"kind": "local_stop"}
    if _has(t, ["cancel", "never mind", "nevermind", "scratch that", "forget it", "don't do that"]):
        return {"kind": "cancel"}
    ops = []
    if _has(t, ["stop the loop", "stop looping", "end the loop", "unloop", "exit the loop", "loop off",
                "drop the loop", "kill the loop"]):
        ops.append({"op": "stop_loop"})
    elif _has(t, ["loop", "repeat"]):
        m = re.search(r"\b(?:last|previous|past)\s+(\d+|\w+)\s+(?:of\s+)?bars?\b", t) or re.search(r"\b(\d+|\w+)\s+bars?\b", t)
        n = None
        if m:
            tok = m.group(1)
            n = int(tok) if tok.isdigit() else NUMBERS.get(tok)
        elif re.search(r"\b(last|previous)\s+bar\b", t):
            n = 1
        if n is None:
            return {"kind": "clarify", "message": "How many bars should I loop?"}
        ops.append({"op": "start_loop", "bars": n})
    if _has(t, RECALL_ORIGINAL):
        return {"kind": "recall_previous", "ops": ops, "which": "original"}
    if _has(t, RECALL_PREVIOUS):
        return {"kind": "recall_previous", "ops": ops, "which": "previous"}
    stem = _stem(t)
    pct = re.search(r"(\d+(?:\.\d+)?)\s*(?:%|percent)", t)
    db = re.search(r"(-?\d+(?:\.\d+)?)\s*(?:db|decibels?)", t)
    gain_target = stem or ("drums" if pct or db else None)
    if _has(t, ["mute", "silence"]) and stem:
        ops.append({"op": "set_gain", "stem": stem, "gain_db": -36.0})
    elif pct and gain_target:
        p = float(pct.group(1))
        if p <= 0:
            ops.append({"op": "set_gain", "stem": gain_target, "gain_db": -36.0})
        else:
            ops.append({"op": "set_gain", "stem": gain_target, "delta_db": round(20 * math.log10(p / 100), 2)})
    elif db and gain_target:
        v = float(db.group(1))
        sign = -1 if _has(t, QUIETER) and v > 0 else 1
        ops.append({"op": "set_gain", "stem": gain_target, "delta_db": sign * v})
    elif stem and _has(t, QUIETER):
        ops.append({"op": "set_gain", "stem": stem, "delta_db": -6.0 if _has(t, ["much", "lot", "way"]) else -3.0})
    elif stem and _has(t, LOUDER):
        ops.append({"op": "set_gain", "stem": stem, "delta_db": 6.0 if _has(t, ["much", "lot", "way"]) else 3.0})
    if stem in (None, "drums") or _has(t, ["drum", "drums", "beat"]):
        level = next((v for k, v in LEVEL_WORDS.items() if _has(t, [k]) and _has(t, ["drum", "drums", "beat"])), None)
        if level and not _has(t, ["bass"]):
            ops.append({"op": "set_drum_intensity", "level": level})
        elif _has(t, CALMER) and not any(o["op"] == "set_gain" and o["stem"] == "drums" for o in ops):
            ops.append({"op": "set_drum_intensity", "step": -1})
        elif _has(t, BUSIER):
            ops.append({"op": "set_drum_intensity", "step": 1})
    if _has(t, ["bass"]):
        style = next((v for k, v in BASS_STYLES.items() if _has(t, [k])), None)
        if style and not any(o["op"] == "set_gain" and o["stem"] == "bass" for o in ops):
            ops.append({"op": "set_bass_style", "style": style})
    if not ops:
        return {"kind": "clarify", "message": "Sorry, I didn't understand that. Try 'drums quieter' or "
                                              "'loop the last four bars'."}
    target = {"when": "next_bar"}
    m = re.search(r"\bbar\s+(\d+)\b", t)
    if m:
        target = {"when": "bar", "bar": int(m.group(1))}
    return {"kind": "plan", "ops": ops, "target": target}


def run_keyword(service: CommandService, session_id: str, text: str, command_id: str | None = None,
                reference_sample: int | None = None, received_ns: int | None = None) -> dict:
    """One command through the keyword planner. Returns the final record."""
    rec = service.begin_command(session_id, text, "keyword", command_id, reference_sample, received_ns)
    if not rec.get("ok"):
        return rec
    cid = rec["command_id"]
    p = parse(text)
    trace = [{"parse": p}]
    if p["kind"] == "local_stop":
        trace.append(service.stop(session_id, "accompaniment"))
        service.finish_command(cid, "applied", "stopped the band")
    elif p["kind"] == "cancel":
        pid = service.latest_pending_plan(session_id)
        if pid is None:
            service.respond(session_id, cid, "refuse", "Nothing is pending to cancel.")
        else:
            r = service.cancel_plan(session_id, pid, cid)
            trace.append(r)
            if r.get("ok"):
                service.finish_command(cid, "cancelled", f"cancelled {pid}")
            else:
                service.respond(session_id, cid, "refuse", f"Too late to cancel: {r.get('reason')}")
    elif p["kind"] == "clarify":
        service.respond(session_id, cid, "clarify", p["message"])
    else:
        ops = p.get("ops", [])
        target = p.get("target")
        if p["kind"] == "recall_previous":
            hist = service.list_arrangements(session_id, cid)
            trace.append(hist)
            arrs = hist.get("arrangements", [])
            if len(arrs) < 2:
                service.respond(session_id, cid, "refuse", "There is no earlier arrangement to go back to.")
                return {**service.command_status(cid), "trace": trace}
            pick = arrs[0] if p.get("which") == "original" else arrs[-2]
            ops = ops + [{"op": "recall_arrangement", "arrangement_id": pick["arrangement_id"]}]
        pv = service.preview_plan(session_id, cid, ops, target)
        trace.append(pv)
        if not pv.get("ok"):
            kind = "clarify" if pv["error"] in ("insufficient_history", "too_late") else "refuse"
            service.respond(session_id, cid, kind, pv["message"])
        else:
            sc = service.schedule_plan(pv["preview_id"], cid)
            trace.append(sc)
            if sc.get("ok"):
                trace.append(service.get_plan_status(sc["plan_id"], cid))
            else:
                service.respond(session_id, cid, "refuse", f"Could not schedule: {sc.get('reason') or sc.get('error')}")
    return {**service.command_status(cid), "trace": trace}
