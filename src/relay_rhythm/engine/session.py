"""The authoritative single-owner engine session.

One thread (the engine thread, or the caller in offline mode) owns all
mutable musical state. The control plane talks to it only through a bounded
mailbox of immutable messages; every reply is a Future the engine resolves
when it drains the mailbox at a block boundary. The engine never waits for
the control plane, a lock held by it, the network or the journal.

Timeline: integer output sample indices at 44.1 kHz. Offline, input and
output are identity-mapped within an epoch; a seek starts a new epoch whose
input restarts at the seek point while the output index keeps increasing.
"""

from __future__ import annotations

import queue
import threading
import time
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field

import numpy as np

from .clock import SAMPLE_RATE, VirtualClock
from .grid import Beat, GridTracker
from .instruments import Band, BarContext, Voice, rearrange_drums
from .perception import Perception, majority
from .plans import (DRUM_LEVELS, TERMINAL, Arrangement, ArrangementPlan, LoopSource, PlanStatus, SetBassStyle,
                    StartLoop)
from .renderer import STEM_NAMES, Mixer, db_to_lin
from .source import ArraySource, PCMBlock

RING_SECONDS = 40.0          # >= 9 bars at 60 BPM: last 8 complete bars + the current one
MAILBOX_SIZE = 256


@dataclass
class EngineConfig:
    rate: int = SAMPLE_RATE
    block: int = 512
    lookahead_ms: float = 100.0
    use_note_model: bool = True
    threaded_perception: bool = False
    monitor_live_during_loop: bool = False
    history_bars: int = 8
    tail_s: float = 0.0
    record_stems: bool = True
    downbeat_mode: str = "first_onset"      # or "v1" (accent-based shift)
    # Beat-phase calibration: the V1 estimator reports beats ~28 ms late on
    # the dev fixtures (steady_65/80/100/120, novel_chords_110, noisy_100;
    # mean signed error +27.6 ms, see docs/decisions.md). Frozen before the
    # held-out eval_* fixtures were scored. Synthetic plucks only: real
    # guitar attacks may need a different value.
    beat_phase_offset_ms: float = -28.0
    initial: Arrangement = field(default_factory=Arrangement)

    @property
    def lookahead(self) -> int:
        return int(round(self.lookahead_ms * self.rate / 1000))


@dataclass
class BarInfo:
    number: int
    start: int
    end: int | None
    grid_version: int
    epoch: int
    beats: int = 1
    loop: bool = False
    chords: list = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return self.end is not None and self.beats == 4

    def summary(self) -> dict:
        chord, agree = majority(self.chords)
        return {"bar": self.number, "start_sample": self.start, "end_sample": self.end,
                "complete": self.complete, "loop": self.loop, "grid_version": self.grid_version,
                "chord": chord, "chord_agreement": round(agree, 2)}


@dataclass
class LoopState:
    loop_id: str
    plan_id: str
    source: LoopSource
    start: int                       # output sample where loop playback began
    audio: np.ndarray
    contexts: list[BarContext]
    stop_at: int | None = None

    @property
    def length(self) -> int:
        return len(self.audio)

    def offsets(self) -> list[int]:
        return [s - self.source.start_sample for s in self.source.bar_starts]


@dataclass
class Message:
    kind: str
    payload: object
    future: Future


class EngineSession:
    def __init__(self, session_id: str, source: ArraySource, config: EngineConfig | None = None, sink=None):
        self.session_id = session_id
        self.config = config or EngineConfig()
        self.rate = self.config.rate
        self.source = source
        self.sink = sink                         # callable(type, payload, sample) -> None, nonblocking
        self.clock = VirtualClock(self.rate)
        self.mailbox: queue.Queue[Message] = queue.Queue(MAILBOX_SIZE)
        self.epoch = 1
        self.epoch_offset = 0                    # output sample where the epoch's input sample 0 plays
        self.arrangement = self.config.initial
        self.arr_version = 0
        self.arr_history: list[dict] = [self._history_entry("arr-0", self.arrangement, None, 0, None)]
        self.mixer = Mixer({s: self.arrangement.gain_db(s) for s in STEM_NAMES})
        self.plans: dict[str, ArrangementPlan] = {}
        self.loop: LoopState | None = None
        self._loop_next = None                   # (sample, wrap, bar index) of the next loop bar boundary
        self._live_resume_after: int | None = None
        self.band_muted = False
        self.transport = "playing"
        self.finished = False
        self.ring = np.zeros(int(RING_SECONDS * self.rate), np.float32)
        self.stems: dict[str, list[np.ndarray]] = {s: [] for s in STEM_NAMES}
        self.applied_log: list[dict] = []
        self.block_cpu_ns: list[int] = []
        self.gaps = 0
        self.state_version = 0
        self._published = None
        self._hold_at: int | None = None
        self._mute_changes: list = []
        self.serving = False               # True while an EngineRunner thread owns the session
        self._stop_loop_plan = None
        self._last_block = None
        self._hold_cv = threading.Condition()
        self._new_epoch_components()
        self._publish(force=True)
        self._emit("session.started", {"rate": self.rate, "block": self.config.block,
                                       "lookahead_ms": self.config.lookahead_ms,
                                       "arrangement": self.arrangement.model_dump()})

    # ------------------------------------------------------------------ setup
    def _new_epoch_components(self) -> None:
        self.perception = Perception(self.rate, self.config.use_note_model, self.config.threaded_perception)
        self.grid = GridTracker(self.rate, self.config.lookahead)
        self.band = Band(self.rate, self.perception)
        self.bars: deque[BarInfo] = deque(maxlen=32)
        self.contexts: deque[BarContext] = deque(maxlen=self.config.history_bars + 4)
        self.current_bar: BarInfo | None = None
        self.next_bar_number = 0 if not hasattr(self, "next_bar_number") else self.next_bar_number
        self.pending_steps: deque = deque()
        self.beats: deque[Beat] = deque(maxlen=64)
        self.input_fed = 0
        self.perception.start()

    def _history_entry(self, arr_id, arr, bar, sample, plan_id):
        return {"arrangement_id": arr_id, "arrangement": arr.model_dump(), "applied_bar": bar,
                "applied_sample": sample, "plan_id": plan_id}

    def _emit(self, kind: str, payload: dict, sample: int | None = None) -> None:
        if self.sink is not None:
            self.sink(kind, {"epoch": self.epoch, **payload}, self.clock.sample_index() if sample is None else sample)

    @property
    def now(self) -> int:
        return self.clock.sample_index()

    # --------------------------------------------------------------- mailbox
    def post(self, kind: str, payload=None) -> Future:
        fut: Future = Future()
        if not self.serving:
            # No engine thread (offline caller, or after the runner stopped):
            # the caller is the only thread, so handle it inline.
            try:
                fut.set_result(self._handle(Message(kind, payload, fut)))
            except Exception as exc:
                fut.set_exception(exc)
            return fut
        try:
            self.mailbox.put_nowait(Message(kind, payload, fut))
        except queue.Full:
            fut.set_exception(RuntimeError("engine mailbox full"))
        with self._hold_cv:
            self._hold_cv.notify_all()
        return fut

    def drain(self) -> int:
        n = 0
        while True:
            try:
                msg = self.mailbox.get_nowait()
            except queue.Empty:
                return n
            n += 1
            try:
                msg.future.set_result(self._handle(msg))
            except Exception as exc:  # reply with the error; never kill the engine
                msg.future.set_exception(exc)

    def _handle(self, msg: Message):
        if msg.kind == "submit":
            return self._accept_plan(msg.payload)
        if msg.kind == "cancel":
            return self._cancel_plan(msg.payload)
        if msg.kind == "stop_accompaniment":
            return self._stop_accompaniment(msg.payload or "local_stop")
        if msg.kind == "resume_accompaniment":
            self.band_muted = False
            self._mute_changes.append((0, 1.0))
            self._emit("local.resume_accompaniment", {})
            return {"ok": True}
        if msg.kind == "stop_playback":
            self._stop_accompaniment("stop_playback")
            self.transport = "stopped"
            self._emit("transport.stopped", {})
            return {"ok": True}
        if msg.kind == "pause":
            self.transport = "paused"
            self._emit("transport.paused", {})
            return {"ok": True}
        if msg.kind == "resume":
            if self.transport == "paused":
                self.transport = "playing"
                self._emit("transport.resumed", {})
            return {"ok": True}
        if msg.kind == "seek":
            return self._seek(int(msg.payload))
        if msg.kind == "state":
            return self.snapshot()
        if msg.kind == "query":
            return msg.payload(self)
        raise ValueError(f"unknown message {msg.kind}")

    # --------------------------------------------------------------- queries
    def complete_bars(self, before_sample: int | None = None) -> list[BarInfo]:
        before = self.now if before_sample is None else before_sample
        return [b for b in self.bars if b.complete and b.end <= before and b.epoch == self.epoch]

    def predict_bar_start(self, bar_number: int) -> int | None:
        """Extrapolated start of a future bar on the audible grid."""
        if self.loop is not None and self.loop.stop_at is None and self._loop_next is not None:
            sample, wrap, idx = self._loop_next
            offs = self.loop.offsets()
            n_bars = len(offs)
            k = bar_number - self.next_bar_number
            if k < 0:
                return None
            total = idx + k
            w, i = divmod(total, n_bars)
            return self.loop.start + (wrap + w) * self.loop.length + offs[i]
        if not self.grid.locked:
            return None     # (after a loop stops, the live grid has kept tracking: use it)
        beats_to_downbeat = (-self.grid.count) % 4
        k = bar_number - self.next_bar_number
        if k < 0:
            return None
        return self.grid.predict_beat(beats_to_downbeat + 4 * k)

    def next_feasible_bar(self, after_sample: int | None = None) -> tuple[int, int] | None:
        """First bar whose start is at least `lookahead` beyond now (and
        after `after_sample`)."""
        floor = max(self.now + self.config.lookahead, after_sample or 0)
        for k in range(0, 64):
            s = self.predict_bar_start(self.next_bar_number + k)
            if s is None:
                return None
            if s >= floor:
                return self.next_bar_number + k, s
        return None

    def snapshot(self) -> dict:
        return self._published

    def _publish(self, force: bool = False) -> None:
        obs = self.perception.latest.estimate
        cur = next((b for b in reversed(self.bars) if b.start <= self.now), None)
        done = self.complete_bars()
        chord = done[-1].summary() if done else {"chord": None, "chord_agreement": 0.0}
        loop = {"status": "idle", "loop_id": None}
        if self.loop is not None:
            loop = {"status": "stopping" if self.loop.stop_at else "looping", "loop_id": self.loop.loop_id,
                    "bars": self.loop.source.bars, "source_first_bar": self.loop.source.first_bar,
                    "start_sample": self.loop.start, "tempo_locked_bpm": round(60 * self.rate * 4 * self.loop.source.bars / self.loop.length, 2)}
        pending = [p.plan_id for p in self.plans.values() if p.status in (PlanStatus.scheduled, PlanStatus.committed)]
        beat_in_bar = next((b.beat_in_bar for b in reversed(self.beats) if b.sample <= self.now), None)
        state = {
            "session_id": self.session_id, "epoch": self.epoch, "sample_index": self.now,
            "sample_rate": self.rate, "bar": None if cur is None else cur.number, "beat": beat_in_bar,
            "bpm": None if self.grid.bpm is None else round(self.grid.bpm, 2),
            "tempo_confidence_heuristic": None if obs is None else round(float(obs[2]), 3),
            "grid_locked": self.grid.locked, "beat_grid_version": self.grid.version,
            "chord": chord.get("chord"), "chord_agreement_heuristic": chord.get("chord_agreement"),
            "arrangement": self.arrangement.model_dump(), "arrangement_version": self.arr_version,
            "arrangement_id": self.arr_history[-1]["arrangement_id"],
            "loop": loop, "pending_plans": pending, "band_muted": self.band_muted,
            "transport": self.transport,
            "history_available_bars": len(self.complete_bars()),
            "next_bar": self.next_bar_number,
            "next_bar_start_sample": self.predict_bar_start(self.next_bar_number),
            "lookahead_samples": self.config.lookahead,
        }
        key = {k: v for k, v in state.items() if k != "sample_index"}
        if force or self._published is None or key != {k: v for k, v in self._published.items() if k != "sample_index"}:
            self.state_version += 1
        state["state_version"] = self.state_version
        self._published = state   # atomic reference swap; readers never see a partial dict

    # ----------------------------------------------------------------- plans
    def _accept_plan(self, plan: ArrangementPlan) -> dict:
        """Recheck everything at the engine (time-of-use), then enqueue."""
        def reject(status, reason):
            plan.status, plan.reason = status, reason
            self.plans[plan.plan_id] = plan
            self._emit(f"plan.{status.value}", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                                "reason": reason})
            return {"plan_id": plan.plan_id, "status": status.value, "reason": reason}

        if plan.session_id != self.session_id:
            return reject(PlanStatus.rejected, "wrong_session")
        if plan.epoch != self.epoch:
            return reject(PlanStatus.rejected, "stale_epoch")
        if self.band_muted and not plan.stop_loop:
            return reject(PlanStatus.rejected, "accompaniment_stopped")
        if plan.expected_arrangement_version != self.arr_version:
            return reject(PlanStatus.rejected, "stale_arrangement")
        if self.loop is None and plan.beat_grid_version != self.grid.version:
            return reject(PlanStatus.rejected, "grid_changed")
        for other in self.plans.values():
            if other.status in (PlanStatus.scheduled, PlanStatus.committed) and other.plan_id != plan.plan_id:
                return reject(PlanStatus.rejected, f"conflict_pending:{other.plan_id}")
        if plan.target_bar < self.next_bar_number:
            return reject(PlanStatus.late, "target_bar_started")
        predicted = self.predict_bar_start(plan.target_bar)
        if predicted is None:
            return reject(PlanStatus.rejected, "grid_unlocked")
        if predicted - self.now < self.config.lookahead:
            return reject(PlanStatus.late, "inside_lookahead")
        if self.now > plan.expires_at_sample:
            return reject(PlanStatus.expired, "preview_expired")
        if plan.loop_source is not None:
            if self.loop is not None:
                return reject(PlanStatus.rejected, "already_looping")
            if plan.loop_source.start_sample < self.input_window_start():
                return reject(PlanStatus.rejected, "history_evicted")
        if plan.stop_loop and self.loop is None:
            return reject(PlanStatus.rejected, "not_looping")
        if self.loop is not None and any(isinstance(op, SetBassStyle) for op in plan.operations):
            return reject(PlanStatus.rejected, "bass_style_locked_while_looping")
        plan.status = PlanStatus.scheduled
        plan.predicted_target_sample = predicted
        self.plans[plan.plan_id] = plan
        self._emit("plan.scheduled", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                      "target_bar": plan.target_bar, "predicted_target_sample": predicted,
                                      "operations": [op.model_dump() for op in plan.operations],
                                      "origin": plan.origin, "resolved": plan.resolved.model_dump(),
                                      "loop_source": None if plan.loop_source is None else plan.loop_source.model_dump(),
                                      "stop_loop": plan.stop_loop, "expires_at_sample": plan.expires_at_sample})
        return {"plan_id": plan.plan_id, "status": "scheduled", "target_bar": plan.target_bar,
                "predicted_target_sample": predicted}

    def _cancel_plan(self, plan_id: str) -> dict:
        plan = self.plans.get(plan_id)
        if plan is None:
            return {"plan_id": plan_id, "status": "unknown", "reason": "no_such_plan"}
        if plan.status == PlanStatus.scheduled:
            plan.status, plan.reason = PlanStatus.cancelled, "user_cancel"
            self._emit("plan.cancelled", {"plan_id": plan_id, "command_id": plan.command_id})
            return {"plan_id": plan_id, "status": "cancelled"}
        if plan.status == PlanStatus.committed:
            return {"plan_id": plan_id, "status": "committed", "reason": "past_commit_cutoff"}
        return {"plan_id": plan_id, "status": plan.status.value, "reason": "already_terminal"}

    def _stop_accompaniment(self, reason: str) -> dict:
        cancelled = []
        for p in self.plans.values():
            if p.status in (PlanStatus.scheduled, PlanStatus.committed):
                p.status, p.reason = PlanStatus.cancelled, reason
                cancelled.append(p.plan_id)
                self._emit("plan.cancelled", {"plan_id": p.plan_id, "command_id": p.command_id, "reason": reason})
        self.band_muted = True
        self._mute_changes.append((0, 0.0))
        self._emit("local.stop_accompaniment", {"cancelled": cancelled})
        return {"ok": True, "cancelled": cancelled}

    def _seek(self, sample: int) -> dict:
        for p in self.plans.values():
            if p.status in (PlanStatus.scheduled, PlanStatus.committed):
                p.status, p.reason = PlanStatus.expired, "epoch_changed"
                self._emit("plan.expired", {"plan_id": p.plan_id, "command_id": p.command_id, "reason": "epoch_changed"})
        self.perception.stop()
        self.source.seek(sample)
        self.epoch += 1
        self.epoch_offset = self.now
        self.loop = None
        self._loop_next = None
        self._live_resume_after = None
        self.mixer.voices.clear()
        self._new_epoch_components()
        self._emit("epoch.changed", {"source_sample": sample})
        return {"ok": True, "epoch": self.epoch}

    def _plans_for_bar(self, bar_number: int) -> list[ArrangementPlan]:
        return [p for p in self.plans.values() if p.status == PlanStatus.scheduled and p.target_bar == bar_number]

    def _commit_plans(self, bar_number: int, bar_start: int) -> ArrangementPlan | None:
        """The bar's downbeat has just been committed: lock in its plan (if
        still valid). From here events are generated with it."""
        chosen = None
        for plan in self._plans_for_bar(bar_number):
            reason = None
            if plan.epoch != self.epoch:
                reason = "stale_epoch"
            elif plan.beat_grid_version != self.grid.version and plan.loop_source is None and self.loop is None:
                reason = "grid_changed"
            elif plan.expected_arrangement_version != self.arr_version:
                reason = "stale_arrangement"
            elif bar_start < self.now:
                reason = "missed"
            if reason:
                plan.status, plan.reason = (PlanStatus.late if reason == "missed" else PlanStatus.expired), reason
                self._emit(f"plan.{plan.status.value}", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                                         "reason": reason})
                continue
            plan.status = PlanStatus.committed
            plan.committed_target_sample = bar_start
            self._emit("plan.committed", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                          "target_bar": bar_number, "committed_target_sample": bar_start})
            chosen = plan
        return chosen

    def _expire_overdue(self) -> None:
        for p in self.plans.values():
            if p.status == PlanStatus.scheduled:
                if p.target_bar < self.next_bar_number:
                    p.status, p.reason = PlanStatus.late, "missed"
                    self._emit("plan.late", {"plan_id": p.plan_id, "command_id": p.command_id, "reason": "missed"})
                elif p.beat_grid_version != self.grid.version and self.loop is None and p.loop_source is None:
                    p.status, p.reason = PlanStatus.expired, "grid_changed"
                    self._emit("plan.expired", {"plan_id": p.plan_id, "command_id": p.command_id,
                                                "reason": "grid_changed"})

    def generation_arrangement(self, sample: int | None = None) -> Arrangement:
        """Arrangement for events sounding at `sample`: a committed (not yet
        applied) plan takes effect from its target sample onward."""
        committed = [p for p in self.plans.values() if p.status == PlanStatus.committed
                     and (sample is None or p.committed_target_sample <= sample)]
        return committed[-1].resolved if committed else self.arrangement

    # --------------------------------------------------------------- history
    def input_window_start(self) -> int:
        return max(0, self.now - len(self.ring))

    def ring_read(self, start: int, end: int) -> np.ndarray:
        n = len(self.ring)
        idx = np.arange(start, end) % n
        return self.ring[idx].copy()

    def _ring_write(self, start: int, block: np.ndarray) -> None:
        n = len(self.ring)
        idx = np.arange(start, start + len(block)) % n
        self.ring[idx] = block

    # ----------------------------------------------------------------- beats
    def _start_bar(self, start: int, loop: bool = False) -> BarInfo:
        if self.current_bar is not None and self.current_bar.end is None:
            self.current_bar.end = start
            self._emit("bar.completed", self.current_bar.summary(), start)
        bar = BarInfo(self.next_bar_number, start, None, self.grid.version, self.epoch, loop=loop)
        if loop:
            bar.beats = 4
        self.next_bar_number += 1
        self.bars.append(bar)
        self.current_bar = bar
        return bar

    def _on_beat(self, beat: Beat) -> None:
        if self.loop is not None and (self.loop.stop_at is None or beat.sample < self.loop.stop_at):
            return          # the loop owns the audible grid; live beats keep the tracker honest only
        if self._live_resume_after is not None:
            if beat.beat_in_bar != 1 or beat.sample < self._live_resume_after:
                return
            self._live_resume_after = None
        step_seconds = beat.period / 4 / self.rate
        if beat.beat_in_bar == 1:
            plan = self._commit_plans(self.next_bar_number, beat.sample)
            arr = plan.resolved if plan is not None else self.generation_arrangement(beat.sample)
            shift = self.band.new_bar(beat.sample - self.epoch_offset, step_seconds, DRUM_LEVELS[arr.drums])
            if self.config.downbeat_mode != "v1":
                shift = 0
            if shift:
                self.grid.shift_downbeat(shift)
                self.band.bass.reset()
                self._emit("grid.downbeat_shift", {"shift_beats": shift, "grid_version": self.grid.version})
                beat = Beat(beat.count + (4 - shift) % 4, beat.sample, beat.period, self.grid.version)
                if plan is not None:
                    plan.status, plan.reason = PlanStatus.expired, "grid_changed"
                    self._emit("plan.expired", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                                "reason": "grid_changed"})
                self._expire_overdue()
        if beat.beat_in_bar == 1:
            bar = self._start_bar(beat.sample)
            self.contexts.append(BarContext(bar.number, beat.sample, self.band.pattern,
                                            None if self.band.arranger.profile is None else self.band.arranger.profile.copy(),
                                            step_seconds, self.band.arranger.intensity))
            self._emit("bar.started", {"bar": bar.number, "grid_version": self.grid.version,
                                       "bpm": round(60 * self.rate / beat.period, 3), "pattern": self.band.pattern,
                                       "description": self.band.arranger.description}, beat.sample)
        elif self.current_bar is not None and not self.current_bar.loop:
            self.current_bar.beats += 1
        if self.current_bar is None:
            return
        self.beats.append(beat)
        for j in range(4):
            sample = int(round(beat.sample + j * beat.period / 4))
            pos = (beat.count % 4) * 4 + j
            self.pending_steps.append((sample, pos, beat.count, step_seconds, self.current_bar.number,
                                       self.band.pattern))
            if self.contexts and self.contexts[-1].bar == self.current_bar.number:
                self.contexts[-1].step_samples.append(sample)

    def _generate_steps(self, horizon: int) -> None:
        while self.pending_steps and self.pending_steps[0][0] <= horizon:
            sample, pos, count, step_seconds, bar, pattern = self.pending_steps.popleft()
            if sample < self.now:
                continue
            arr = self.generation_arrangement(sample)
            voice = self.band.drum_voice(sample, pos, bar, pattern)
            if voice is not None:
                self.mixer.add(voice)
            off = self.epoch_offset
            for v in self.band.bass_voices(sample - off, pos, count, step_seconds, arr.bass, bar):
                v.start += off
                self.mixer.add(v)
                if self.contexts and self.contexts[-1].bar == bar:
                    self.contexts[-1].bass_voices.append(v)
            if self.current_bar is not None and pos % 4 == 0 and self.band.bass.chord is not None:
                from amp.chords import chord_name
                for b in reversed(self.bars):
                    if b.number == bar:
                        b.chords.append(chord_name(*self.band.bass.chord))
                        break

    # ------------------------------------------------------------------ loop
    def _begin_loop(self, plan: ArrangementPlan, at: int) -> None:
        src = plan.loop_source
        audio = self.ring_read(src.start_sample, src.end_sample)
        ctx_by_start = {c.start: c for c in self.contexts}
        contexts = [ctx_by_start.get(s) for s in src.bar_starts]
        self.loop = LoopState(f"loop-{plan.plan_id}", plan.plan_id, src, at, audio, contexts)
        self._loop_next = (at, 0, 0)
        self.pending_steps.clear()
        self.mixer.drop_voices_from(at)

    def _loop_bars(self, horizon: int) -> None:
        """Create loop bar boundaries and their voices as they enter the
        lookahead window: the loop's recorded accompaniment, once per wrap."""
        loop = self.loop
        while loop is not None and self._loop_next is not None and self._loop_next[0] <= horizon:
            sample, wrap, idx = self._loop_next
            if loop.stop_at is not None and sample >= loop.stop_at:
                self._loop_next = None
                break
            bar = self._start_bar(sample, loop=True)
            plan = self._commit_plans(bar.number, sample)
            if plan is not None and plan.stop_loop:
                loop.stop_at = sample
                self.current_bar.end = None
                self.bars.pop()
                self.next_bar_number -= 1
                self.current_bar = self.bars[-1] if self.bars else None
                self._live_resume_after = sample
                self._loop_next = None
                self._stop_loop_plan = plan
                # The live grid resumes at its next downbeat; this bar number is
                # reused by the live bar that follows.
                break
            arr = self.generation_arrangement(sample)
            offs = loop.offsets() + [loop.length]
            ctx = loop.contexts[idx]
            delta = sample - (ctx.start if ctx else loop.source.bar_starts[idx])
            if ctx is not None:
                intensity = DRUM_LEVELS[arr.drums]
                # The recorded pattern, unless the intensity has changed since;
                # keyed to the source bar so every wrap is identical
                pattern = ctx.pattern if intensity == ctx.intensity else rearrange_drums(ctx, intensity, ctx.bar)
                for k, s in enumerate(ctx.step_samples):
                    v = self.band.drum_voice(s + delta, k % 16, bar.number, pattern)
                    if v is not None:
                        self.mixer.add(v)
                for v in ctx.bass_voices:
                    self.mixer.add(Voice(v.start + delta, "bass", v.samples, v.velocity, bar.number, v.pos))
                bar.chords = list(next((b.chords for b in self.bars if b.start == ctx.start), []))
            self._emit("bar.started", {"bar": bar.number, "loop_id": loop.loop_id, "loop_bar": idx,
                                       "wrap": wrap}, sample)
            idx += 1
            if idx == len(loop.source.bar_starts):
                idx, wrap = 0, wrap + 1
            self._loop_next = (loop.start + wrap * loop.length + offs[idx], wrap, idx)

    # ---------------------------------------------------------------- render
    def process_block(self) -> bool:
        """Render one block. Returns False once the session has finished."""
        if self.finished:
            return False
        t0 = time.thread_time_ns()
        self.drain()
        if self.transport == "stopped" or (self.source.exhausted() and self._tail_done()):
            self._finish()
            return False
        if self.transport == "paused":
            return True
        frames = self.config.block
        start = self.now
        block = self.source.read(frames)
        dry = block.pcm if block is not None else np.zeros(frames, np.float32)
        if block is not None:
            self.perception.feed(PCMBlock(block.session_id, self.input_fed, self.rate, 1, dry))
            self.input_fed += frames
        self._ring_write(start, dry)

        obs = self.perception.latest
        est = obs.estimate
        if est is not None:
            est = (est[0], est[1] + self.epoch_offset / self.rate + self.config.beat_phase_offset_ms / 1000, est[2])
        was_locked, version = self.grid.locked, self.grid.version
        onset = None
        if self.config.downbeat_mode == "first_onset" and self.perception.take_onset is not None:
            onset = self.perception.take_onset + self.epoch_offset
        for beat in self.grid.update(est, start, onset):
            self._on_beat(beat)
        if self.grid.version != version:
            self._emit("grid.changed", {"locked": self.grid.locked, "grid_version": self.grid.version,
                                        "bpm": self.grid.bpm})
            if was_locked and not self.grid.locked:
                self.pending_steps.clear()
            self._expire_overdue()
        horizon = start + self.config.lookahead
        self._loop_bars(horizon)
        self._generate_steps(horizon)

        # Plans whose committed boundary falls inside this block apply here.
        gain_changes: dict[str, list] = {}
        guitar = dry.copy()
        for plan in sorted((p for p in self.plans.values() if p.status == PlanStatus.committed),
                           key=lambda p: p.committed_target_sample):
            target = plan.committed_target_sample
            if not (start <= target < start + frames):
                if target < start:
                    plan.status, plan.reason = PlanStatus.late, "missed_in_render"
                    self._emit("plan.late", {"plan_id": plan.plan_id, "reason": "missed_in_render"})
                continue
            offset = target - start
            self._apply(plan, offset, start, gain_changes, guitar, dry)
        if self.loop is not None:
            if not self.config.monitor_live_during_loop:
                lo = max(start, self.loop.start)
                hi = start + frames if self.loop.stop_at is None else min(start + frames, self.loop.stop_at)
                if hi > lo:
                    guitar[lo - start:hi - start] = 0      # the loop replaces the live take
            self._mix_loop(start, frames, guitar)
            if self.loop is not None and self.loop.stop_at is not None and self.loop.stop_at <= start:
                self.loop = None
        mutes, self._mute_changes = self._mute_changes, []
        out = self.mixer.render(start, frames, guitar, gain_changes, mutes)
        if self.config.record_stems:
            for s in STEM_NAMES:
                self.stems[s].append(out[s])
        self._last_block = out
        self.clock.advance(frames)
        self._publish()
        self.block_cpu_ns.append(time.thread_time_ns() - t0)
        self._release_hold()
        return True

    def _apply(self, plan, offset, start, gain_changes, guitar, dry) -> None:
        old = self.arrangement
        new = plan.resolved
        for stem in STEM_NAMES:
            if new.gain_db(stem) != old.gain_db(stem):
                gain_changes.setdefault(stem, []).append((offset, db_to_lin(new.gain_db(stem))))
        if plan.loop_source is not None:
            self._begin_loop(plan, start + offset)
        if plan.stop_loop and self.loop is not None:
            self.loop.stop_at = start + offset
        self.arrangement = new
        self.arr_version += 1
        arr_id = f"arr-{self.arr_version}"
        bar = next((b.number for b in reversed(self.bars) if b.start == start + offset), None)
        self.arr_history.append(self._history_entry(arr_id, new, bar, start + offset, plan.plan_id))
        plan.status = PlanStatus.applied
        plan.actual_sample = start + offset          # where the renderer applied it, this block
        self.applied_log.append({"plan_id": plan.plan_id, "command_id": plan.command_id,
                                 "committed_target_sample": plan.committed_target_sample,
                                 "applied_sample": plan.actual_sample, "bar": bar})
        self._emit("plan.applied", {"plan_id": plan.plan_id, "command_id": plan.command_id,
                                    "arrangement_id": arr_id, "bar": bar,
                                    "committed_target_sample": plan.committed_target_sample,
                                    "actual_sample": plan.actual_sample}, start + offset)

    def _mix_loop(self, start: int, frames: int, guitar: np.ndarray) -> None:
        loop = self.loop
        lo = max(start, loop.start)
        hi = start + frames if loop.stop_at is None else min(start + frames, loop.stop_at)
        if hi <= lo:
            return
        pos = (np.arange(lo, hi) - loop.start) % loop.length
        guitar[lo - start:hi - start] += loop.audio[pos]

    def _tail_done(self) -> bool:
        return self.now >= self.source.num_samples + int(self.config.tail_s * self.rate)

    def _finish(self) -> None:
        if not self.finished:
            self.finished = True
            for p in self.plans.values():
                if p.status in (PlanStatus.scheduled, PlanStatus.committed):
                    p.status, p.reason = PlanStatus.expired, "session_finished"
                    self._emit("plan.expired", {"plan_id": p.plan_id, "reason": "session_finished"})
            self.perception.stop()
            self._emit("session.finished", {"samples": self.now})
            self._publish(force=True)
            self._release_hold(final=True)

    # -------------------------------------------------------- offline driving
    def run_until(self, sample: int) -> None:
        while not self.finished and self.now < sample:
            self.process_block()

    def run_to_end(self) -> None:
        while self.process_block():
            pass

    def _release_hold(self, final: bool = False) -> None:
        with self._hold_cv:
            self._hold_cv.notify_all()

    def serve_while_held(self, until_event: threading.Event, poll_s: float = 0.002) -> None:
        """Offline driver: virtual time stands still while the control plane
        works; the mailbox is still served so its calls complete."""
        while not until_event.is_set():
            self.drain()
            self._publish()
            with self._hold_cv:
                self._hold_cv.wait(poll_s)
        self.drain()

    def stem_arrays(self) -> dict[str, np.ndarray]:
        return {s: (np.concatenate(v) if v else np.zeros(0, np.float32)) for s, v in self.stems.items()}

    def mix(self) -> np.ndarray:
        st = self.stem_arrays()
        return st["guitar"] + st["bass"] + st["drums"]
