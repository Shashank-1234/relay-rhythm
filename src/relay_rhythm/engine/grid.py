"""Beat grid in the input/output sample domain.

A sample-index port of V1's BeatFollower._run (drums/follower.py): the same
lock-in delay, per-beat phase/tempo correction (0.3 / 0.1 of the timing
error), jump on a >8% tempo change, and loss when the tracker loses the
beat. What changes is the clock: no sleeps or perf_counter, only sample
indices, and beats are committed `lookahead` samples before they sound so
the renderer never waits.

The grid is *version*ed: lock, jump, re-lock and downbeat shifts bump the
version so plans bound to an older grid are never applied blindly.
Downbeat convention (docs/decisions.md): mode "first_onset" (default) makes
the beat nearest the take's first onset after silence beat 1 - a player
starting a take on the downbeat. Mode "v1" keeps V1's convention: the first
committed beat after lock is beat 1 and V1's accent check may shift it once,
two bars later. Neither is bar-phase estimation from tempo alone.
"""

from __future__ import annotations

from dataclasses import dataclass

from drums.follower import JUMP_RATIO, LOCK_IN_SECONDS, PHASE_CORRECTION, TEMPO_CORRECTION

BEATS_PER_BAR = 4


@dataclass(frozen=True)
class Beat:
    count: int            # beats since lock (bar position = count % 4)
    sample: int
    period: float         # samples per beat at commit time
    grid_version: int

    @property
    def beat_in_bar(self) -> int:
        return self.count % BEATS_PER_BAR + 1


class GridTracker:
    def __init__(self, rate: int, lookahead_samples: int, lock_in_s: float = LOCK_IN_SECONDS):
        self.rate = rate
        self.lookahead = lookahead_samples
        self.lock_in = int(lock_in_s * rate)
        self.version = 0
        self.locked = False
        self._locked_since: int | None = None
        self._last_estimate = None
        self.period: float | None = None
        self.next_beat: float | None = None
        self.count = 0
        self.last_committed: Beat | None = None

    @property
    def bpm(self) -> float | None:
        return None if self.period is None else 60.0 * self.rate / self.period

    def _unlock(self) -> None:
        if self.locked:
            self.version += 1
        self.locked = False
        self._locked_since = None
        self.period = None
        self.next_beat = None
        self._last_estimate = None

    def reset(self) -> None:
        self._unlock()
        self.last_committed = None

    def shift_downbeat(self, shift_beats: int) -> None:
        """V1 arranger: the player's beat 1 is `shift_beats` into our bar."""
        if shift_beats % BEATS_PER_BAR:
            self.count += (BEATS_PER_BAR - shift_beats) % BEATS_PER_BAR
            self.version += 1

    def update(self, estimate, now: int, take_onset: int | None = None) -> list[Beat]:
        """estimate: (bpm, beat_time_seconds_of_input, confidence) or None.
        now: next sample the renderer will produce. Returns newly committed
        beats (sample >= now), in order."""
        if estimate is None:
            self._unlock()
            return []
        bpm, beat_time, _ = estimate
        est_period = 60.0 * self.rate / bpm
        beat_sample = beat_time * self.rate
        if not self.locked:
            if self._locked_since is None:
                self._locked_since = now
            if now - self._locked_since < self.lock_in:
                return []
            self.period = est_period
            ahead = int((now + 0.1 * self.rate - beat_sample) / est_period) + 1
            self.next_beat = beat_sample + ahead * est_period
            self.count = 0
            if take_onset is not None:
                self.count = int(round((self.next_beat - take_onset) / est_period)) % BEATS_PER_BAR
            self.locked = True
            self.version += 1
            self._last_estimate = estimate
        out = []
        while self.next_beat <= now + self.lookahead:
            if estimate is not self._last_estimate:
                self._last_estimate = estimate
                predicted = beat_sample + round((self.next_beat - beat_sample) / est_period) * est_period
                error = predicted - self.next_beat
                if abs(est_period / self.period - 1) > JUMP_RATIO:
                    self.period = est_period
                    self.next_beat = predicted
                    while self.next_beat < now + 0.01 * self.rate:
                        self.next_beat += self.period
                        self.count += 1
                    self.version += 1
                else:
                    self.next_beat += PHASE_CORRECTION * error
                    self.period += TEMPO_CORRECTION * error
            floor = now if self.last_committed is None else max(now, self.last_committed.sample + int(self.period / 2))
            if self.next_beat < floor:
                # Never commit into rendered audio or on top of the last beat
                self.next_beat += self.period
                self.count += 1
                continue
            beat = Beat(self.count, int(round(self.next_beat)), self.period, self.version)
            out.append(beat)
            self.last_committed = beat
            self.count += 1
            self.next_beat += self.period
        return out

    def predict_beat(self, beats_after_next: int) -> int | None:
        """Sample of the beat `beats_after_next` after the next uncommitted
        one, extrapolated at the current period."""
        if not self.locked:
            return None
        return int(round(self.next_beat + beats_after_next * self.period))
