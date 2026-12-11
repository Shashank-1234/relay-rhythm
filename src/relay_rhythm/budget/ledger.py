"""Persistent global spend guard (SQLite, shared by every process).

Every paid call is preceded by a pessimistic *reservation*; the reservation
is admitted only if settled + open reservations + new estimate stays below
the cap minus headroom, inside one IMMEDIATE transaction (atomic across
processes). After the call it is settled from documented usage, or at the
full reserved amount when usage is missing or the call failed/disconnected.
Default cap is 0: nothing paid runs until RELAY_API_BUDGET_USD is set.
"""

from __future__ import annotations

import json
import os
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

DEFAULT_PATH = Path(os.environ.get("RELAY_LEDGER", Path.home() / ".relay_rhythm" / "spend.sqlite"))


class BudgetExceeded(RuntimeError):
    pass


class SpendLedger:
    def __init__(self, path: str | Path = DEFAULT_PATH, cap_usd: float | None = None, headroom_usd: float = 0.10):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        env_cap = os.environ.get("RELAY_API_BUDGET_USD", "0")
        self.cap = float(env_cap if cap_usd is None else cap_usd)
        self.headroom = headroom_usd
        with self._conn() as c:
            c.execute("""create table if not exists spend (
                id integer primary key autoincrement, created real, run_id text, item_id text,
                model text, reserved_usd real, settled_usd real, state text, basis text, usage text)""")

    @contextmanager
    def _conn(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        try:
            yield c
        finally:
            c.close()

    def _committed(self, c) -> float:
        row = c.execute("""select coalesce(sum(case when state='open' then reserved_usd else settled_usd end), 0)
                           from spend""").fetchone()
        return float(row[0])

    def reserve(self, run_id: str, item_id: str, model: str, estimate_usd: float, subcap_usd: float | None = None,
                subcap_run_prefix: str | None = None) -> int:
        if estimate_usd <= 0:
            raise ValueError("reservation must be positive")
        with self._conn() as c:
            c.execute("begin immediate")
            try:
                used = self._committed(c)
                limit = self.cap - self.headroom
                if used + estimate_usd > limit:
                    raise BudgetExceeded(f"reservation ${estimate_usd:.4f} would exceed cap ${self.cap:.2f} "
                                         f"(committed ${used:.4f}, headroom ${self.headroom:.2f})")
                if subcap_usd is not None:
                    pre = subcap_run_prefix or run_id
                    sub = c.execute("""select coalesce(sum(case when state='open' then reserved_usd else settled_usd
                                       end),0) from spend where run_id like ?""", (pre + "%",)).fetchone()[0]
                    if sub + estimate_usd > subcap_usd:
                        raise BudgetExceeded(f"subcap ${subcap_usd:.2f} for {pre} reached")
                cur = c.execute("""insert into spend (created, run_id, item_id, model, reserved_usd, state)
                                   values (?,?,?,?,?, 'open')""", (time.time(), run_id, item_id, model, estimate_usd))
                c.execute("commit")
                return int(cur.lastrowid)
            except BaseException:
                c.execute("rollback")
                raise

    def settle(self, rid: int, actual_usd: float | None, usage: dict | None = None, basis: str = "usage_metadata") -> float:
        """Settle from documented usage. Missing usage -> the full reservation."""
        with self._conn() as c:
            c.execute("begin immediate")
            reserved = c.execute("select reserved_usd from spend where id=?", (rid,)).fetchone()[0]
            if actual_usd is None:
                actual_usd, basis = reserved, "pessimistic_no_usage"
            elif actual_usd > reserved:
                basis += "+over_reservation"
            c.execute("update spend set settled_usd=?, state='settled', basis=?, usage=? where id=?",
                      (actual_usd, basis, json.dumps(usage or {}), rid))
            c.execute("commit")
        return actual_usd

    def remaining(self) -> float:
        with self._conn() as c:
            return self.cap - self.headroom - self._committed(c)

    def summary(self, run_prefix: str = "") -> dict:
        with self._conn() as c:
            rows = c.execute("""select model, count(*), coalesce(sum(settled_usd),0),
                                sum(case when state='open' then reserved_usd else 0 end),
                                sum(case when basis like 'pessimistic%' then 1 else 0 end)
                                from spend where run_id like ? group by model""", (run_prefix + "%",)).fetchall()
            total = c.execute("""select coalesce(sum(case when state='open' then reserved_usd else settled_usd end),0)
                                 from spend where run_id like ?""", (run_prefix + "%",)).fetchone()[0]
        return {"cap_usd": self.cap, "estimated_committed_usd": round(total, 6),
                "by_model": [{"model": m, "calls": n, "settled_usd": round(s, 6), "open_usd": round(o or 0, 6),
                              "pessimistic_settlements": p} for m, n, s, o, p in rows],
                "note": "application estimate from usage metadata, not provider billing"}
