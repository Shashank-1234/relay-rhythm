import multiprocessing as mp

import pytest

from relay_rhythm.budget.ledger import BudgetExceeded, SpendLedger
from relay_rhythm.budget.rates import cost_usd


def test_default_cap_zero_blocks_everything(tmp_path, monkeypatch):
    monkeypatch.delenv("RELAY_API_BUDGET_USD", raising=False)
    led = SpendLedger(tmp_path / "s.sqlite")
    with pytest.raises(BudgetExceeded):
        led.reserve("r", "i", "gemini-4-live", 0.001)


def test_reserve_settle_and_cap(tmp_path):
    led = SpendLedger(tmp_path / "s.sqlite", cap_usd=1.0, headroom_usd=0.1)
    a = led.reserve("run1", "c1", "m", 0.5)
    with pytest.raises(BudgetExceeded):
        led.reserve("run1", "c2", "m", 0.5)        # 0.5 open + 0.5 > 0.9
    led.settle(a, 0.1)
    b = led.reserve("run1", "c2", "m", 0.5)
    led.settle(b, None)                            # missing usage -> full reservation
    assert led.summary()["estimated_committed_usd"] == pytest.approx(0.6)
    assert led.remaining() == pytest.approx(0.3)


def test_subcap(tmp_path):
    led = SpendLedger(tmp_path / "s.sqlite", cap_usd=5.0)
    led.reserve("smoke-1", "a", "m", 0.2)
    with pytest.raises(BudgetExceeded):
        led.reserve("smoke-1", "b", "m", 0.1, subcap_usd=0.25, subcap_run_prefix="smoke")


def _hammer(path, n, out):
    led = SpendLedger(path, cap_usd=1.0, headroom_usd=0.0)
    ok = 0
    for i in range(n):
        try:
            led.reserve("p", str(i), "m", 0.01)
            ok += 1
        except BudgetExceeded:
            pass
    out.put(ok)


def test_concurrent_processes_never_overspend(tmp_path):
    q = mp.get_context("spawn").Queue()
    procs = [mp.get_context("spawn").Process(target=_hammer, args=(tmp_path / "s.sqlite", 60, q)) for _ in range(4)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    total = sum(q.get() for _ in procs)
    assert total == 100      # exactly cap / 0.01 admitted across processes


def test_cost_formula():
    assert cost_usd("gemini-4-live", in_audio=1_000_000) == pytest.approx(3.0)
    assert cost_usd("gemini-4-live", in_text=2000, out_audio=500) == pytest.approx(0.0015 + 0.006)
