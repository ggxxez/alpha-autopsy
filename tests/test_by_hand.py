"""Hand-computed values, so a mistake made the same way in both engines still fails."""
import datetime as dt

import numpy as np
import pytest

from autopsy import config as cfg
from autopsy.engine import compute_signals, hold, link, target_weights
from autopsy.panel import Panel, Schedule, schedule
from autopsy.reference import _signal

START, END = dt.date(2020, 4, 15), dt.date(2020, 9, 10)


def _decisions(p, lag):
    sch = schedule(p, START, END, lag, 60)
    sig, vol = compute_signals(p.ret, sch)
    return sch, (sch.idx, sch.volshock, sig, target_weights(sig, vol, 0.20, "iv"))


@pytest.mark.parametrize("lag", [0, 1])
def test_decisions_ignore_everything_after_the_signal_close(panel, lag):
    sch, base = _decisions(panel, lag)
    assert (sch.trade - sch.signal == lag).all()
    for k in range(2, len(sch.signal) - 2, 3):
        cut, rng = sch.signal[k], np.random.default_rng(k)
        ret, qvol = panel.ret.copy(), panel.qvol.copy()
        tail = ret[cut + 1 :]
        ret[cut + 1 :] = np.where(np.isfinite(tail), rng.normal(0, 0.3, tail.shape).clip(-0.9), np.nan)
        qvol[cut + 1 :] *= rng.lognormal(0, 3, tail.shape)
        _, other = _decisions(Panel(ret, qvol, panel.names, panel.survivor, panel.first_day), lag)
        for a, b in zip(base, other):
            np.testing.assert_array_equal(a[..., : k + 1, :], b[..., : k + 1, :])


def test_short_financing_by_hand():
    idx = np.array([[0, 1]])
    sch = Schedule(np.array([0]), np.array([1]), idx, np.zeros((1, 2)))
    daily, _ = hold(np.zeros((9, 2)), sch, link(idx), np.array([[[0.5, -0.5]]]), 0.0, 0.10)
    assert daily[0, 0] == pytest.approx(-0.5 * 0.10 / 365, rel=1e-12)


@pytest.mark.parametrize("days_back, expected", [(27, np.log(1 / 1.25)), (28, 0.0)])
def test_28_day_high_window(days_back, expected):
    s, ret = 95, np.zeros((100, 1))
    ret[s - days_back], ret[s - days_back + 1] = 0.25, -0.20  # one-day spike to 1.25, then back to 1
    sch = Schedule(np.array([s]), np.array([s + 1]), np.array([[0]]), np.zeros((1, 1)))
    fast = compute_signals(ret, sch, (cfg.SIGNALS.index(("high", 28)),))[0][0, 0, 0]
    slow = _signal(Panel(ret, ret, None, None, dt.date(2020, 1, 1)), 0, s, "high", 28)
    assert fast == pytest.approx(expected, abs=1e-12) and slow == pytest.approx(expected, abs=1e-12)


def test_calendar_and_lag(panel):
    p = Panel(panel.ret, panel.qvol, panel.names, panel.survivor, dt.date(2017, 8, 17))
    assert p.date(0) == dt.date(2017, 8, 17) and p.date(p.index(dt.date(2017, 8, 20))).weekday() == 6
    sch = schedule(panel, START, END, 1, 60)
    assert panel.date(sch.trade[0]) == dt.date(2020, 4, 20)  # the first Monday on or after 15 April
