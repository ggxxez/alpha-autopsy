import datetime as dt
from itertools import product

import numpy as np
import pytest
from conftest import make_panel

from autopsy.config import TRIALS
from autopsy.engine import Setup, hold, link, run_all
from autopsy.nulls import flip
from autopsy.panel import Panel, Schedule, schedule
from autopsy.reference import backtest

START, END = dt.date(2020, 4, 15), dt.date(2020, 9, 10)


@pytest.mark.parametrize("part", range(8))
def test_fast_engine_matches_the_literal_one(panel, part):
    fast, _ = run_all(panel.ret, Setup.of(schedule(panel, START, END, 1, 60)), 20, 0.10)
    for i in range(part, len(TRIALS), 8):
        slow = backtest(panel, TRIALS[i], START, END, 1, 20, 0.10)
        np.testing.assert_allclose(fast[i], slow, rtol=0, atol=1e-12, err_msg=TRIALS[i].name)


@pytest.mark.parametrize("lag", [0, 1])
def test_future_data_cannot_change_past_returns(panel, lag):
    setup = Setup.of(schedule(panel, START, END, lag, 60))
    before, _ = run_all(panel.ret, setup, 20, 0.10)
    cut = 190
    rng = np.random.default_rng(1)
    ret, qvol = panel.ret.copy(), panel.qvol.copy()
    ret[cut + 1 :] = np.where(np.isfinite(ret[cut + 1 :]), rng.normal(0, 0.3, ret[cut + 1 :].shape).clip(-0.9), np.nan)
    qvol[cut + 1 :] *= rng.lognormal(0, 3, qvol[cut + 1 :].shape)
    changed = Panel(ret, qvol, panel.names, panel.survivor, panel.first_day)
    setup2 = Setup.of(schedule(changed, START, END, lag, 60))
    after, _ = run_all(changed.ret, setup2, 20, 0.10)
    past = setup.days <= cut
    np.testing.assert_array_equal(before[:, past], after[:, past])
    assert not np.allclose(before[:, ~past], after[:, ~past])


def _two_coin(ret):
    idx = np.array([[0, 1]])
    sch = Schedule(np.array([0]), np.array([1]), idx, np.zeros((1, 2)))
    return hold(ret, sch, link(idx), np.array([[[0.5, -0.5]]]), 0.0020, 0.0)


def test_hand_worked_week():
    ret = np.zeros((9, 2))
    ret[2] = [0.10, -0.10]  # day one of the holding week
    ret[3] = [0.10, 0.0]
    daily, turnover = _two_coin(ret)
    assert turnover[0, 0] == pytest.approx(1.0)
    # 20 bps on 1.0 traded, +5% on the long, +5% on the short.
    assert daily[0, 0] == pytest.approx(0.05 + 0.05 - 0.002)
    # The long has drifted to 0.55, so the next 10% earns 0.055 on a NAV of 1.098.
    assert daily[0, 1] == pytest.approx(0.055 / 1.098)
    assert np.allclose(daily[0, 2:], 0)


def test_delisted_position_is_closed_at_its_last_price():
    ret = np.zeros((9, 2))
    ret[2, 0] = -0.40
    ret[3:, 0] = np.nan
    daily, _ = _two_coin(ret)
    assert daily[0, 0] == pytest.approx(-0.20 - 0.002)
    assert np.allclose(daily[0, 1:], 0)


def test_untradable_on_trade_day_means_no_position():
    ret = np.zeros((9, 2))
    ret[1:, 0] = np.nan
    _, turnover = _two_coin(ret)
    assert turnover[0, 0] == pytest.approx(0.5)


def test_every_sign_path_together_earns_exactly_nothing():
    """The finite statement proved in lean/NullWorld.lean, checked on the real engine."""
    panel = make_panel(assets=30, seed=3)
    setup = Setup.of(schedule(panel, dt.date(2020, 6, 1), dt.date(2020, 6, 30), 1, 60))
    flips = setup.days[3:11]  # straddles a rebalance, so weights depend on earlier flips
    assert len(setup.sch.signal) >= 2 and (setup.sch.idx >= 0).sum(axis=1).min() >= 10
    total = 0.0
    for path in product([-1.0, 1.0], repeat=len(flips)):
        signs = np.ones(len(panel.ret))
        signs[flips] = path
        daily, _ = run_all(flip(panel.ret, signs), setup, 0.0, 0.0)
        total = total + daily[:, np.isin(setup.days, flips)].sum(axis=1)
    np.testing.assert_allclose(total, 0, atol=1e-10)
