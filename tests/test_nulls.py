import datetime as dt

import numpy as np

from autopsy import config as cfg
from autopsy import enginecheck, nulls
from autopsy.engine import Setup, run_all
from autopsy.nulls import PLANTED, flip, plant
from autopsy.panel import schedule
from autopsy.stats import sharpe


def test_planted_edge_raises_the_right_trial(panel):
    setup = Setup.of(schedule(panel, dt.date(2020, 4, 15), dt.date(2020, 9, 10), 1, 60))
    gains = []
    for seed in range(12):
        signs = np.random.default_rng(seed).choice([-1.0, 1.0], len(panel.ret))
        world = flip(panel.ret, signs)
        a = sharpe(run_all(world, setup, 0, 0)[0][PLANTED])
        b = sharpe(run_all(plant(world, setup, 0.005), setup, 0, 0)[0][PLANTED])
        gains.append(b - a)
    assert np.mean(gains) > 1


def test_simulate_matches_an_untrimmed_run(panel):
    """The worker path (trim, spawn, flip, plant) must give what a plain run on the full panel gives."""
    setup = Setup.of(schedule(panel, dt.date(2020, 4, 15), dt.date(2020, 9, 10), 1, 60))
    jobs = [(0, 0.0), (1, 0.002)]
    got, _ = nulls.simulate(panel.ret, setup, jobs, workers=2)
    for row, (seed, edge) in zip(got, jobs, strict=True):
        signs = np.random.default_rng([nulls.SEED, seed]).choice([-1.0, 1.0], size=len(panel.ret))
        world = flip(panel.ret, signs)
        if edge:
            world = plant(world, setup, edge)
        want = sharpe(run_all(world, setup, cfg.COST_BPS, cfg.SHORT_RATE)[0])
        np.testing.assert_allclose(row, want, rtol=0, atol=1e-9)


def test_clipping_daily_profit_invents_an_edge():
    sr = enginecheck.stop_loss_sharpes(0).mean(axis=2)  # (leverage, method)
    assert np.abs(sr[:, [0, 2]]).max() < 0.15, "an honest backtest of a coin flip scores zero"
    assert sr[:, 1].min() > 1.4
