import datetime as dt

import numpy as np
import pytest

from autopsy.panel import build

FIRST = dt.date(2020, 1, 1)


def make_panel(days=260, assets=40, seed=0):
    """Random prices with staggered listings, delistings, a halt and a dead-flat coin."""
    rng = np.random.default_rng(seed)
    common = rng.normal(0, 0.03, (days, 1))
    close = np.exp(np.cumsum(common + rng.normal(0, 0.05, (days, assets)), axis=0))
    qvol = np.exp(rng.normal(14, 1, (1, assets)) + rng.normal(0, 0.4, (days, assets)))
    trading = np.ones(assets, bool)
    for j in range(0, assets, 4):
        close[: rng.integers(5, 100), j] = np.nan
    for j in range(1, assets, 4):
        close[rng.integers(130, days - 5) :, j] = np.nan
        trading[j] = False
    close[150:160, 2] = np.nan
    close[:, 3] = 1.0
    qvol[np.isnan(close)] = np.nan
    names = np.array([f"C{j:02d}USDT" for j in range(assets)])
    return build(close, qvol, names, np.array([n[:3] for n in names]), trading, FIRST)


@pytest.fixture(scope="session")
def panel():
    return make_panel()
