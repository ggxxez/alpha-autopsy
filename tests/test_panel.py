import datetime as dt

import numpy as np

from autopsy import config as cfg
from autopsy.panel import build, is_excluded, schedule


def test_reused_ticker_becomes_two_assets():
    close = np.array([[80.0], [1.0], [0.00005], [np.nan], [np.nan], [8.87], [9.0]])
    p = build(close, np.where(np.isnan(close), np.nan, 1.0), ["LUNAUSDT"], ["LUNA"], [True], dt.date(2022, 5, 11))
    assert list(p.names) == ["LUNAUSDT#1", "LUNAUSDT#2"]
    assert list(p.survivor) == [False, True]
    assert np.nanmax(p.ret) < 0.02  # no 17,000,000% day


def test_exclusions():
    late, early = dt.date(2026, 7, 1), dt.date(2020, 1, 1)
    assert is_excluded("NVDAB", late) and not is_excluded("SHIB", early) and not is_excluded("YB", dt.date(2025, 10, 15))
    assert is_excluded("ETHUP", early) and not is_excluded("JUP", early) and not is_excluded("SYRUP", early)
    assert is_excluded("USDC", early) and not is_excluded("FRAX", late)


def test_universe_is_point_in_time(panel):
    sch = schedule(panel, dt.date(2020, 4, 15), dt.date(2020, 9, 10), 1, 30)
    for s, row in zip(sch.signal, sch.idx):
        assert panel.date(s).weekday() == 6
        ids = row[row >= 0]
        assert panel.alive[s - cfg.MIN_HISTORY + 1 : s + 1][:, ids].all()
    held = set(sch.idx[sch.idx >= 0].tolist())
    assert any(not panel.survivor[a] for a in held), "coins that later die must be in the universe"
