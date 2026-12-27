"""A slow, literal backtest of one trial: loops, dicts and a cash balance. Exists to check engine.py."""
from __future__ import annotations

import math
import statistics

from . import config as cfg
from .config import Trial
from .panel import Panel


def _signal(panel: Panel, a: int, s: int, kind: str, lb: int) -> float:
    r = [math.log(1 + panel.ret[d, a]) for d in range(s - 83, s + 1)]
    if kind == "mom":
        return sum(r[-lb:])
    if kind == "momskip":
        return sum(r[-lb:-7])
    if kind == "rev":
        return -sum(r[-lb:])
    if kind == "lowvol":
        return -statistics.pstdev(r[-lb:])
    if kind == "lowmax":
        return -max(r[-lb:])
    if kind == "high":
        price = [1.0]
        for x in r[-(lb - 1) :]:
            price.append(price[-1] * math.exp(x))
        return math.log(price[-1] / max(price))
    v = [panel.qvol[d, a] for d in range(s - 55, s + 1)]
    return math.log(statistics.fmean(v[-7:]) / statistics.fmean(v))


def backtest(panel: Panel, trial: Trial, start, end, lag: int, cost_bps: float, short_rate: float) -> list[float]:
    alive = panel.alive
    A = panel.ret.shape[1]
    first, last = panel.index(start), panel.index(end)
    held: dict[int, float] = {}  # asset -> signed notional
    nav, out = 1.0, []
    for s in range(cfg.MIN_HISTORY, last + 1):
        e = s + lag
        if panel.date(s).weekday() != cfg.SIGNAL_WEEKDAY or e < first or e + cfg.HOLD_DAYS > last:
            continue
        seasoned = [a for a in range(A) if all(alive[d, a] for d in range(s - cfg.MIN_HISTORY + 1, s + 1))]
        liq = {a: statistics.median(panel.qvol[s - cfg.VOLUME_WINDOW + 1 : s + 1, a].tolist()) for a in seasoned}
        uni = sorted(seasoned, key=lambda a: (-liq[a], a))[: trial.top_n]
        score = {a: _signal(panel, a, s, trial.signal, trial.lookback) for a in uni}
        pos = {a: i for i, a in enumerate(uni)}
        ranked = sorted(uni, key=lambda a: (score[a], pos[a]))
        m = int(trial.quantile * len(uni) + 1e-9)
        target: dict[int, float] = {}
        if len(uni) >= cfg.MIN_NAMES:
            for leg, sign in ((ranked[-m:], 0.5), (ranked[:m], -0.5)):
                size = {}
                for a in leg:
                    lr = [math.log(1 + panel.ret[d, a]) for d in range(s - cfg.VOL_WINDOW + 1, s + 1)]
                    size[a] = 1.0 if trial.weighting == "eq" else 1 / max(statistics.pstdev(lr), 1e-4)
                total = sum(size.values())
                for a in leg:
                    if math.isfinite(panel.ret[e, a]):
                        target[a] = sign * size[a] / total * nav
        traded = sum(abs(target.get(a, 0) - held.get(a, 0)) for a in set(target) | set(held))
        held, start_nav = target, nav
        nav -= traded * cost_bps / 1e4
        for i, d in enumerate(range(e + 1, e + cfg.HOLD_DAYS + 1)):
            nav -= sum(-x for x in held.values() if x < 0) * short_rate / 365
            for a, x in held.items():
                r = panel.ret[d, a]
                if math.isfinite(r):
                    nav += x * r
                    held[a] = x * (1 + r)
            out.append(nav / start_nav - 1)
            start_nav = nav
    return out
