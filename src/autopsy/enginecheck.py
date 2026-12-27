"""Can a backtester be trusted? Feed it a market in which no rule can win and see whether it wins.

Two subjects. First this project's own engine. Then a tempting shortcut:
imitating a stop-loss and a profit target by clipping each day's close-to-close profit. The rule traded is
a plain moving-average trend rule; the market is a coin flip, so an honest answer is a Sharpe ratio of zero.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import config as cfg
from . import stats
from .config import TRIALS
from .engine import run_all
from .nulls import SEED, flip, pool_map, trim
from .panel import load
from .study import ROOT, _setup

DAYS, WORLDS, STEPS, WARMUP = 1256, 250, 48, 60
BATCHES = 8
STOP, TARGET = 1.0, 2.0  # in units of yesterday's 20-day volatility
LEVERAGE = (1, 3, 6)


def _mean(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(x.shape, np.nan)
    c = np.concatenate([np.zeros((len(x), 1)), np.cumsum(x, axis=1)], axis=1)
    out[:, n - 1 :] = (c[:, n:] - c[:, :-n]) / n
    return out


def _yesterday(x: np.ndarray) -> np.ndarray:
    return np.concatenate([np.full((len(x), 1), np.nan), x[:, :-1]], axis=1)


def market(rng: np.random.Generator) -> np.ndarray:
    """Intraday returns (worlds, days, steps) with changing volatility and fair, independent signs."""
    h = np.zeros((WORLDS, DAYS))
    shocks = rng.normal(0, 0.1, h.shape)
    for t in range(1, DAYS):
        h[:, t] = 0.97 * h[:, t - 1] + shocks[:, t]
    size = 0.0105 * np.exp(h - h.var() / 2)[:, :, None] / np.sqrt(STEPS)
    return size * np.abs(rng.normal(size=(WORLDS, DAYS, STEPS))) * rng.choice([-1.0, 1.0], (WORLDS, DAYS, STEPS))


def stop_loss_sharpes(batch: int) -> np.ndarray:
    """Sharpe ratios (leverage, method, world); methods are no stop, daily clip, intraday stop."""
    rng = np.random.default_rng([SEED, 4, batch])
    path = np.cumsum(market(rng), axis=2)  # additive, so every path is an exact fair game
    day = path[:, :, -1]
    price = np.cumsum(day, axis=1)
    vol = _yesterday(np.sqrt(np.maximum(_mean(day**2, 20) - _mean(day, 20) ** 2, 1e-12)))
    side = _yesterday(np.sign(_mean(price, 20) - _mean(price, 50)))
    live = slice(WARMUP, None)
    side, vol, day, path = side[:, live], vol[:, live], day[:, live], path[:, live]
    out = []
    for lev in LEVERAGE:
        size = lev * 0.01 / vol
        plain = side * day * size
        clipped = np.clip(plain, -STOP * vol, TARGET * vol)
        running = side[:, :, None] * path * size[:, :, None]
        hit = (running <= -STOP * vol[:, :, None]) | (running >= TARGET * vol[:, :, None])
        first = np.where(hit.any(axis=2), hit.argmax(axis=2), STEPS - 1)
        filled = np.take_along_axis(running, first[:, :, None], axis=2)[:, :, 0]  # at the price traded
        out.append([np.sqrt(252) * x.mean(axis=1) / x.std(axis=1, ddof=1) for x in (plain, clipped, filled)])
    return np.array(out)


_state: dict = {}


def _init(ret, setup, offset, days):
    _state.update(ret=ret, setup=setup, offset=offset, days=days)


def _pair(seed: int) -> float:
    """Mean gross Sharpe of all trials over one world and its mirror image, which shrinks the noise."""
    ret, lo = _state["ret"], _state["offset"]
    signs = np.random.default_rng([SEED, 3, seed]).choice([-1.0, 1.0], size=_state["days"])[lo : lo + len(ret)]
    both = [stats.sharpe(run_all(flip(ret, s), _state["setup"], 0.0, 0.0)[0]).mean() for s in (signs, -signs)]
    return float(np.mean(both))


def own_engine(panel_path: Path, pairs: int = 400) -> dict:
    """Average gross Sharpe of all 128 trials when this project's engine trades coin-flip worlds."""
    panel = load(panel_path)
    small, (setup,), lo = trim(panel.ret, _setup(panel, cfg.IS_START, cfg.IS_END, cfg.LAG_DAYS))
    sr = np.array(pool_map(_pair, list(range(pairs)), _init, (small, setup, lo, len(panel.ret))))
    return {
        "trials": len(TRIALS),
        "worlds": 2 * pairs,
        "mean": round(float(sr.mean()), 3),
        "se": round(float(sr.std(ddof=1) / np.sqrt(pairs)), 3),
    }


def run(panel_path: Path) -> dict:
    sr = np.concatenate([stop_loss_sharpes(b) for b in range(BATCHES)], axis=2)
    table = [
        {
            "leverage": lev,
            **{
                name: {"mean": round(float(x.mean()), 2), "se": round(float(x.std(ddof=1) / len(x) ** 0.5), 3)}
                for name, x in zip(("no_stop", "daily_clip", "intraday_stop"), rows, strict=True)
            },
        }
        for lev, rows in zip(LEVERAGE, sr, strict=True)
    ]
    out = {
        "own_engine": own_engine(panel_path),
        "stop_loss_shortcut": table,
        "setup": {"worlds": sr.shape[2], "days": DAYS, "stop_vol": STOP, "target_vol": TARGET},
    }
    path = ROOT / "results/enginecheck.json"
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out
