"""Turn raw bars into a clean asset panel: exclusions, gap splitting, point-in-time universes."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import config as cfg


@dataclass(frozen=True)
class Panel:
    ret: np.ndarray  # (days, assets) simple return; NaN on an asset's first bar and when it has no bar
    qvol: np.ndarray  # quote volume; NaN when there is no bar
    names: np.ndarray
    survivor: np.ndarray  # still trading at download time, and not an earlier life of a reused ticker
    first_day: dt.date

    @property
    def alive(self) -> np.ndarray:
        return np.isfinite(self.qvol)

    def index(self, day: dt.date) -> int:
        return (day - self.first_day).days

    def date(self, i: int) -> dt.date:
        return self.first_day + dt.timedelta(int(i))

    def select(self, mask: np.ndarray) -> Panel:
        return Panel(
            self.ret[:, mask], self.qvol[:, mask], self.names[mask], self.survivor[mask], self.first_day
        )


def is_excluded(base: str, first_bar: dt.date, keep: frozenset[str] = frozenset()) -> bool:
    if base in keep:
        return False
    if base in cfg.STABLE_OR_FIAT or base in cfg.METAL_OR_WRAPPED or base in cfg.LEVERAGED:
        return True
    return base.endswith(cfg.TOKENIZED_EQUITY_SUFFIX) and first_bar >= cfg.TOKENIZED_EQUITY_FROM


def build(close, qvol, symbols, base, trading, first_day: dt.date, keep=frozenset()) -> Panel:
    rets, vols, names, surv = [], [], [], []
    for j, sym in enumerate(symbols):
        bars = np.flatnonzero(np.isfinite(close[:, j]) & (close[:, j] > 0))
        if len(bars) == 0 or is_excluded(str(base[j]), first_day + dt.timedelta(int(bars[0])), keep):
            continue
        lives = np.split(bars, np.flatnonzero(np.diff(bars) > 1) + 1)
        for n, life in enumerate(lives):
            r, v = np.full(len(close), np.nan), np.full(len(close), np.nan)
            r[life[1:]] = close[life[1:], j] / close[life[:-1], j] - 1
            v[life] = qvol[life, j]
            rets.append(r)
            vols.append(v)
            names.append(str(sym) if len(lives) == 1 else f"{sym}#{n + 1}")
            surv.append(bool(trading[j]) and n == len(lives) - 1)
    return Panel(np.column_stack(rets), np.column_stack(vols), np.array(names), np.array(surv), first_day)


def load(path: Path, keep: frozenset[str] = frozenset()) -> Panel:
    z = np.load(path)
    return build(
        z["close"], z["qvol"], z["symbols"], z["base"], z["trading"], dt.date.fromisoformat(str(z["first_day"])), keep
    )


@dataclass(frozen=True)
class Schedule:
    """Signal days, trade days and the point-in-time universe. Depends on volumes, never on returns."""

    signal: np.ndarray  # (K,) day index at whose close signals are measured
    trade: np.ndarray  # (K,) day index at whose close trades happen
    idx: np.ndarray  # (K, N) asset ids, most liquid first; -1 pads
    volshock: np.ndarray  # (K, N)


def schedule(
    panel: Panel, start: dt.date, end: dt.date, lag: int, top_n: int, weekday: int = cfg.SIGNAL_WEEKDAY
) -> Schedule:
    first, last = panel.index(start), panel.index(end)
    sig = np.array(
        [
            s
            for s in range(cfg.MIN_HISTORY, last + 1)
            if panel.date(s).weekday() == weekday
            and s + lag >= first
            and s + lag + cfg.HOLD_DAYS <= last
        ]
    )
    alive = panel.alive
    idx = np.full((len(sig), top_n), -1)
    shock = np.full((len(sig), top_n), np.nan)
    for k, s in enumerate(sig):
        seasoned = np.flatnonzero(alive[s - cfg.MIN_HISTORY + 1 : s + 1].all(axis=0))
        med = np.median(panel.qvol[s - cfg.VOLUME_WINDOW + 1 : s + 1][:, seasoned], axis=0)
        top = seasoned[np.argsort(-med, kind="stable")[:top_n]]
        idx[k, : len(top)] = top
        v = panel.qvol[s - 55 : s + 1][:, top]
        with np.errstate(divide="ignore", invalid="ignore"):
            shock[k, : len(top)] = np.log(v[-7:].mean(axis=0) / v.mean(axis=0))
    return Schedule(sig, sig + lag, idx, shock)
