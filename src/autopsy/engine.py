"""Backtest all trials at once. `reference.py` holds a slow, literal version used to check this one."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import config as cfg
from .config import TRIALS, Trial
from .panel import Schedule

NAV_FLOOR = 0.01
ALL_SIGNALS = tuple(range(len(cfg.SIGNALS)))


@dataclass(frozen=True)
class Links:
    """For each slot in week k: where that coin sat in week k-1, and which old slots were dropped."""

    prev: np.ndarray
    dropped: np.ndarray


def link(idx: np.ndarray) -> Links:
    prev = np.full(idx.shape, -1)
    dropped = np.zeros(idx.shape, bool)
    for k in range(1, len(idx)):
        where = {a: i for i, a in enumerate(idx[k - 1]) if a >= 0}
        prev[k] = [where.get(a, -1) if a >= 0 else -1 for a in idx[k]]
        now = set(idx[k][idx[k] >= 0].tolist())
        dropped[k] = [a >= 0 and a not in now for a in idx[k - 1]]
    return Links(prev, dropped)


def compute_signals(ret: np.ndarray, sch: Schedule, which=ALL_SIGNALS) -> tuple[np.ndarray, np.ndarray]:
    """Signals (S, K, N), higher means buy, and 28-day volatility (K, N). Reads days <= sch.signal only."""
    span = 84
    days = sch.signal[:, None] + np.arange(-span + 1, 1)[None]  # (K, 84)
    col = np.where(sch.idx < 0, 0, sch.idx)
    logr = np.log1p(ret[days[:, :, None], col[:, None, :]])  # (K, 84, N)
    logr[np.broadcast_to((sch.idx < 0)[:, None, :], logr.shape)] = np.nan
    # Log price relative to the signal close, for offsets -84..0.
    rel = np.concatenate([-np.cumsum(logr[:, ::-1], axis=1)[:, ::-1], np.zeros_like(logr[:, :1])], axis=1)

    def one(kind: str, lb: int) -> np.ndarray:
        if kind == "mom":
            return -rel[:, -1 - lb]
        if kind == "momskip":
            return rel[:, -1 - 7] - rel[:, -1 - lb]
        if kind == "rev":
            return rel[:, -1 - lb]
        if kind == "lowvol":
            return -logr[:, -lb:].std(axis=1)
        if kind == "lowmax":
            return -logr[:, -lb:].max(axis=1)
        if kind == "high":
            return -rel[:, -lb:].max(axis=1)
        if kind == "volshock":
            return sch.volshock
        raise ValueError(kind)

    sig = np.stack([one(*cfg.SIGNALS[i]) for i in which])
    return sig, logr[:, -cfg.VOL_WINDOW :].std(axis=1)


def target_weights(sig: np.ndarray, vol: np.ndarray, quantile: float, weighting: str) -> np.ndarray:
    """(S, K, N) weights: +0.5 on the top quantile, -0.5 on the bottom; flat with too few names."""
    ok = np.isfinite(sig)
    n = ok.sum(axis=-1, keepdims=True)
    order = np.argsort(np.where(ok, sig, np.inf), axis=-1, kind="stable")
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.broadcast_to(np.arange(sig.shape[-1]), order.shape), axis=-1)
    m = np.floor(quantile * n + 1e-9).astype(int)
    size = np.ones_like(vol) if weighting == "eq" else 1 / np.maximum(vol, 1e-4)
    size = np.where(np.isfinite(size), size, 0.0)
    enough = n >= cfg.MIN_NAMES
    w = np.zeros(sig.shape)
    for leg, sign in ((ok & (rank >= n - m) & enough, 0.5), (ok & (rank < m) & enough, -0.5)):
        raw = np.where(leg, size, 0.0)
        total = raw.sum(axis=-1, keepdims=True)
        w += sign * np.divide(raw, total, out=np.zeros_like(raw), where=total > 0)
    return w


def hold(ret: np.ndarray, sch: Schedule, links: Links, w: np.ndarray, cost: float, short_rate: float):
    """Exact cash accounting for weights (S, K, N) traded at `sch.trade` closes and held HOLD_DAYS.

    Returns daily net returns (S, K*7) and one-way-summed turnover (S, K).
    """
    K, N = sch.idx.shape
    H = cfg.HOLD_DAYS
    col = np.where(sch.idx < 0, 0, sch.idx)
    days = sch.trade[:, None] + np.arange(1, H + 1)[None]
    r = np.nan_to_num(ret[days[:, :, None], col[:, None, :]], nan=0.0)  # no bar: cash at the last close
    grow = np.cumprod(1 + r, axis=1)  # (K, 7, N)
    # A coin with no bar on the trade day cannot be traded.
    k = np.arange(K)
    tradable = (sch.idx >= 0) & np.isfinite(ret[sch.trade[:, None], col])
    w = w * tradable[None]

    before = np.concatenate([np.ones((K, 1, N)), grow[:, :-1]], axis=1)
    pnl = np.matmul(grow - 1, w[..., None])[..., 0]  # (S, K, 7)
    owed = np.cumsum(np.matmul(before, np.maximum(-w, 0)[..., None])[..., 0], axis=2) * short_rate / 365
    turnover = np.empty(w.shape[:2])
    nav = np.empty(pnl.shape)
    drift = np.zeros((w.shape[0], N))
    for k in range(K):  # costs depend on last week's drifted weights
        prev = links.prev[k]
        old = np.where(prev >= 0, drift[:, prev], 0.0)
        turnover[:, k] = np.abs(w[:, k] - old).sum(1) + np.abs(drift[:, links.dropped[k]]).sum(1)
        nav[:, k] = np.maximum(1 + pnl[:, k] - owed[:, k] - cost * turnover[:, k, None], NAV_FLOOR)
        drift = w[:, k] * grow[k, -1] / nav[:, k, -1:]
    base = np.concatenate([np.ones_like(nav[:, :, :1]), nav[:, :, :-1]], axis=2)
    return (nav / base - 1).reshape(w.shape[0], K * H), turnover


@dataclass(frozen=True)
class Setup:
    """A schedule for the largest universe; smaller universes are its leading columns."""

    sch: Schedule
    links: dict[int, Links]

    @staticmethod
    def of(sch: Schedule) -> Setup:
        return Setup(sch, {n: link(sch.idx[:, :n]) for n in sorted({t.top_n for t in TRIALS})})

    @property
    def days(self) -> np.ndarray:
        return (self.sch.trade[:, None] + np.arange(1, cfg.HOLD_DAYS + 1)[None]).ravel()


def run_all(ret: np.ndarray, setup: Setup, cost_bps: float, short_rate: float, tie_rng=None):
    """Daily returns (128, days) and turnover (128, weeks), in TRIALS order.

    Equal signals rank by liquidity: the less liquid coin counts as higher. `tie_rng` breaks ties at random.
    """
    sch = setup.sch
    sig, vol = compute_signals(ret, sch)
    if tie_rng is not None:
        sig = sig + 1e-11 * tie_rng.standard_normal(sig.shape)
    s_of = {s: i for i, s in enumerate(cfg.SIGNALS)}
    out = np.empty((len(TRIALS), len(sch.signal) * cfg.HOLD_DAYS))
    turn = np.empty((len(TRIALS), len(sch.signal)))
    groups: dict[tuple, list[int]] = {}
    for i, t in enumerate(TRIALS):
        groups.setdefault((t.top_n, t.quantile, t.weighting), []).append(i)
    for (n, q, weighting), members in groups.items():
        sub = Schedule(sch.signal, sch.trade, sch.idx[:, :n], sch.volshock[:, :n])
        pick = [s_of[TRIALS[i].signal, TRIALS[i].lookback] for i in members]
        w = target_weights(sig[pick][:, :, :n], vol[:, :n], q, weighting)
        out[members], turn[members] = hold(ret, sub, setup.links[n], w, cost_bps / 1e4, short_rate)
    return out, turn


def run_one(
    ret: np.ndarray, setup: Setup, t: Trial, cost_bps: float, short_rate: float, leg: int = 0, tie_rng=None
):
    """Daily returns of a single trial, optionally only its long (+1) or short (-1) leg."""
    sch, n = setup.sch, t.top_n
    sig, vol = compute_signals(ret, sch, (cfg.SIGNALS.index((t.signal, t.lookback)),))
    if tie_rng is not None:
        sig = sig + 1e-11 * tie_rng.standard_normal(sig.shape)
    w = target_weights(sig[:, :, :n], vol[:, :n], t.quantile, t.weighting)
    if leg:
        w = np.where(np.sign(w) == leg, w, 0.0)
    sub = Schedule(sch.signal, sch.trade, sch.idx[:, :n], sch.volshock[:, :n])
    return hold(ret, sub, setup.links[n], w, cost_bps / 1e4, short_rate)[0][0]
