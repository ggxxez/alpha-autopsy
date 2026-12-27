"""Worlds in which skill is impossible, and worlds in which a known amount was planted."""
from __future__ import annotations

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import config as cfg
from .config import TRIALS
from .engine import Setup, run_all, run_one
from .panel import Schedule
from .stats import sharpe

SEED = 617


def flip(ret: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Give each day's whole cross-section one random sign.

    Because tomorrow's sign is independent of everything known today, any strategy that uses only the
    past has expected gross profit of exactly zero. `lean/NullWorld.lean` proves the finite version.
    """
    return np.clip(ret, -cfg.RETURN_CLIP, cfg.RETURN_CLIP) * signs[:, None]


def plant(ret: np.ndarray, setup: Setup, daily_edge: float) -> np.ndarray:
    """Add drift proportional to each coin's 28-day momentum rank, week by week, inside the given world."""
    out = ret.copy()
    sch = setup.sch
    for k in range(len(sch.signal)):
        ids = sch.idx[k][sch.idx[k] >= 0]
        s, e = sch.signal[k], sch.trade[k]
        mom = np.log1p(out[s - 27 : s + 1][:, ids]).sum(axis=0)
        z = 2 * np.argsort(np.argsort(mom)) / max(len(ids) - 1, 1) - 1
        week = np.arange(e + 1, e + cfg.HOLD_DAYS + 1)
        out[np.ix_(week, ids)] = np.maximum(out[np.ix_(week, ids)] + daily_edge * z, -0.99)
    return out


PLANTED = next(
    i for i, t in enumerate(TRIALS)
    if (t.signal, t.lookback, t.top_n, t.quantile, t.weighting) == ("mom", 28, 60, 0.20, "eq")
)  # fmt: skip

_state: dict = {}


def trim(ret: np.ndarray, *setups: Setup) -> tuple[np.ndarray, list[Setup], int]:
    """Keep only the days and coins the schedules touch. Returns the first kept day as an offset."""
    lo, hi = min(int(s.sch.signal[0]) for s in setups) - 84, max(int(s.days[-1]) for s in setups) + 1
    used = np.unique(np.concatenate([s.sch.idx[s.sch.idx >= 0] for s in setups]))
    new_id = np.full(ret.shape[1] + 1, -1)  # the last slot maps the -1 padding to itself
    new_id[used] = np.arange(len(used))
    small = [
        Setup(Schedule(s.sch.signal - lo, s.sch.trade - lo, new_id[s.sch.idx], s.sch.volshock), s.links)
        for s in setups
    ]
    return ret[lo:hi][:, used], small, lo


def pool_map(fn, jobs: list, init, args: tuple, workers: int | None = None) -> list:
    """Run jobs on single-threaded processes. Spawned, so the thread limits apply on every platform."""
    workers = workers or max(1, min(12, (os.cpu_count() or 2) // 2))
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    spawn = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=spawn, initializer=init, initargs=args) as pool:
        return list(pool.map(fn, jobs, chunksize=max(1, min(10, len(jobs) // (4 * workers)))))


def _init(ret: np.ndarray, setup: Setup, offset: int, days: int) -> None:
    _state.update(ret=ret, setup=setup, offset=offset, days=days)


def _world(job: tuple[int, float]) -> tuple[np.ndarray, float]:
    seed, edge = job
    ret, setup, lo = _state["ret"], _state["setup"], _state["offset"]
    signs = np.random.default_rng([SEED, seed]).choice([-1.0, 1.0], size=_state["days"])
    world = flip(ret, signs[lo : lo + len(ret)])
    gross = np.nan
    if edge:
        world = plant(world, setup, edge)
        gross = float(sharpe(run_one(world, setup, TRIALS[PLANTED], 0.0, 0.0)))
    return sharpe(run_all(world, setup, cfg.COST_BPS, cfg.SHORT_RATE)[0]), gross


def simulate(ret: np.ndarray, setup: Setup, jobs: list[tuple[int, float]], workers: int | None = None):
    """For each (seed, planted daily edge): net Sharpe of all trials, and the planted trial's gross Sharpe."""
    small, (small_setup,), offset = trim(ret, setup)
    got = pool_map(_world, jobs, _init, (small, small_setup, offset, len(ret)), workers)
    return np.array([g[0] for g in got]), np.array([g[1] for g in got])
