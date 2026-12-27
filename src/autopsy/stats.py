"""Sharpe ratios and the tests that decide whether one means anything."""
from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy.stats import kurtosis, norm, skew

YEAR = 365
EULER = 0.5772156649015329


def sharpe(r: np.ndarray, axis: int = -1) -> np.ndarray:
    """Annualized Sharpe ratio of daily returns; zero for a flat series."""
    mean, sd = r.mean(axis=axis), r.std(axis=axis, ddof=1)
    return np.sqrt(YEAR) * np.divide(mean, sd, out=np.zeros_like(mean), where=sd > 1e-12)


def expected_max_sharpe(trial_sharpes: np.ndarray, n_trials: int) -> float:
    """Expected best Sharpe among n independent skill-less trials with this dispersion."""
    z = (1 - EULER) * norm.ppf(1 - 1 / n_trials) + EULER * norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.std(trial_sharpes, ddof=1) * z)


def deflated_sharpe(r: np.ndarray, trial_sharpes: np.ndarray, n_trials: int) -> float:
    """Probability that the true Sharpe beats what the best of n skill-less trials would show."""
    sr = sharpe(r) / np.sqrt(YEAR)
    sr0 = expected_max_sharpe(trial_sharpes, n_trials) / np.sqrt(YEAR)
    var = 1 - skew(r) * sr + (kurtosis(r, fisher=False) - 1) / 4 * sr**2
    return float(norm.cdf((sr - sr0) * np.sqrt(len(r) - 1) / np.sqrt(var)))


def pbo(returns: np.ndarray, blocks: int) -> tuple[float, np.ndarray]:
    """Probability of backtest overfitting by combinatorially symmetric cross-validation.

    `returns` is (trials, days). Returns the share of splits in which the in-sample winner lands in
    the bottom half out of sample, and the logit of its out-of-sample rank for every split.
    """
    n, days = returns.shape
    usable = returns[:, : days - days % blocks].reshape(n, blocks, -1)
    size = usable.shape[2]
    s1, s2 = usable.sum(axis=2), (usable**2).sum(axis=2)
    picks = np.array(list(combinations(range(blocks), blocks // 2)))
    train = np.zeros((len(picks), blocks))
    np.put_along_axis(train, picks, 1.0, axis=1)

    def sr(member: np.ndarray) -> np.ndarray:
        m = member.sum(axis=1, keepdims=True) * size
        mean = member @ s1.T / m
        return mean / np.sqrt(np.maximum(member @ s2.T / m - mean**2, 1e-18))

    best = sr(train).argmax(axis=1)
    test = sr(1 - train)
    mine = test[np.arange(len(picks)), best][:, None]
    ranks = ((test < mine).sum(axis=1) + ((test == mine).sum(axis=1) + 1) / 2) / (n + 1)  # ties share
    logit = np.log(ranks / (1 - ranks))
    return float((logit <= 0).mean()), logit


def bootstrap_sharpe(r: np.ndarray, reps: int, block: int, seed: int) -> np.ndarray:
    """Stationary-bootstrap draws of the annualized Sharpe ratio (Politis and Romano 1994)."""
    rng = np.random.default_rng(seed)
    n = len(r)
    at = rng.integers(n, size=reps)
    s1, s2 = np.zeros(reps), np.zeros(reps)
    for _ in range(n):
        x = r[at]
        s1 += x
        s2 += x * x
        jump = rng.random(reps) < 1 / block
        at = np.where(jump, rng.integers(n, size=reps), (at + 1) % n)
    mean = s1 / n
    return np.sqrt(YEAR) * mean / np.sqrt((s2 / n - mean**2) * n / (n - 1))
