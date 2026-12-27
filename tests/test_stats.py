import numpy as np
import pytest

from autopsy import stats


def noise(n, days, seed=0):
    return np.random.default_rng(seed).normal(0, 0.01, (n, days))


def test_sharpe_of_flat_series_is_zero():
    assert stats.sharpe(np.zeros(100)) == 0


def test_expected_max_matches_simulation():
    sr = stats.sharpe(noise(128 * 400, 365)).reshape(400, 128)
    got = np.mean([stats.expected_max_sharpe(x, 128) for x in sr])
    assert got == pytest.approx(sr.max(axis=1).mean(), rel=0.03)


def test_deflated_sharpe_is_calibrated_and_falls_with_more_trials():
    r = noise(128, 1460, 1)
    sr = stats.sharpe(r)
    best = r[sr.argmax()]
    few, many = stats.deflated_sharpe(best, sr, 2), stats.deflated_sharpe(best, sr, 1000)
    assert many < few and stats.deflated_sharpe(best, sr, 128) < 0.95
    assert stats.deflated_sharpe(r[0] + 0.002, sr, 128) > 0.99


def test_pbo_is_half_for_noise_and_zero_for_a_real_winner():
    got = np.mean([stats.pbo(noise(40, 800, s), 10)[0] for s in range(30)])
    assert 0.38 < got < 0.62
    r = noise(40, 800, 5)
    r[7] += 0.004
    assert stats.pbo(r, 10)[0] < 0.02


def test_bootstrap_interval_matches_theory_for_iid_returns():
    r = noise(1, 1095, 2)[0]
    draws = stats.bootstrap_sharpe(r, 4000, 5, seed=0)
    assert draws.mean() == pytest.approx(float(stats.sharpe(r)), abs=0.05)
    assert draws.std() == pytest.approx(np.sqrt(365 / 1095), rel=0.1)
