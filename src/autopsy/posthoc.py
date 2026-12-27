"""Diagnostics chosen AFTER seeing the result. They explain the verdict and never change it.

Most of them answer objections raised in an adversarial review before publication.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import norm, spearmanr

from . import config as cfg
from . import stats
from .config import TRIALS
from .engine import Setup, hold, run_all, run_one
from .nulls import PLANTED, SEED, flip, plant, pool_map, trim
from .panel import Panel, load, schedule
from .study import MAX_N, ROOT, _setup

IS, OOS = (cfg.IS_START, cfg.IS_END), (cfg.OOS_START, cfg.OOS_END)
NULL_RUNS, CONTROL_RUNS, TIE_RUNS = 400, 100, 200
EDGES = (0.0, 0.0010, 0.0015, 0.0020, 0.0030, 0.0050)
_state: dict = {}


def _init(ret, setups, offset, days, null_best):
    _state.update(ret=ret, setups=setups, offset=offset, days=days, null_best=null_best)


def _five_checks(is_all: np.ndarray, oos_all: np.ndarray, at_40bps: float) -> list[bool]:
    sr = stats.sharpe(is_all)
    best = int(sr.argmax())
    worse = _state["null_best"] >= sr[best]
    draws = stats.bootstrap_sharpe(oos_all[best], 1000, cfg.BOOTSTRAP_BLOCK, seed=SEED)
    return [
        (1 + worse.sum()) / (1 + len(worse)) < 0.05,
        stats.deflated_sharpe(is_all[best], sr, len(TRIALS)) > 0.95,
        stats.pbo(is_all, cfg.CSCV_BLOCKS)[0] < 0.20,
        at_40bps > 0,
        np.quantile(draws, 0.025) > 0,
    ]


def _world(job: tuple[int, float, bool]):
    """One coin-flip world over both windows: Sharpes of all trials, and the five checks if asked."""
    seed, edge, checks = job
    ret, (is_setup, oos_setup), lo = _state["ret"], _state["setups"], _state["offset"]
    # Not the registered worlds, whose best Sharpes are the yardstick here. The +1 matters: numpy pads
    # seeds with zeros, so [SEED, 1, 0] would repeat registered world 1.
    signs = np.random.default_rng([SEED, 1, seed + 1]).choice([-1.0, 1.0], size=_state["days"])
    world = flip(ret, signs[lo : lo + len(ret)])
    if edge:
        world = plant(plant(world, is_setup, edge), oos_setup, edge)
    is_all, _ = run_all(world, is_setup, cfg.COST_BPS, cfg.SHORT_RATE)
    oos_all, _ = run_all(world, oos_setup, cfg.COST_BPS, cfg.SHORT_RATE)
    gross = float(stats.sharpe(run_one(world, is_setup, TRIALS[PLANTED], 0.0, 0.0)))
    passed = None
    if checks:
        best = TRIALS[int(stats.sharpe(is_all).argmax())]
        passed = _five_checks(
            is_all, oos_all, run_one(world, is_setup, best, 2 * cfg.COST_BPS, cfg.SHORT_RATE).mean()
        )
    return stats.sharpe(is_all), stats.sharpe(oos_all), gross, passed


def _ties(job: tuple[int, int]):
    """The study with equal signals ranked at random instead of by liquidity."""
    seed, chosen = job
    is_setup, oos_setup = _state["setups"]
    rng = np.random.default_rng([SEED, 2, seed])
    is_all, _ = run_all(_state["ret"], is_setup, cfg.COST_BPS, cfg.SHORT_RATE, tie_rng=rng)
    oos = run_one(_state["ret"], oos_setup, TRIALS[chosen], cfg.COST_BPS, cfg.SHORT_RATE, tie_rng=rng)
    sr = stats.sharpe(is_all)
    return (
        sr[chosen],
        stats.sharpe(oos),
        stats.pbo(is_all, cfg.CSCV_BLOCKS)[0],
        stats.deflated_sharpe(is_all[sr.argmax()], sr, len(TRIALS)),
    )


def _r(x, digits=4):
    return round(float(x), digits)


def _span(x, digits=2) -> dict:
    lo, hi = np.quantile(x, [0.05, 0.95])
    return {"mean": _r(np.mean(x), digits), "p5": _r(lo, digits), "p95": _r(hi, digits)}


def _index(panel: Panel, setup: Setup, n: int) -> np.ndarray:
    """Equal-weight index of the n most traded coins, rebalanced weekly, no costs."""
    ok = setup.sch.idx[:, :n] >= 0
    sub = type(setup.sch)(setup.sch.signal, setup.sch.trade, setup.sch.idx[:, :n], setup.sch.volshock[:, :n])
    w = (ok / np.maximum(ok.sum(axis=1, keepdims=True), 1))[None]
    return hold(panel.ret, sub, setup.links[n], w, 0.0, 0.0)[0][0]


def _hedged(r: np.ndarray, market: np.ndarray) -> dict:
    """What is left of a return series after removing its full-window market beta."""
    beta = np.cov(r, market)[0, 1] / market.var(ddof=1)
    rest = r - beta * market
    return {
        "beta": _r(beta),
        "sharpe_before": _r(stats.sharpe(r)),
        "sharpe_after": _r(stats.sharpe(rest)),
        "annual_alpha": _r(rest.mean() * stats.YEAR),
    }


def _risk(r: np.ndarray) -> dict:
    nav = np.concatenate([[1.0], np.cumprod(1 + r)])
    peak = np.maximum.accumulate(nav)
    longest = run = 0
    for under in nav < peak:
        run = run + 1 if under else 0
        longest = max(longest, run)
    return {
        "max_drawdown": _r((nav / peak - 1).min()),
        "longest_days_below_peak": int(longest),
        "worst_day": _r(r.min()),
        "growth_of_1": _r(nav[-1], 2),
    }


def run(panel_path: Path) -> dict:
    study = json.loads((ROOT / "results/study.json").read_text(encoding="utf-8"))
    panel = load(panel_path)
    names = [t.name for t in TRIALS]
    chosen, casual = names.index(study["selected"]["trial"]), names.index(study["waterfall"][0]["trial"])
    trial = TRIALS[chosen]
    is_setup, oos_setup = _setup(panel, *IS, cfg.LAG_DAYS), _setup(panel, *OOS, cfg.LAG_DAYS)
    windows = {"in_sample": is_setup, "holdout": oos_setup}
    net = (cfg.COST_BPS, cfg.SHORT_RATE)

    def sr(setup, i, cost=0.0, short=0.0, p=panel, leg=0):
        return _r(stats.sharpe(run_one(p.ret, setup, TRIALS[i], cost, short, leg)))

    # The same strategy through every step, for both strategies named in the headline.
    alive = panel.select(panel.survivor)
    alive0, all0 = _setup(alive, *IS, 0), _setup(panel, *IS, 0)
    fixed = {
        names[i]: {
            "casual": sr(alive0, i, p=alive),
            "add_delisted": sr(all0, i),
            "lag": sr(is_setup, i),
            "costs": sr(is_setup, i, *net),
            "holdout_before_costs": sr(oos_setup, i),
            "holdout": sr(oos_setup, i, *net),
        }
        for i in (casual, chosen)
    }

    moved = stats.sharpe(run_all(panel.ret, all0, 0.0, 0.0)[0]) - stats.sharpe(
        run_all(alive.ret, alive0, 0.0, 0.0)[0]
    )

    # Coin-flip worlds over both windows.
    small, setups, offset = trim(panel.ret, is_setup, oos_setup)
    args = (small, setups, offset, len(panel.ret), np.array(study["null"]["best"]))
    jobs = [(s, e, s < CONTROL_RUNS) for e in EDGES for s in range(NULL_RUNS if e == 0 else CONTROL_RUNS)]
    got = pool_map(_world, jobs, _init, args)
    edge_of = np.array([j[1] for j in jobs])
    is_w, oos_w, gross_w = (np.array([g[k] for g in got]) for k in range(3))
    null_is, null_oos = is_w[edge_of == 0], oos_w[edge_of == 0]
    winner = null_is.argmax(axis=1)
    own_mean = null_is.mean(axis=0)
    luck = float((null_is.max(axis=1) - own_mean[winner]).mean())
    rhos = np.array([spearmanr(a, b)[0] for a, b in zip(null_is, null_oos, strict=True)])
    gauntlet = []
    for e in EDGES:
        rows = np.array([g[3] for g, j in zip(got, jobs, strict=True) if j[1] == e and j[2]])
        gauntlet.append(
            {
                "edge_bps_per_day": _r(e * 1e4, 1),
                "sharpe_before_costs": _r(gross_w[edge_of == e].mean(), 2),
                "sharpe_after_costs": _r(is_w[edge_of == e][:, PLANTED].mean(), 2),
                "pass_rates": dict(zip(("null", "dsr", "pbo", "cost", "holdout"), map(_r, rows.mean(0)), strict=True)),
                "all_five": _r(rows.all(axis=1).mean()),
                "all_but_dsr": _r(np.delete(rows, 1, axis=1).all(axis=1).mean()),
            }
        )

    is_all, _ = run_all(panel.ret, is_setup, *net)
    is_sr = stats.sharpe(is_all)
    free_sr = stats.sharpe(run_all(panel.ret, is_setup, 0.0, 0.0)[0])
    not_rev = np.array([t.signal != "rev" for t in TRIALS])
    noise = float(null_is.std(axis=1, ddof=1).mean())
    shaped = noise * (is_sr - is_sr.mean()) / is_sr.std(ddof=1)
    dsr = {
        "registered": _r(study["checks"][1]["value"]),
        "spread": _r(is_sr.std(ddof=1)),
        "spread_without_costs": _r(free_sr.std(ddof=1)),
        "spread_without_reversal_trials": _r(is_sr[not_rev].std(ddof=1)),
        "spread_in_null_worlds": _r(noise),
        "with_null_spread": _r(stats.deflated_sharpe(is_all[chosen], shaped, len(TRIALS))),
    }

    ties = np.array(pool_map(_ties, [(s, chosen) for s in range(TIE_RUNS)], _init, args))
    tie_out = {
        "in_sample_sharpe": _span(ties[:, 0]),
        "holdout_sharpe": _span(ties[:, 1]),
        "pbo": _span(ties[:, 2], 3),
        "pbo_pass_rate": _r((ties[:, 2] < 0.20).mean()),
        "dsr_max": _r(ties[:, 3].max(), 2),
    }

    weekday = {}
    for d, label in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")):
        pair = [Setup.of(schedule(panel, *w, cfg.LAG_DAYS, MAX_N, weekday=d)) for w in (IS, OOS)]
        weekday[label] = [sr(s, chosen, *net) for s in pair]

    btc = panel.ret[:, list(panel.names).index("BTCUSDT")]
    exposure, risk, legs = {}, {}, {}
    for label, setup in windows.items():
        r = run_one(panel.ret, setup, trial, *net)
        top60 = _index(panel, setup, MAX_N)
        exposure[label] = {
            "own_universe_30": _hedged(r, _index(panel, setup, trial.top_n)),
            "top_60": _hedged(r, top60),
            "btc": _hedged(r, btc[setup.days]),
            "index_60_sharpe": _r(stats.sharpe(top60)),
        }
        risk[label] = _risk(r)
        legs[label] = {
            side: _hedged(run_one(panel.ret, setup, trial, *net, leg), top60)
            for side, leg in (("long", 1), ("short", -1))
        }

    ust = load(panel_path, keep=frozenset({"UST"}))
    ust_sr = stats.sharpe(run_all(ust.ret, _setup(ust, *IS, cfg.LAG_DAYS), *net)[0])
    ranked = sorted(study["trials"], key=lambda t: -t["is"])[:6]
    oos_r = run_one(panel.ret, oos_setup, trial, *net)
    se = (stats.YEAR / len(oos_r)) ** 0.5
    true = (round(is_sr[chosen] - luck, 2), 0.5, 1.0, round(float(is_sr[chosen]), 2), 2.0)
    out = {
        "note": "Chosen after seeing the result. Not part of the verdict.",
        "same_strategy_through_the_steps": fixed,
        "sharpe_change_from_adding_delisted": {
            "min": _r(moved.min()), "median": _r(np.median(moved)), "max": _r(moved.max())
        },
        "selection": {
            "registered_deduction": _r(study["null"]["inflation"]),
            "luck_only": _r(luck),
            "sharpe_after_luck_only": _r(is_sr[chosen] - luck),
        },
        "full_gauntlet_on_planted_edges": gauntlet,
        "deflated_sharpe": dsr,
        "pbo_by_blocks": {str(b): _r(stats.pbo(is_all, b)[0]) for b in (8, 10, 12, 14, 16)},
        "random_tie_breaks": tie_out,
        "signal_weekday_is_and_holdout": weekday,
        "market_exposure": exposure,
        "legs_against_top_60": legs,
        "risk": risk,
        "holdout_standard_error": _r(se),
        "holdout_interval_if_days_independent": [_r(stats.sharpe(oos_r) + s * 1.96 * se, 2) for s in (-1, 1)],
        "chance_holdout_check_passes_if_true_sharpe_is": {str(t): _r(norm.cdf(t / se - 1.96), 2) for t in true},
        "rank_correlation": {
            "observed": _r(study["rank_correlation_is_oos"]),
            "null_mean": _r(rhos.mean()),
            "share_of_null_worlds_at_least_as_high": _r((rhos >= study["rank_correlation_is_oos"]).mean()),
        },
        "top_six_in_sample_and_their_holdout": [[t["name"], t["is"], t["oos"]] for t in ranked],
        "with_ust_in_the_universe": {"selected_trial_is_sharpe": _r(ust_sr[chosen]), "winner": names[int(ust_sr.argmax())]},
        "best_trial_in_holdout": max(study["trials"], key=lambda t: t["oos"]),
    }  # fmt: skip
    (ROOT / "results/posthoc.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
    return out
