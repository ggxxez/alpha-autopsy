"""Run the pre-registered study once and write results/study.json."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from . import config as cfg
from . import nulls, stats
from .config import TRIALS
from .data import panel_hash
from .engine import Setup, hold, run_all, run_one
from .panel import Panel, load, schedule

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ("PREREGISTRATION.md", "src/autopsy/config.py")
COST_GRID = (0, 5, 10, 15, 20, 30, 40, 60, 80, 100)
PLANTED_EDGES = (0.0010, 0.0020, 0.0030)
CONTROL_WORLDS = 200
MAX_N = max(t.top_n for t in TRIALS)


def frozen_hashes() -> dict[str, str]:
    return {
        f: hashlib.sha256((ROOT / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for f in FROZEN
    }


def check_panel(path: Path) -> dict:
    """The manifest for this panel, after checking that it describes these bars."""
    manifest = json.loads(path.with_suffix(".manifest.json").read_text(encoding="utf-8"))
    z = np.load(path)
    if panel_hash(z["close"], z["qvol"], z["symbols"].tolist()) != manifest["sha256"]:
        raise SystemExit("data/panel.npz does not match its manifest; run `autopsy data` again")
    return manifest


def _setup(panel: Panel, start, end, lag: int) -> Setup:
    return Setup.of(schedule(panel, start, end, lag, MAX_N))


def _index(panel: Panel, setup: Setup) -> np.ndarray:
    """Equal-weight long-only universe, no costs."""
    ok = setup.sch.idx >= 0
    w = (ok / np.maximum(ok.sum(axis=1, keepdims=True), 1))[None]
    return hold(panel.ret, setup.sch, setup.links[MAX_N], w, 0.0, 0.0)[0][0]


def _weekly(r: np.ndarray) -> list[float]:
    return [round(float(x), 5) for x in np.cumprod(1 + r)[cfg.HOLD_DAYS - 1 :: cfg.HOLD_DAYS]]


def _dates(panel: Panel, setup: Setup) -> list[str]:
    return [panel.date(d + cfg.HOLD_DAYS).isoformat() for d in setup.sch.trade]


def run(panel_path: Path) -> dict:
    t0 = time.time()
    manifest = check_panel(panel_path)
    panel = load(panel_path)
    IS, OOS = (cfg.IS_START, cfg.IS_END), (cfg.OOS_START, cfg.OOS_END)
    alive_only = panel.select(panel.survivor)

    # Steps 1-4: remove one shortcut at a time, re-selecting the winner each time.
    honest = _setup(panel, *IS, cfg.LAG_DAYS)
    steps = [
        ("Casual backtest", alive_only, _setup(alive_only, *IS, 0), 0.0, 0.0),
        ("Add delisted coins", panel, _setup(panel, *IS, 0), 0.0, 0.0),
        ("Trade a day later", panel, honest, 0.0, 0.0),
        ("Pay costs", panel, honest, cfg.COST_BPS, cfg.SHORT_RATE),
    ]
    waterfall = []
    for label, p, setup, cost, short in steps:
        r, turn = run_all(p.ret, setup, cost, short)
        sr = stats.sharpe(r)
        best = int(sr.argmax())
        waterfall.append(
            {"step": label, "sharpe": float(sr[best]), "trial": TRIALS[best].name, "median": float(np.median(sr))}
        )
    chosen, is_all, is_sr = best, r, sr
    is_r = is_all[chosen]
    weekly_turnover = float(turn[chosen][1:].mean())

    # Step 5: what choosing the best of 128 is worth when nothing works.
    jobs = [(w, 0.0) for w in range(cfg.NULL_WORLDS)]
    jobs += [(w, edge) for edge in PLANTED_EDGES for w in range(CONTROL_WORLDS)]
    all_sr, all_gross = nulls.simulate(panel.ret, honest, jobs)
    edges = np.array([edge for _, edge in jobs])
    null_sr = all_sr[edges == 0]
    null_best = null_sr.max(axis=1)
    inflation = float(null_best.mean() - null_sr.mean())
    p_null = float((1 + (null_best >= is_sr[chosen]).sum()) / (1 + len(null_best)))
    waterfall.append(
        {"step": "Subtract luck of best-of-128", "sharpe": float(is_sr[chosen] - inflation), "trial": TRIALS[chosen].name}
    )

    # Step 6: the holdout.
    oos = _setup(panel, *OOS, cfg.LAG_DAYS)
    oos_all, _ = run_all(panel.ret, oos, cfg.COST_BPS, cfg.SHORT_RATE)
    oos_sr, oos_r = stats.sharpe(oos_all), oos_all[chosen]
    boot = stats.bootstrap_sharpe(oos_r, cfg.BOOTSTRAP_REPS, cfg.BOOTSTRAP_BLOCK, seed=nulls.SEED)
    lo, hi = (float(x) for x in np.quantile(boot, [0.025, 0.975]))
    waterfall.append({"step": "Holdout 2024-26", "sharpe": float(oos_sr[chosen]), "trial": TRIALS[chosen].name})

    # Positive control.
    threshold = float(np.quantile(null_best, 0.95))
    control = []
    for edge in PLANTED_EDGES:
        planted_sr, gross = all_sr[edges == edge], all_gross[edges == edge]
        control.append(
            {
                "edge_bps_per_day": edge * 1e4,
                "true_gross_sharpe": float(gross.mean()),
                "true_net_sharpe": float(planted_sr[:, nulls.PLANTED].mean()),
                "detected": float((planted_sr.max(axis=1) >= threshold).mean()),
            }
        )

    # Costs.
    curve = [
        {"bps": c, "sharpe": float(stats.sharpe(x)), "annual_return": float(x.mean() * stats.YEAR)}
        for c in COST_GRID
        for x in [run_one(panel.ret, honest, TRIALS[chosen], c, cfg.SHORT_RATE)]
    ]
    means = [c["annual_return"] for c in curve]
    if means[0] <= 0:
        breakeven = 0.0
    elif means[-1] > 0:
        breakeven = float(COST_GRID[-1])
    else:
        breakeven = float(np.interp(0, means[::-1], COST_GRID[::-1]))

    pbo, logits = stats.pbo(is_all, cfg.CSCV_BLOCKS)
    dsr = stats.deflated_sharpe(is_r, is_sr, len(TRIALS))
    rho, _ = spearmanr(is_sr, oos_sr)

    checks = [
        ("Null-world p-value", p_null, "< 0.05", p_null < 0.05),
        ("Deflated Sharpe ratio", dsr, "> 0.95", dsr > 0.95),
        ("Probability of overfitting", pbo, "< 0.20", pbo < 0.20),
        ("Break-even cost (bps)", breakeven, ">= 40", breakeven >= 2 * cfg.COST_BPS),
        ("Holdout Sharpe, 95% lower bound", lo, "> 0", lo > 0),
    ]
    full_all = _setup(panel, cfg.IS_START, cfg.OOS_END, cfg.LAG_DAYS)
    full_surv = _setup(alive_only, cfg.IS_START, cfg.OOS_END, cfg.LAG_DAYS)
    idx_all, idx_surv = _index(panel, full_all), _index(alive_only, full_surv)
    years = len(idx_all) / stats.YEAR
    tickers = {str(n).split("#")[0] for n in panel.names}
    legs = {}
    for label, setup in (("in_sample", honest), ("holdout", oos)):
        legs[label] = {
            side: float(stats.sharpe(run_one(panel.ret, setup, TRIALS[chosen], cfg.COST_BPS, cfg.SHORT_RATE, leg)))
            for side, leg in (("long", 1), ("short", -1))
        }
    first_uni = [int((s >= 0).sum()) for s in honest.sch.idx[[0, -1]]]
    dead_share = [
        round(float((~panel.survivor[row[row >= 0]]).mean()), 4) for row in full_all.sch.idx
    ]
    out = {
        "frozen": frozen_hashes(),
        "data": manifest,
        "panel": {
            "assets": int(panel.ret.shape[1]),
            "survivors": int(panel.survivor.sum()),
            "dead": int((~panel.survivor).sum()),
            "tickers": len(tickers),
            "dead_tickers": len(tickers) - int(panel.survivor.sum()),
            "ever_in_universe": int(np.unique(full_all.sch.idx[full_all.sch.idx >= 0]).size),
            "universe_first_last": first_uni,
        },
        "selected": {
            "trial": TRIALS[chosen].name,
            "is_sharpe": float(is_sr[chosen]),
            "oos_sharpe": float(oos_sr[chosen]),
            "oos_ci95": [lo, hi],
            "is_annual_return": float(is_r.mean() * stats.YEAR),
            "oos_annual_return": float(oos_r.mean() * stats.YEAR),
            "weekly_turnover": weekly_turnover,
            "legs": legs,
        },
        "waterfall": waterfall,
        "checks": [{"name": n, "value": float(v), "rule": r, "pass": bool(p)} for n, v, r, p in checks],
        "survived": bool(all(c[3] for c in checks)),
        "null": {
            "worlds": len(null_best),
            "best": [round(float(x), 4) for x in np.sort(null_best)],
            "mean_single": float(null_sr.mean()),
            "inflation": inflation,
            "threshold95": threshold,
        },
        "control": control,
        "cost_curve": curve,
        "pbo_logits_hist": np.histogram(logits, bins=np.linspace(-5, 5, 41))[0].tolist(),
        "rank_correlation_is_oos": float(rho),
        "oos_positive_share": float((oos_sr > 0).mean()),
        "trials": [
            {"name": t.name, "signal": t.signal, "lookback": t.lookback, "n": t.top_n, "q": t.quantile,
             "w": t.weighting, "is": round(float(a), 4), "oos": round(float(b), 4)}
            for t, a, b in zip(TRIALS, is_sr, oos_sr)
        ],
        "curves": {
            "is_dates": _dates(panel, honest), "is": _weekly(is_r),
            "oos_dates": _dates(panel, oos), "oos": _weekly(oos_r),
            "index_dates": _dates(panel, full_all),
            "index_all": _weekly(idx_all), "index_survivors": _weekly(idx_surv),
            "dead_share": dead_share,
        },
        "survivorship": {
            "annual_all": float(np.prod(1 + idx_all) ** (1 / years) - 1),
            "annual_survivors": float(np.prod(1 + idx_surv) ** (1 / years) - 1),
        },
        "seconds": round(time.time() - t0, 1),
    }  # fmt: skip
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/study.json").write_text(
        json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    return out
