"""The stored results must match the frozen plan, the pass marks, the real data and the README."""
import json

import numpy as np
import pytest

from autopsy import config as cfg
from autopsy import stats
from autopsy.config import TRIALS
from autopsy.panel import load
from autopsy.reference import backtest
from autopsy.study import ROOT, check_panel, frozen_hashes


def read(name):
    return json.loads((ROOT / "results" / name).read_text(encoding="utf-8"))


STUDY, POSTHOC, ENGINE = read("study.json"), read("posthoc.json"), read("enginecheck.json")
PANEL = ROOT / "data/panel.npz"


def test_results_belong_to_the_frozen_plan():
    assert STUDY["frozen"] == frozen_hashes()


def test_verdict_uses_the_registered_pass_marks():
    p, dsr, pbo, cost, low = (c["value"] for c in STUDY["checks"])
    want = [p < 0.05, dsr > 0.95, pbo < 0.20, cost >= 40, low > 0]
    assert [c["pass"] for c in STUDY["checks"]] == want
    assert STUDY["survived"] == all(want)


def test_readme_quotes_the_results():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    steps = [s["sharpe"] for s in STUDY["waterfall"]]
    casual = POSTHOC["same_strategy_through_the_steps"][STUDY["waterfall"][0]["trial"]]
    gauntlet = {g["edge_bps_per_day"]: g for g in POSTHOC["full_gauntlet_on_planted_edges"]}
    hedge = POSTHOC["market_exposure"]["holdout"]
    ties, days = POSTHOC["random_tie_breaks"], np.array(list(POSTHOC["signal_weekday_is_and_holdout"].values()))
    clip = [r["daily_clip"]["mean"] for r in ENGINE["stop_loss_shortcut"]]
    s, surv = STUDY["selected"], STUDY["survivorship"]
    legs, moved = s["legs"], POSTHOC["sharpe_change_from_adding_delisted"]
    lo, hi = s["oos_ci95"]
    quotes = [
        f"Sharpe ratio of **{steps[0]:.2f}**", f"at {steps[3]:.2f}. On", f"earned **{s['oos_sharpe']:.2f}** after",
        f"{lo:.2f} to {hi:.2f}. The {steps[0]:.2f} strategy itself earned {casual['holdout']:.2f}",
        f"{steps[3]:.2f} down to {steps[4]:.2f}",
        f"| {STUDY['checks'][0]['value']:.3f} |", f"| {STUDY['checks'][1]['value']:.2f} |",
        f"| {STUDY['checks'][2]['value']:.3f} |", f"| {STUDY['checks'][3]['value']:.0f} bps |",
        f"beta of {hedge['top_60']['beta']:.2f}", f"becomes {hedge['top_60']['sharpe_after']:.2f}",
        f"universe it is {hedge['own_universe_30']['sharpe_after']:.2f}, and against BTC {hedge['btc']['sharpe_after']:.2f}",
        f"loses {-surv['annual_all']:.1%} a year", f"and {-surv['annual_survivors']:.1%} without",
        f"0 of 100 worlds at a true Sharpe of {gauntlet[30.0]['sharpe_after_costs']:.2f}",
        f"1 of 100 at {gauntlet[50.0]['sharpe_after_costs']:.2f}",
        f"passed {gauntlet[20.0]['all_but_dsr']:.0%} of the\n  time at {gauntlet[20.0]['sharpe_after_costs']:.2f}",
        "| **" + "** | **".join(f"{x:.2f}" for x in clip) + "** |",
        f"averages {ENGINE['own_engine']['mean']:.3f} with a\nstandard error of {ENGINE['own_engine']['se']:.3f}",
        f"{STUDY['data']['symbols']} USDT pairs", f"{STUDY['panel']['tickers']} remain, {STUDY['panel']['dead_tickers']} of",
        f"check averages {ties['pbo']['mean']:.2f} and passes {ties['pbo_pass_rate']:.0%}",
        "gives " + "{:.2f}, {:.2f}, {:.2f} and {:.2f}, and fails".format(*list(POSTHOC["pbo_by_blocks"].values())[:4]),
        f"scored {legs['in_sample']['long']:.2f} in-sample and {legs['holdout']['long']:.2f} in the holdout",
        f"scored {legs['in_sample']['short']:.2f} and {legs['holdout']['short']:.2f}",
        f"between {moved['min']:.2f} and\n  {moved['max']:+.2f}, with a median of {moved['median']:+.2f}",
        f"{days[:, 0].min():.2f} to {days[:, 0].max():.2f} in-sample and {days[:, 1].min():.2f} to {days[:, 1].max():.2f}",
        f"scored {POSTHOC['with_ust_in_the_universe']['selected_trial_is_sharpe']:.2f} in-sample",
        f"{-POSTHOC['risk']['in_sample']['max_drawdown']:.0%} in-sample and {-POSTHOC['risk']['holdout']['max_drawdown']:.0%}",
        f"up to {POSTHOC['best_trial_in_holdout']['oos']:.2f}",
    ]  # fmt: skip
    assert gauntlet[30.0]["all_five"] == 0 and gauntlet[50.0]["all_five"] == 0.01
    missing = [q for q in quotes if q not in readme]
    assert not missing, missing


@pytest.mark.skipif(not PANEL.exists(), reason="run `autopsy data` first")
@pytest.mark.parametrize("step", ["Casual backtest", "Add delisted coins", "Trade a day later", "Pay costs", "Holdout"])
def test_literal_engine_reproduces_the_headline_on_real_data(step):
    check_panel(PANEL)
    panel = load(PANEL)
    if step == "Casual backtest":
        panel = panel.select(panel.survivor)
    row = next(s for s in STUDY["waterfall"] if s["step"].startswith(step))
    trial = next(t for t in TRIALS if t.name == row["trial"])
    start, end = (cfg.OOS_START, cfg.OOS_END) if step == "Holdout" else (cfg.IS_START, cfg.IS_END)
    lag = 0 if step in ("Casual backtest", "Add delisted coins") else 1
    cost, short = (cfg.COST_BPS, cfg.SHORT_RATE) if step in ("Pay costs", "Holdout") else (0.0, 0.0)
    got = stats.sharpe(np.array(backtest(panel, trial, start, end, lag, cost, short)))
    assert got == pytest.approx(row["sharpe"], abs=1e-9)
