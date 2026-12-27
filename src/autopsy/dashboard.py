"""Fill dashboard/template.html, and draw the README chart, from the result files."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from .study import ROOT

USED = ("waterfall", "checks", "trials", "curves", "selected", "cost_curve", "null")


BURST_WEEKS = 26


def burst(curve: list[float]) -> float:
    """Share of the in-sample log growth earned in its best stretch of BURST_WEEKS weeks."""
    log = np.concatenate([[0.0], np.log(curve)])
    return float((log[BURST_WEEKS:] - log[:-BURST_WEEKS]).max() / log[-1])


def waterfall_svg(steps: list[dict]) -> str:
    top = max(s["sharpe"] for s in steps)
    rows = []
    for i, s in enumerate(steps):
        y, w = 58 + 40 * i, 420 * max(0.0, s["sharpe"]) / top
        color = "#4f9cf0" if i < 4 else "#e8704a"
        rows.append(
            f'<text x="24" y="{y + 16}">{s["step"]}</text>'
            f'<rect x="250" y="{y}" width="{w:.0f}" height="22" rx="3" fill="{color}"/>'
            f'<text x="{260 + w:.0f}" y="{y + 16}" font-weight="700">{s["sharpe"]:.2f}</text>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 740 310" font-family="system-ui,sans-serif" '
        'font-size="15" fill="#f3f0e7"><rect width="740" height="310" rx="6" fill="#141513"/>'
        '<text x="24" y="34" font-size="18" font-weight="700">Sharpe ratio of the best of 128, then of the final pick'
        f"</text>{''.join(rows)}</svg>\n"
    )


def _minus(x: float) -> str:
    return f"{x:.2f}".replace("-", "\u2212")


def build() -> Path:
    s = json.loads((ROOT / "results/study.json").read_text(encoding="utf-8"))
    p = json.loads((ROOT / "results/posthoc.json").read_text(encoding="utf-8"))
    e = json.loads((ROOT / "results/enginecheck.json").read_text(encoding="utf-8"))
    exposure, clip = p["market_exposure"]["holdout"], {r["leverage"]: r for r in e["stop_loss_shortcut"]}
    blocks = [v for k, v in p["pbo_by_blocks"].items() if k != "16"]
    days = [v[1] for v in p["signal_weekday_is_and_holdout"].values()]
    power = p["chance_holdout_check_passes_if_true_sharpe_is"]
    is_sharpe = f"{s['selected']['is_sharpe']:.2f}"
    page_data = {k: s[k] for k in USED}
    page_data["curves"] = {k: v for k, v in s["curves"].items() if k != "dead_share"}
    page_data["gauntlet"] = p["full_gauntlet_on_planted_edges"][:5]
    page_data["hedge"] = [
        ["As traded", s["selected"]["oos_sharpe"], "b"],
        ["Hedged with BTC", exposure["btc"]["sharpe_after"], "a"],
        ["Hedged, own 30 coins", exposure["own_universe_30"]["sharpe_after"], "a"],
        ["Hedged, top 60 coins", exposure["top_60"]["sharpe_after"], "a"],
    ]
    page_data["clip"] = [
        *[[f"Daily clip, {k}x", clip[k]["daily_clip"]["mean"], "b"] for k in (1, 3, 6)],
        ["Intraday stop, 6x", clip[6]["intraday_stop"]["mean"], "a"],
        ["No stop, 6x", clip[6]["no_stop"]["mean"], "a"],
    ]
    fields = {
        "casual": f"{s['waterfall'][0]['sharpe']:.2f}",
        "holdout": f"{s['selected']['oos_sharpe']:.2f}",
        "trials": str(len(s["trials"])),
        "tickers": str(s["panel"]["tickers"]),
        "dead": str(s["panel"]["dead_tickers"]),
        "lo": _minus(s["selected"]["oos_ci95"][0]),
        "hi": _minus(s["selected"]["oos_ci95"][1]),
        "casual_oos": f"{p['same_strategy_through_the_steps'][s['waterfall'][0]['trial']]['holdout']:.2f}",
        "dd_is": f"{-p['risk']['in_sample']['max_drawdown']:.0%}",
        "dd_oos": f"{-p['risk']['holdout']['max_drawdown']:.0%}",
        "null_mean": _minus(s["null"]["mean_single"]),
        "infl": f"{s['null']['inflation']:.2f}",
        "rho_null": f"{p['rank_correlation']['share_of_null_worlds_at_least_as_high']:.0%}",
        "beta": _minus(exposure["top_60"]["beta"]),
        "clip6": f"{clip[6]['daily_clip']['mean']:.1f}",
        "own": f"{abs(e['own_engine']['mean']):.2f}",
        "pbo_tie": f"{p['random_tie_breaks']['pbo']['mean']:.2f}",
        "pbo_pass": f"{p['random_tie_breaks']['pbo_pass_rate']:.0%}",
        "pbo_lo": f"{min(blocks):.2f}",
        "pbo_hi": f"{max(blocks):.2f}",
        "wd_lo": _minus(min(days)),
        "wd_hi": _minus(max(days)),
        "luck": f"{np.mean(s['null']['best']):.2f}",
        "worlds": f"{s['null']['worlds']:,}",
        "rho": f"{s['rank_correlation_is_oos']:.2f}",
        "pos": f"{s['oos_positive_share']:.0%}",
        "surv": f"{100 * (s['survivorship']['annual_survivors'] - s['survivorship']['annual_all']):.1f}",
        "is": is_sharpe,
        "cost_cut": f"{1 - s['cost_curve'][4]['sharpe'] / s['cost_curve'][0]['sharpe']:.0%}",
        "burst_x": f"{burst(s['curves']['is']):.0%}",
        "burst_m": str(round(BURST_WEEKS / 52 * 12)),
        "pow_hi": f"{power[str(float(is_sharpe))]:.0%}",
        "pbo": f"{s['checks'][2]['value']:.3f}",
        "dsr_alt": f"{p['deflated_sharpe']['with_null_spread']:.2f}",
        "best_oos": f"{p['best_trial_in_holdout']['oos']:.2f}",
        "bars": f"{s['data']['bars']:,}",
        "d0": s["data"]["first_day"],
        "d1": s["data"]["last_day"],
        "hash": s["data"]["sha256"][:12],
        "json": json.dumps(page_data, separators=(",", ":")).replace("</", "<\\/"),
    }
    (ROOT / "results/waterfall.svg").write_text(
        waterfall_svg(s["waterfall"]), encoding="utf-8", newline="\n"
    )
    template = (ROOT / "dashboard/template.html").read_text(encoding="utf-8")
    page = re.sub(r"\{\{(\w+)\}\}", lambda m: fields[m.group(1)], template)
    out = ROOT / "docs/index.html"
    out.write_text(page, encoding="utf-8", newline="\n")
    return out
