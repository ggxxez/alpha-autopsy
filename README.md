# Alpha autopsy

The best of 128 weekly long/short crypto strategies shows a Sharpe ratio of **2.04** in a casual backtest.
With delisted coins, a one-day delay and trading costs included, a close variant wins instead, at 1.35. On
three years of data it was not chosen on, that variant earned **0.42** after costs, with a 95% interval of
-0.51 to 1.44. The 2.04 strategy itself earned 0.02 there. This repository measures where the rest went.

![Sharpe ratio after each step](results/waterfall.svg)

Bars 1 to 4 each pick the best of 128 again. Bars 5 and 6 follow the fourth pick. Costs are charged from
bar 4 on.

**Verdict: dead.** It failed three of the five checks written down in
[PREREGISTRATION.md](PREREGISTRATION.md) before any strategy return was computed.

| Check | Result | Needed | |
| --- | --- | --- | --- |
| Null-world p-value, best of 128 | 0.009 | < 0.05 | pass |
| Deflated Sharpe ratio | 0.18 | > 0.95 | fail |
| Probability of backtest overfitting | 0.202 | < 0.20 | fail |
| Break-even cost | 99 bps | >= 40 bps | pass |
| Holdout Sharpe, 95% lower bound | -0.51 | > 0 | fail |

"Dead" means it missed the bar. It does not mean the edge is zero.

![Dashboard](docs/dashboard.png)

The interactive version is one file, [docs/index.html](docs/index.html). It needs no server and loads only its fonts
from Google.

## What I found

- **Picking the winner was the biggest illusion.** Choosing the best of 128 adds about 1.0 of Sharpe even in
  worlds where no strategy can work. That deduction takes 1.35 down to 0.32. It is the harshest reading: it
  assumes none of the 128 has any edge, and about 0.1 of it is cost differences between trials, not luck.
- **Dollar neutral was not market neutral.** In the holdout the strategy had a beta of -0.26 to an equal-weight
  index of the 60 most traded coins, and that index fell. Hedged against it, the 0.42 becomes 0.09. Hedged
  against its own 30-coin universe it is 0.26, and against BTC 0.55.
- **Leaving out dead coins flatters a long-only index.** From 2020 to 2026, before costs, an equal-weight index of
  the 60 most traded coins loses 11.9% a year with delisted coins and 1.4% without them. The long/short strategies
  show no consistent direction: adding dead coins moves the 128 in-sample Sharpe ratios by between -0.59 and
  +0.81, with a median of +0.06.
- **One good half-year.** 73% of the in-sample log growth came from November 2020 to May 2021.
- **My own bar was too strict.** I planted real momentum in the null worlds and ran all five checks. Together
  they passed in 0 of 100 worlds at a true Sharpe of 2.95 after costs and 1 of 100 at 5.36, because the deflated
  Sharpe hurdle rises when a broad effect spreads the 128 results apart. The other four checks together passed 81% of the
  time at 1.76. This strategy still fails two of those four.

## The same test catches a broken backtester

In a market made of coin flips every rule should score zero. If one does not, the backtester is wrong. I tried a
tempting shortcut: imitating a stop-loss and a profit target by clipping each day's close-to-close profit at -1 and
+2 daily volatilities of the asset. The levels do not grow with leverage, so a levered position hits them on most days.

| Trend rule on a coin-flip market, 2,000 worlds | 1x | 3x leverage | 6x leverage |
| --- | --- | --- | --- |
| No stop | 0.00 | 0.00 | 0.00 |
| Stop and target by clipping daily profit | **1.64** | **3.43** | **4.11** |
| Same stop and target, traded on intraday prices | -0.01 | -0.02 | -0.01 |

Clipping sees only the close. A day that hit the stop and then recovered is booked at its close instead of at the
stop, which helps. A day that hit the target and fell back is booked below the target, which hurts. The stop is nearer
than the target, so the first error is larger and noise turns into profit. With equal distances the two cancel.

This project's engine, run before costs on 800 coin-flip versions of the real crypto history, averages -0.003 with a
standard error of 0.009 across the 128 strategies.
[`lean/NullWorld.lean`](lean/NullWorld.lean) proves both sides: strategies that use only the past earn zero
on average, and clipping does not.

## Why the numbers can be checked

- **Delisted coins are included.** The data covers all 803 USDT pairs in Binance's public listing. After removing
  stablecoins, metals, wrapped and leveraged tokens and tokenized equities, 589 remain, 199 of them halted or
  delisted. `LUNAUSDT` before and after May 2022 is two assets, not one coin that rose 177,000x.
- **Two engines.** A vectorized backtester and a slow, literal one with a cash ledger agree to 1e-12 on all 128
  trials of a synthetic market, and on every backtested figure in the headline on the real data.
- **No lookahead.** Tests scramble all prices and volumes after a signal date and require the universe, the
  signals and the weights up to that date to stay bit-identical.
- **Zero average profit is proved.** The Lean theorem covers profit before costs, averaged over all coin-flip
  paths. Sharpe ratios, costs and the best of 128 are measured by simulation, not proved.

## What the result depends on

Everything here was computed after seeing the result, in [`results/posthoc.json`](results/posthoc.json). So were the
hedged figures, the split of the luck deduction, the half-year share and the test of all five checks above. None of
them affects the verdict.

- **A short holdout.** If the true Sharpe were 1.35, the holdout check would pass only about 64% of the time.
  Treating days as independent widens the interval to -0.72 to 1.56.
- **How ties are broken.** Coins often tie exactly at their 28-day high. When more tie than the strategy buys, in 26
  of 207 in-sample weeks, the code takes the less liquid ones, which the plan did not say. With random tie-breaks the
  overfitting check averages 0.15 and passes 97% of the time. The deflated Sharpe ratio and the holdout still fail.
- **The block count.** The overfitting check uses 16 blocks, as planned, which is the kindest of the counts tried.
  With 8, 10, 12 or 14 blocks and the original ranking it gives 0.33, 0.23, 0.38 and 0.21, and fails each time.
- **The short side.** After costs, the long leg alone scored 1.20 in-sample and -0.16 in the holdout. The short leg
  scored -0.10 and 0.38, so the holdout profit rests on the side with the least certain costs.
- **The day of the week.** Signals are taken on Sunday, as planned. Across all seven days the same strategy scores
  0.98 to 1.35 in-sample and -0.19 to 1.10 in the holdout.
- **The exclusion list.** UST is excluded as a stablecoin. Left in, the strategy would have held it into its
  collapse and scored 1.09 in-sample.
- **A thin win.** The runner-up was 0.03 behind in-sample and earned 0.02 in the holdout.
- **Simple costs.** A flat 20 bps and 10% a year on shorts, with no market impact and no borrow data. Smaller coins
  were probably hard or impossible to short, so the short side is optimistic.
- **Risk.** The largest drawdown was 29% in-sample and 36% in the holdout.
- **One listing.** Pairs that Binance removed from its public listing entirely would be missing.

Low-volatility strategies did best in the holdout, up to 1.90. They were not selected, so testing them needs new data.

## Clarifications made after the study

The plan is left as it was, including its slips.

- Nothing in this repository proves when the plan was written. The stored hashes show which plan the results
  belong to, and a test fails if the plan or `src/autopsy/config.py` changes without the study being re-run.
- The plan says the holdout is evaluated once, for the selected strategy, and also promises all 128 holdout
  figures. Only the selected one counts toward the verdict.
- An adversarial review before publication found several overstated claims in the first draft of this page, among
  them a headline that joined two different strategies. No backtest result changed.

## Run it

```sh
uv sync
uv run autopsy data          # about 40 s, public endpoint, no key
uv run autopsy study         # about 40 s on 12 cores
uv run autopsy posthoc       # about 70 s
uv run autopsy enginecheck   # about 30 s
uv run autopsy dashboard     # writes docs/index.html
uv run pytest -n auto        # also checks the headline on the real data, once downloaded
cd lean && lake exe cache get && lake build
```

A fresh download matches the stored data hash unless Binance removes a pair or revises an old bar.

## Data licence

The MIT license covers the code. `results/`, `docs/` and `data/panel.manifest.json` are derived from market data
provided by Binance and are shared for non-commercial research under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Raw prices are not redistributed: `autopsy
data` downloads them from Binance under its own terms. This project is not affiliated with or endorsed by Binance.

## References

Tests: Bailey and Lopez de Prado, *The Deflated Sharpe Ratio* (2014). Bailey, Borwein, Lopez de Prado and Zhu,
*The Probability of Backtest Overfitting* (2017). Politis and Romano, *The Stationary Bootstrap* (1994).

Signals: Jegadeesh and Titman 1993 (momentum). Jegadeesh 1990 (reversal). George and Hwang 2004 (closeness to the
high). Ang, Hodrick, Xing and Zhang 2006 (volatility). Bali, Cakici and Whitelaw 2011 (maximum return). Gervais,
Kaniel and Mingelgrin 2001 (volume). Liu, Tsyvinski and Wu 2022 (crypto factors).

## Credits

Joint work of MELBKIMT and Claude (Anthropic). Research code, not investment advice.
