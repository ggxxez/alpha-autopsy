# Pre-registration

Written and hashed **before any strategy return was computed**. `results/study.json` stores the SHA-256
of this file and of `src/autopsy/config.py`; a test fails if either changes without the study being re-run.

**What this can and cannot promise.** The prices are historical and the signal families come from
published work, so this is not blind. What it does fix in advance is the list of trials, the costs, the
split date and the pass marks, so none of them could be chosen after seeing the answer.

**Seen before freezing:** listing dates, gaps in the data, one-day price jumps, volatility and BTC
correlation of each pair. They were used only to write the exclusion rules below. No signal or portfolio
was evaluated.

## Question

A weekly long/short crypto strategy looks excellent in a casual backtest. How much of its Sharpe ratio
is left after each shortcut is removed, and does anything survive on data it was not chosen on?

## Data

- Daily close and quote volume for every `*/USDT` spot pair in Binance's public `exchangeInfo`,
  **including halted and delisted pairs**, 2017-08-17 to 2026-12-26 (UTC days).
- Excluded: fiat and stablecoins, metals, wrapped or staked duplicates, leveraged tokens, and tokenized
  equities (every base asset ending in `B` first listed on or after 2026-06-01).
- A missing day splits a ticker into two separate assets. This handles redenominations and reused tickers:
  `LUNAUSDT` before and after May 2022 are different coins.
- When a coin's bars stop, the position is closed at its last close and stays in cash until the next rebalance.

## Portfolio

- Universe at each signal date: 90+ consecutive bars, then the top `N` by 30-day median quote volume,
  using only data up to that date.
- Weekly. Signal at Sunday's close, trade at **Monday's** close, hold seven days without rebalancing.
- Dollar neutral: 50% long the top quantile, 50% short the bottom quantile.
- Costs: 20 bps of traded notional each way, plus 10% a year on short notional.

## Trials: 128, all reported

16 signals x `N` in {30, 60} x quantile in {20%, 33%} x {equal, inverse-volatility} weights.

| Family | Lookbacks (days) |
| --- | --- |
| Momentum | 7, 14, 28, 56, 84 |
| Momentum skipping the last 7 days | 28, 56, 84 |
| Short-term reversal | 1, 3 |
| Low volatility | 28, 84 |
| Low maximum daily return | 28 |
| Volume shock (7-day over 56-day mean volume) | n/a |
| Closeness to the high | 28, 84 |

## Split

- In-sample: 2020-01-01 to 2023-12-31. Selection uses only this window.
- Holdout: 2024-01-01 to 2026-12-26. Evaluated once, for the selected configuration.

## The autopsy

Each step re-selects the best of 128 by in-sample Sharpe, as a researcher in that position would.

1. Casual: only coins still trading today, no costs, trade at the signal close.
2. Add back delisted coins.
3. Trade one day after the signal.
4. Charge costs and short financing.
5. Subtract the average gain from picking the best of 128, measured in null worlds.
6. The holdout Sharpe of the step 4 selection.

The order affects how much each step is blamed for.

## Null worlds

Multiply each day's whole cross-section of returns (clipped to +/-95%) by one independent fair coin flip.
This keeps volatility clustering, cross-correlation, volumes and listing history, and makes the expected
gross profit of **every** strategy that uses only past data exactly zero. 1,000 worlds; the full
128-trial selection is repeated in each.

Positive control: plant a real momentum effect of known size in the same worlds and measure how often
the test finds it. A test that kills everything proves nothing.

## Verdict

The selected strategy **survives** only if all five hold:

1. Null-world p-value of the best-of-128 net Sharpe below 0.05.
2. Deflated Sharpe ratio above 0.95 (Bailey and Lopez de Prado 2014, 128 trials).
3. Probability of backtest overfitting below 0.20 (CSCV, 16 blocks).
4. Break-even cost at least twice the assumed 20 bps, in-sample.
5. Holdout net Sharpe with a 95% stationary-bootstrap lower bound above zero.

Reported without a pass mark: all 128 holdout Sharpes, the long and short legs separately, and the
in-sample versus holdout rank correlation across trials.

## Amendments after freezing

1. 2026-12-27, before any strategy return was computed: removed `FRAX` from the stablecoin list. The pair
   listed in January 2026 under that ticker is a volatile token (about 6% daily volatility), not the stablecoin.
