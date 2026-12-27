"""Every choice fixed in PREREGISTRATION.md. Editing this file invalidates the stored results."""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass
from itertools import product

IS_START, IS_END = dt.date(2020, 1, 1), dt.date(2023, 12, 31)
OOS_START, OOS_END = dt.date(2024, 1, 1), dt.date(2026, 12, 26)

MIN_HISTORY = 90
VOLUME_WINDOW = 30
VOL_WINDOW = 28
HOLD_DAYS = 7
SIGNAL_WEEKDAY = 6  # Sunday
LAG_DAYS = 1
COST_BPS = 20.0
SHORT_RATE = 0.10
MIN_NAMES = 10

NULL_WORLDS = 1_000
RETURN_CLIP = 0.95
CSCV_BLOCKS = 16
BOOTSTRAP_REPS = 10_000
BOOTSTRAP_BLOCK = 21

SIGNALS: tuple[tuple[str, int], ...] = (
    ("mom", 7), ("mom", 14), ("mom", 28), ("mom", 56), ("mom", 84),
    ("momskip", 28), ("momskip", 56), ("momskip", 84),
    ("rev", 1), ("rev", 3),
    ("lowvol", 28), ("lowvol", 84),
    ("lowmax", 28),
    ("volshock", 7),
    ("high", 28), ("high", 84),
)  # fmt: skip


@dataclass(frozen=True)
class Trial:
    signal: str
    lookback: int
    top_n: int
    quantile: float
    weighting: str

    @property
    def name(self) -> str:
        return f"{self.signal}{self.lookback}-n{self.top_n}-q{int(self.quantile * 100)}-{self.weighting}"


TRIALS: tuple[Trial, ...] = tuple(
    Trial(s, lb, n, q, w)
    for (s, lb), n, q, w in product(SIGNALS, (30, 60), (0.20, 0.33), ("eq", "iv"))
)

STABLE_OR_FIAT = frozenset(
    ["AEUR", "AUD", "BFUSD", "BKRW", "BUSD", "DAI", "EUR", "EURI", "FDUSD", "GBP", "KGST", "PAX", "RLUSD", "RWUSD", "SUSD", "TUSD", "U", "USD1", "USDC", "USDE", "USDP", "USDS", "USDSB", "USDSOLD", "UST", "USTC", "XUSD", "BIDR", "BRL", "TRY", "RUB", "UAH", "NGN", "IDRT", "BVND"]
)
METAL_OR_WRAPPED = frozenset(["PAXG", "XAUT", "WBTC", "WBETH", "BETH", "BNSOL"])
LEVERAGED = frozenset(
    ["BULL", "BEAR"]
    + [f"{c}{s}" for c in ("BNB", "EOS", "ETH", "XRP") for s in ("BULL", "BEAR")]
    + [
        f"{c}{s}"
        for c in ["1INCH", "AAVE", "ADA", "BCH", "BNB", "BTC", "DOT", "EOS", "ETH", "FIL", "LINK", "LTC", "SUSHI", "SXP", "TRX", "UNI", "XLM", "XRP", "XTZ", "YFI"]
        for s in ("UP", "DOWN")
    ]
)
TOKENIZED_EQUITY_SUFFIX, TOKENIZED_EQUITY_FROM = "B", dt.date(2026, 6, 1)
