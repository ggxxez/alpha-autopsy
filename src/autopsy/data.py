"""Download daily bars for every USDT spot pair in Binance's public listing, halted and delisted ones included.

Only the public market-data host is used; no key or account is needed.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import http.client
import json
import threading
import time
import urllib.parse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HOST = "data-api.binance.vision"
ROOT = "/api/v3/"
DAY_MS = 86_400_000
EPOCH = dt.date(1970, 1, 1)
FIRST_DAY = dt.date(2017, 8, 17)  # first USDT bar on Binance
WEIGHT_SOFT_CAP = 4_500  # the venue allows 6,000 a minute

_local = threading.local()
_resume_at = 0.0  # shared back-off: no thread sends before this time


def _get(path: str, tries: int = 6):
    """GET over one kept-alive connection per thread, backing off together near the rate limit."""
    global _resume_at
    for attempt in range(tries):
        time.sleep(max(0.0, _resume_at - time.time()))
        try:
            if getattr(_local, "conn", None) is None:
                _local.conn = http.client.HTTPSConnection(HOST, timeout=20)
            _local.conn.request("GET", ROOT + path, headers={"User-Agent": "python-http-client"})
            r = _local.conn.getresponse()
            body = r.read()
        except (http.client.HTTPException, OSError):
            _local.conn = None
            time.sleep(1.0 * (attempt + 1))
            continue
        if r.status == 200:
            if int(r.headers.get("x-mbx-used-weight-1m", 0)) > WEIGHT_SOFT_CAP:
                _resume_at = time.time() + 61 - time.time() % 60
            return json.loads(body)
        if r.status in (418, 429):
            _resume_at = time.time() + int(r.headers.get("Retry-After", 30))
        elif r.status < 500:
            raise RuntimeError(f"HTTP {r.status} for {path}: {body[:200]!r}")
    raise RuntimeError(f"gave up on {path}")


def _bars(symbol: str, end_ms: int, cache: Path) -> np.ndarray:
    """Rows of (day index since 1970, close, quote volume), cached so a retry resumes."""
    quoted = urllib.parse.quote(symbol)  # some tickers are not ASCII
    hit = cache / f"{quoted}-{end_ms}.npy"
    if hit.exists():
        return np.load(hit)
    rows, start = [], 0
    while True:
        page = _get(
            f"klines?symbol={quoted}&interval=1d&limit=1000&startTime={start}&endTime={end_ms}"
        )
        rows += [(k[0] // DAY_MS, float(k[4]), float(k[7])) for k in page]
        if len(page) < 1000:
            break
        start = page[-1][0] + DAY_MS
    out = np.array(rows, dtype=float).reshape(-1, 3)
    np.save(hit, out)
    return out


def panel_hash(close: np.ndarray, qvol: np.ndarray, symbols) -> str:
    """Identify a panel by its bars. Trading status needs no separate entry: it is derived from them."""
    return hashlib.sha256(close.tobytes() + qvol.tobytes() + "|".join(symbols).encode()).hexdigest()


def download(out: Path, last_day: dt.date, workers: int = 16) -> dict:
    """Save a (days x symbols) panel of close and quote volume. `last_day` must be a finished UTC day."""
    if last_day >= dt.datetime.now(dt.UTC).date():
        raise ValueError("last_day must be a completed UTC day")
    listed = [s for s in _get("exchangeInfo")["symbols"] if s["quoteAsset"] == "USDT"]
    listed.sort(key=lambda s: s["symbol"])
    symbols = [s["symbol"] for s in listed]
    n_days = (last_day - FIRST_DAY).days + 1
    first_idx = (FIRST_DAY - EPOCH).days
    close = np.full((n_days, len(symbols)), np.nan)
    qvol = np.full_like(close, np.nan)
    end_ms = ((last_day - EPOCH).days + 1) * DAY_MS - 1
    cache = out.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(workers) as pool:
        for j, bars in enumerate(pool.map(lambda s: _bars(s, end_ms, cache), symbols)):
            i = bars[:, 0].astype(int) - first_idx
            ok = (i >= 0) & (i < n_days)
            close[i[ok], j], qvol[i[ok], j] = bars[ok, 1], bars[ok, 2]
    has_bars = np.isfinite(close).any(axis=0)  # pairs listed after last_day are not part of this panel
    close, qvol = close[:, has_bars], qvol[:, has_bars]
    listed = [s for s, keep in zip(listed, has_bars, strict=True) if keep]
    symbols = [s["symbol"] for s in listed]
    trading = np.isfinite(close[-1])  # a bar on the final day, so a later download agrees
    np.savez_compressed(
        out,
        close=close,
        qvol=qvol,
        symbols=np.array(symbols),
        base=np.array([s["baseAsset"] for s in listed]),
        trading=trading,
        first_day=np.array(FIRST_DAY.isoformat()),
    )
    manifest = {
        "source": f"https://{HOST}{ROOT}",
        "downloaded_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "first_day": FIRST_DAY.isoformat(),
        "last_day": last_day.isoformat(),
        "symbols": len(symbols),
        "still_trading": int(trading.sum()),
        "delisted_or_halted": int((~trading).sum()),
        "bars": int(np.isfinite(close).sum()),
        "sha256": panel_hash(close, qvol, symbols),
    }
    out.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest
