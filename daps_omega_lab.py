#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DAPS Ω — Master Laboratory for Indicator Certification
=======================================================
Single-file autonomous engine. Configuration via daps_omega_lab.yml.

Base indicator: DOG Indicator (frozen — internal logic untouched).
Purpose: optimize position management, validate statistically, certify assets.

USAGE:
  python daps_omega_lab.py --config daps_omega_lab.yml
  python daps_omega_lab.py --config daps_omega_lab.yml --symbols BTC,ETH,DOGE
  python daps_omega_lab.py --test
"""

import os, sys, json, time, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import yaml as _yaml
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

try:
    import requests as _rq
    HAVE_RQ = True
except ImportError:
    HAVE_RQ = False
    import urllib.request, urllib.parse

try:
    from scipy.stats import spearmanr as _sp_spearman
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════════════
#  LOGGING & SANITIZATION
# ══════════════════════════════════════════════════════════════════════════
def emit(msg): print(f"  {msg}", flush=True)
def banner(title, width=78):
    print("=" * width); print(title.center(width)); print("=" * width)


def _sanitize(obj, depth=0):
    """Recursively make obj JSON-serializable."""
    if depth > 60: return None
    if obj is None: return None
    if isinstance(obj, dict):
        return {str(k): _sanitize(v, depth + 1) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v, depth + 1) for v in obj]
    if isinstance(obj, np.ndarray):
        try: return _sanitize(obj.tolist(), depth + 1)
        except: return None
    if isinstance(obj, np.floating):
        try: return float(obj) if np.isfinite(obj) else None
        except: return None
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        try: return obj.isoformat()
        except: return str(obj)
    if isinstance(obj, bytes):
        try: return obj.decode('utf-8')
        except: return None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)): return obj
    try: return str(obj)
    except: return None


def write_json_atomic(obj, path):
    """Atomic JSON write."""
    serialized = json.dumps(obj, indent=2, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(serialized)
    os.replace(tmp, path)


def rank_correlation(x, y):
    """Spearman rank correlation with graceful fallback."""
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10: return 0.0
    if HAVE_SCIPY:
        r, _ = _sp_spearman(x, y)
        return float(r) if np.isfinite(r) else 0.0
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9: return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


# ══════════════════════════════════════════════════════════════════════════
#  CONFIG LOADER
# ══════════════════════════════════════════════════════════════════════════
def read_config(path):
    if not HAVE_YAML:
        raise RuntimeError("pyyaml is required")
    with open(path, "r", encoding="utf-8") as fh:
        return _yaml.safe_load(fh)


# ══════════════════════════════════════════════════════════════════════════
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════════
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
OKX_ENDPOINT = "https://www.okx.com"
OKX_CANDLES_PATH = "/api/v5/market/history-candles"
BINANCE_ENDPOINT = "https://api.binance.com"

STABLECOINS = {"USDC", "DAI", "USDP", "TUSD", "BUSD", "USDT", "FDUSD", "PYUSD"}
LEVERAGED_TOKENS = {"3L", "3S", "5L", "5S", "UP", "DOWN", "BULL", "BEAR"}


def _request_json(url, params, timeout=20, retries=3):
    if HAVE_RQ:
        for attempt in range(retries):
            try:
                resp = _rq.get(url, params=params, timeout=timeout)
                if resp.status_code == 429:
                    time.sleep(2 + attempt); continue
                resp.raise_for_status()
                return resp.json()
            except Exception:
                if attempt == retries - 1: raise
                time.sleep(1 + attempt)
    else:
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{qs}",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    return None


def _download_okx(symbol, days):
    inst = f"{symbol}-USDT"
    needed = days * 1440 + 100
    rows, cursor = [], None
    for _ in range((needed // 300) + 10):
        params = {"instId": inst, "bar": "1m", "limit": "300"}
        if cursor: params["after"] = str(cursor)
        try:
            payload = _request_json(OKX_ENDPOINT + OKX_CANDLES_PATH, params)
            if not payload or payload.get("code") != "0": break
            batch = payload.get("data", [])
            if not batch: break
            for candle in batch:
                if len(candle) < 9 or candle[8] != "1": continue
                rows.append({
                    "timestamp": int(candle[0]), "open": float(candle[1]),
                    "high": float(candle[2]), "low": float(candle[3]),
                    "close": float(candle[4]), "volume": float(candle[5]),
                })
            cursor = min(int(c[0]) for c in batch)
            if len(rows) >= needed: break
            time.sleep(0.1)
        except Exception:
            break
    if not rows: return None
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
            .sort_values("timestamp").tail(needed).reset_index(drop=True))


def _download_binance(symbol, days):
    end_ts = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ts = end_ts - days * 86400 * 1000
    rows, cursor = [], start_ts
    while cursor < end_ts:
        try:
            batch = _request_json(
                f"{BINANCE_ENDPOINT}/api/v3/klines",
                {"symbol": f"{symbol}USDT", "interval": "1m",
                 "startTime": cursor, "endTime": end_ts, "limit": 1000})
            if not batch: break
            for kline in batch:
                rows.append({
                    "timestamp": int(kline[0]), "open": float(kline[1]),
                    "high": float(kline[2]), "low": float(kline[3]),
                    "close": float(kline[4]), "volume": float(kline[5]),
                })
            cursor = int(batch[-1][0]) + 60000
            if len(batch) < 1000: break
        except Exception:
            break
    if not rows: return None
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
            .sort_values("timestamp").reset_index(drop=True))


def _download_binance_fast(symbol, days):
    """Binance-first deep history (faster than OKX for large ranges)."""
    return _download_binance(symbol, days)


def _normalize_ohlcv(frame):
    frame = frame.copy()
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    if pd.api.types.is_numeric_dtype(frame["timestamp"]):
        values = frame["timestamp"].astype(float)
        unit = "ms" if np.nanmax(values) > 1e12 else "s"
        frame["timestamp"] = pd.to_datetime(values, unit=unit, errors="coerce")
    else:
        frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    return (frame.dropna(subset=["timestamp", "open", "high", "low", "close"])
            .drop_duplicates("timestamp").sort_values("timestamp")
            .reset_index(drop=True))


def _load_single_asset(symbol, days, force=False):
    cache_path = CACHE_DIR / f"{symbol}_{days}d.csv"
    min_rows = max(500, int(days * 1440 * 0.30))
    if not force and cache_path.exists():
        try:
            frame = pd.read_csv(cache_path)
            if len(frame) >= min_rows:
                return _normalize_ohlcv(frame)
        except Exception:
            pass
    frame = _download_binance_fast(symbol, days)
    if frame is None or frame.empty:
        frame = _download_okx(symbol, days)
    if frame is None or frame.empty:
        return None
    frame = _normalize_ohlcv(frame)
    try:
        frame.to_csv(cache_path, index=False)
    except Exception:
        pass
    return frame


def fetch_candles(symbol, days, force=False):
    return _load_single_asset(symbol, days, force=force)


def fetch_universe(symbols, days, force=False):
    store = {}
    for sym in symbols:
        frame = _load_single_asset(sym, days, force=force)
        if frame is not None and len(frame) > 500:
            store[sym] = frame
    return store if store else None


def fetch_universe_parallel(symbols, days, force=False, workers=4):
    store = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = {pool.submit(_load_single_asset, s, days, force): s for s in symbols}
        for fut in as_completed(pending):
            sym = pending[fut]
            try:
                frame = fut.result()
                if frame is not None and len(frame) > 500:
                    store[sym] = frame
                    emit(f"✅ {sym}: {len(frame)} bars")
                else:
                    emit(f"⚠ {sym}: insufficient data")
            except Exception as exc:
                emit(f"❌ {sym}: {exc}")
    return store if store else None


def discover_top_volume_assets(top_n=50):
    """Discover top-N USDT pairs by 24h volume. OKX first, Binance fallback."""
    pairs = []
    try:
        resp = _request_json(OKX_ENDPOINT + "/api/v5/market/tickers",
                             {"instType": "SPOT"}, timeout=30)
        if resp and resp.get("code") == "0":
            for row in resp.get("data", []):
                inst = row.get("instId", "")
                if not inst.endswith("-USDT"): continue
                sym = inst.replace("-USDT", "")
                if sym in STABLECOINS or any(tag in sym for tag in LEVERAGED_TOKENS):
                    continue
                try:
                    vol = float(row.get("volCcy24h", 0)) * float(row.get("last", 0))
                    pairs.append((sym, vol))
                except Exception:
                    continue
    except Exception as exc:
        emit(f"OKX discovery failed: {exc}")

    if len(pairs) < top_n:
        try:
            resp = _request_json(BINANCE_ENDPOINT + "/api/v3/ticker/24hr",
                                 {}, timeout=30)
            if isinstance(resp, list):
                for row in resp:
                    pair = row.get("symbol", "")
                    if not pair.endswith("USDT"): continue
                    sym = pair.replace("USDT", "")
                    if sym in STABLECOINS or any(tag in sym for tag in LEVERAGED_TOKENS):
                        continue
                    try:
                        vol = float(row.get("quoteVolume", 0))
                        if vol > 0: pairs.append((sym, vol))
                    except Exception:
                        continue
        except Exception as exc:
            emit(f"Binance discovery failed: {exc}")

    deduped = {}
    for sym, vol in pairs:
        if sym not in deduped or vol > deduped[sym]:
            deduped[sym] = vol
    ranked = sorted(deduped.items(), key=lambda kv: -kv[1])
    return [s for s, _ in ranked[:top_n]]


# ══════════════════════════════════════════════════════════════════════════
#  INDICATOR PRIMITIVES (numpy arrays returned)
# ══════════════════════════════════════════════════════════════════════════
def ema_series(series, span):
    return pd.Series(series).ewm(span=span, adjust=False).mean().values


def sma_series(series, window):
    return pd.Series(series).rolling(
        window, min_periods=max(1, window // 2)).mean().values


def rma_series(series, period):
    arr = np.asarray(series, dtype=float)
    out = np.full(len(arr), np.nan)
    if len(arr) < period or period <= 0: return out
    out[period - 1] = np.nanmean(arr[:period])
    alpha = 1.0 / period
    for i in range(period, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


def atr_series(high, low, close, period=14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - prev_c), np.abs(l - prev_c)])
    tr[0] = h[0] - l[0]
    return rma_series(tr, period)


def rsi_series(close, period=14):
    c = np.asarray(close, dtype=float)
    delta = np.diff(c, prepend=c[0])
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)
    avg_gain = rma_series(gains, period)
    avg_loss = rma_series(losses, period)
    rs = avg_gain / np.where(avg_loss > 0, avg_loss, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 50.0
    return out


def macd_histogram(close, fast=12, slow=26, signal=9):
    c = np.asarray(close, dtype=float)
    ema_f = pd.Series(c).ewm(span=fast, adjust=False).mean().values
    ema_s = pd.Series(c).ewm(span=slow, adjust=False).mean().values
    macd_line = ema_f - ema_s
    signal_line = pd.Series(macd_line).ewm(span=signal, adjust=False).mean().values
    return macd_line - signal_line


def roc_series(close, period):
    c = np.asarray(close, dtype=float)
    shifted = np.roll(c, period)
    return (c - shifted) / np.where(shifted > 0, shifted, 1.0)


def rolling_high(series, window):
    return pd.Series(series).rolling(
        window, min_periods=max(1, window // 2)).max().values


def rolling_low(series, window):
    return pd.Series(series).rolling(
        window, min_periods=max(1, window // 2)).min().values


def rolling_vwap_series(close, volume, window):
    pv = pd.Series(close * volume).rolling(
        window, min_periods=max(1, window // 2)).sum()
    v = pd.Series(volume).rolling(
        window, min_periods=max(1, window // 2)).sum()
    return (pv / v.replace(0, np.nan)).values


def resample_candles(frame, minutes):
    if minutes <= 1: return frame.copy()
    indexed = frame.set_index("timestamp").copy()
    return (indexed.resample(f"{minutes}min", closed="left", label="left")
            .agg({"open": "first", "high": "max", "low": "min",
                  "close": "last", "volume": "sum"})
            .dropna().reset_index())


# ══════════════════════════════════════════════════════════════════════════
#  SCORE NORMALIZATION PRIMITIVES
# ══════════════════════════════════════════════════════════════════════════
def bounded_tanh(values, clip=10.0):
    a = np.nan_to_num(np.asarray(values, dtype=float),
                      nan=0.0, posinf=clip, neginf=-clip)
    return np.tanh(np.clip(a, -clip, clip))


def normalize_to_score(raw, window=500, min_periods=100, scale=0.7):
    s = pd.Series(np.asarray(raw, dtype=float))
    mean = s.rolling(window, min_periods=min_periods).mean()
    std = s.rolling(window, min_periods=min_periods).std()
    z = (s - mean) / (std + 1e-9)
    z = z.fillna(0.0).values
    result = 50 + 50 * bounded_tanh(z * scale)
    return np.where(np.isfinite(result), result, 50.0)


# ══════════════════════════════════════════════════════════════════════════
#  DOG INDICATOR — SCORE COMPUTATION (FROZEN LOGIC)
# ══════════════════════════════════════════════════════════════════════════
def build_indicator_score(candles, config):
    """
    Reproduces the DOG Indicator scoring pipeline exactly.
    Returns (indicator_score_array, diagnostics_dict).
    All internal coefficients unchanged.
    """
    n = len(candles)
    close = candles["close"].values.astype(float)
    high = candles["high"].values.astype(float)
    low = candles["low"].values.astype(float)
    open_ = candles["open"].values.astype(float)
    volume = candles["volume"].values.astype(float)

    if n < 100:
        return np.full(n, 50.0), {"note": "insufficient_bars"}

    lookbacks = config["base_indicator"]["score_lookbacks"]
    norm = config["base_indicator"]["score_normalization"]

    # Primitive indicators
    atr14 = atr_series(high, low, close, lookbacks["atr"])
    rsi14 = rsi_series(close, lookbacks["rsi"])
    ema9 = ema_series(close, lookbacks["ema_fast"])
    ema21 = ema_series(close, lookbacks["ema_mid"])
    ema50 = ema_series(close, lookbacks["ema_slow"])
    macd = macd_histogram(close, *lookbacks["macd"])

    atr_safe = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)

    roc5 = roc_series(close, lookbacks["roc"][0])
    roc15 = roc_series(close, lookbacks["roc"][1])
    roc30 = roc_series(close, lookbacks["roc"][2])

    # Five raw components — coefficients frozen
    momentum_raw = (-30 * roc5 - 15 * roc15 - 5 * roc30
                    - 20 * (macd / atr_safe)
                    + 0.5 * (50 - rsi14) / 50)
    momentum_raw = np.nan_to_num(momentum_raw, nan=0.0, posinf=0.0, neginf=0.0)

    trend_raw = (-(ema9 - ema21) / atr_safe
                 - 0.5 * (close - ema50) / atr_safe)
    trend_raw = np.nan_to_num(trend_raw, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(volume).rolling(
        lookbacks["volume_ma"], min_periods=10).mean().values
    bull_vol = np.where(close > open_, volume, 0.0)
    bear_vol = np.where(close < open_, volume, 0.0)
    bull_ma = pd.Series(bull_vol).rolling(
        lookbacks["volume_ma"], min_periods=10).mean().values
    bear_ma = pd.Series(bear_vol).rolling(
        lookbacks["volume_ma"], min_periods=10).mean().values
    volume_raw = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_raw = np.nan_to_num(volume_raw, nan=0.0, posinf=0.0, neginf=0.0)

    rh = rolling_high(high, lookbacks["high_low"])
    drawdown = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness_raw = drawdown * 20
    weakness_raw = np.nan_to_num(weakness_raw, nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap = rolling_vwap_series(close, volume, lookbacks["vwap_ma"])
    below_vwap = (close < vwap).astype(float)
    below_ema21 = (close < ema21).astype(float)
    structure_raw = (broke_low + below_vwap + below_ema21) / 3.0
    structure_raw = np.nan_to_num(structure_raw, nan=0.0, posinf=0.0, neginf=0.0)

    # Normalize each component into 0..100 via rolling z + tanh
    z_win = norm["zscore_window"]
    z_min = norm["zscore_min_periods"]
    z_scale = norm["tanh_scale"]

    sc_mom = normalize_to_score(momentum_raw, z_win, z_min, z_scale)
    sc_tr = normalize_to_score(trend_raw, z_win, z_min, z_scale)
    sc_vol = normalize_to_score(volume_raw, z_win, z_min, z_scale)
    sc_wk = normalize_to_score(weakness_raw, z_win, z_min, z_scale)
    sc_str = normalize_to_score(structure_raw, z_win, z_min, z_scale)

    w = config["base_indicator"]["score_weights"]
    indicator_score = (w["momentum"] * sc_mom + w["trend"] * sc_tr +
                       w["volume"] * sc_vol + w["weakness"] * sc_wk +
                       w["structure"] * sc_str)

    return indicator_score, {
        "momentum": sc_mom, "trend": sc_tr, "volume": sc_vol,
        "weakness": sc_wk, "structure": sc_str, "atr": atr14,
    }


# ══════════════════════════════════════════════════════════════════════════
#  SIGNAL EMISSION
# ══════════════════════════════════════════════════════════════════════════
def emit_signals(indicator_score, signal_type, signal_params, direction):
    n = len(indicator_score)
    signal_array = np.zeros(n, dtype=int)

    if signal_type == "ema_cross":
        fast, slow = signal_params["fast"], signal_params["slow"]
        ema_f = ema_series(indicator_score, fast)
        ema_s = ema_series(indicator_score, slow)
        up = (ema_f > ema_s) & (np.roll(ema_f, 1) <= np.roll(ema_s, 1))
        down = (ema_f < ema_s) & (np.roll(ema_f, 1) >= np.roll(ema_s, 1))
        if direction in ("long", "both"): signal_array[up] = 1
        if direction in ("short", "both"): signal_array[down] = -1

    elif signal_type == "slope":
        slope = np.diff(indicator_score, prepend=indicator_score[0])
        th = signal_params["threshold"]
        if direction in ("long", "both"): signal_array[slope > th] = 1
        if direction in ("short", "both"): signal_array[slope < -th] = -1

    elif signal_type == "acceleration":
        slope = np.diff(indicator_score, prepend=indicator_score[0])
        accel = np.diff(slope, prepend=slope[0])
        th = signal_params["threshold"]
        if direction in ("long", "both"): signal_array[accel > th] = 1
        if direction in ("short", "both"): signal_array[accel < -th] = -1

    elif signal_type == "level":
        th = signal_params["threshold"]
        if direction in ("long", "both"): signal_array[indicator_score > th] = 1
        if direction in ("short", "both"): signal_array[indicator_score < 100 - th] = -1

    elif signal_type == "persistence":
        th = signal_params["threshold"]
        k = signal_params["min_bars"]
        above = (indicator_score > th).astype(int)
        below = (indicator_score < 100 - th).astype(int)
        if direction in ("long", "both"):
            for i in range(k, n):
                if above[i - k:i + 1].sum() == k + 1: signal_array[i] = 1
        if direction in ("short", "both"):
            for i in range(k, n):
                if below[i - k:i + 1].sum() == k + 1: signal_array[i] = -1

    elif signal_type == "compression":
        w = signal_params["window"]; pct = signal_params["pct"]
        std = pd.Series(indicator_score).rolling(w, min_periods=w // 2).std()
        cutoff = std.quantile(pct)
        compressed = std < cutoff
        slope = np.diff(indicator_score, prepend=indicator_score[0])
        if direction in ("long", "both"): signal_array[compressed & (slope > 0)] = 1
        if direction in ("short", "both"): signal_array[compressed & (slope < 0)] = -1

    elif signal_type == "expansion":
        w = signal_params["window"]; pct = signal_params["pct"]
        std = pd.Series(indicator_score).rolling(w, min_periods=w // 2).std()
        cutoff = std.quantile(pct)
        expanded = std > cutoff
        slope = np.diff(indicator_score, prepend=indicator_score[0])
        if direction in ("long", "both"): signal_array[expanded & (slope > 0)] = 1
        if direction in ("short", "both"): signal_array[expanded & (slope < 0)] = -1

    return signal_array


# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION ENGINE (SL/TP/BE/Trailing/Partial + full ledger)
# ══════════════════════════════════════════════════════════════════════════
def run_simulation(indicator_score, candles, signal_array, config,
                   exit_plan, indicator_cache=None):
    """
    Extended simulator with break-even, trailing, partial TP, and rich ledger.
    exit_plan keys: stop_loss_mode, stop_loss_value, take_profit_mode,
                    take_profit_value, breakeven_trigger, breakeven_shift,
                    trail_trigger, trail_gap, partial_tp_rr,
                    partial_tp_frac, max_hold_bars
    """
    n = len(indicator_score)
    close = candles["close"].values.astype(float)
    high = candles["high"].values.astype(float)
    low = candles["low"].values.astype(float)
    volume = candles["volume"].values.astype(float)
    timestamps = candles["timestamp"].values

    if indicator_cache is None:
        indicator_cache = {
            "atr": atr_series(high, low, close,
                              config["base_indicator"]["score_lookbacks"]["atr"])
        }
    atr = indicator_cache["atr"]
    rsi = indicator_cache.get("rsi")
    if rsi is None:
        rsi = rsi_series(close, config["base_indicator"]["score_lookbacks"]["rsi"])
    vol_ma = indicator_cache.get("vol_ma")
    if vol_ma is None:
        vol_ma = pd.Series(volume).rolling(20, min_periods=10).mean().values

    costs = config["trading_costs"]
    commission_frac = costs["commission_basis_points"] / 10000.0
    slippage_frac = costs["slippage_basis_points"] / 10000.0
    spread_frac = costs["spread_basis_points"] / 10000.0
    total_cost_frac = commission_frac + slippage_frac + spread_frac

    sl_mode = exit_plan.get("stop_loss_mode", "atr")
    sl_val = exit_plan.get("stop_loss_value", 2.5)
    tp_mode = exit_plan.get("take_profit_mode", "rr")
    tp_val = exit_plan.get("take_profit_value", 2.5)
    be_trigger = exit_plan.get("breakeven_trigger")
    be_shift = exit_plan.get("breakeven_shift", 0.0) or 0.0
    trail_trigger = exit_plan.get("trail_trigger")
    trail_gap = exit_plan.get("trail_gap")
    partial_rr = exit_plan.get("partial_tp_rr")
    partial_frac = exit_plan.get("partial_tp_frac", 0.5)
    max_hold = exit_plan.get("max_hold_bars", 60)

    trade_list = []
    position = None

    for i in range(n):
        if position is not None:
            d = position["direction"]
            entry = position["entry"]
            ea = position["atr_entry"]
            exit_price, exit_reason = None, None

            # Update MFE/MAE
            if d > 0:
                if high[i] > position["mfe"]: position["mfe"] = high[i]
                if low[i] < position["mae"]: position["mae"] = low[i]
            else:
                if low[i] < position["mfe"]: position["mfe"] = low[i]
                if high[i] > position["mae"]: position["mae"] = high[i]

            # Trailing stop
            if trail_trigger is not None and trail_gap is not None:
                if not position["trail_activated"]:
                    if d > 0 and high[i] >= entry + trail_trigger * ea:
                        position["trail_activated"] = True
                    elif d < 0 and low[i] <= entry - trail_trigger * ea:
                        position["trail_activated"] = True
                if position["trail_activated"]:
                    if d > 0:
                        new_sl = high[i] - trail_gap * ea
                        if new_sl > position["sl"]: position["sl"] = new_sl
                    else:
                        new_sl = low[i] + trail_gap * ea
                        if new_sl < position["sl"]: position["sl"] = new_sl

            # Break-even
            if be_trigger is not None and not position["be_activated"]:
                if d > 0 and high[i] >= entry + be_trigger * ea:
                    position["be_activated"] = True
                    candidate = entry + be_shift * ea
                    if candidate > position["sl"]: position["sl"] = candidate
                elif d < 0 and low[i] <= entry - be_trigger * ea:
                    position["be_activated"] = True
                    candidate = entry - be_shift * ea
                    if candidate < position["sl"]: position["sl"] = candidate

            # Partial TP
            if partial_rr is not None and not position.get("partial_triggered"):
                sl_dist = (abs(entry - position["initial_sl"]) / entry
                           if position["initial_sl"] > 0 else 0.01)
                target = entry + d * sl_dist * partial_rr
                if (d > 0 and high[i] >= target) or (d < 0 and low[i] <= target):
                    position["partial_triggered"] = True
                    position["partial_pnl"] = (
                        (target - entry) / entry * d * partial_frac)
                    if d > 0: position["sl"] = max(position["sl"], entry)
                    else: position["sl"] = min(position["sl"], entry)

            # Take-profit
            if exit_price is None:
                if tp_mode == "rr":
                    sl_dist = (abs(entry - position["initial_sl"]) / entry
                               if position["initial_sl"] > 0 else 0.01)
                    target = entry * (1 + d * sl_dist * tp_val)
                    if (d > 0 and high[i] >= target) or (d < 0 and low[i] <= target):
                        exit_price = target
                        exit_reason = ("TP_FINAL" if position.get("partial_triggered")
                                       else "TP")
                elif tp_mode == "atr":
                    target = entry + d * tp_val * ea
                    if (d > 0 and high[i] >= target) or (d < 0 and low[i] <= target):
                        exit_price, exit_reason = target, "TP"
                elif tp_mode == "pct":
                    target = entry * (1 + d * tp_val / 100.0)
                    if (d > 0 and high[i] >= target) or (d < 0 and low[i] <= target):
                        exit_price, exit_reason = target, "TP"
                elif tp_mode == "score_reversal":
                    if position["score_entry"] > 50 and indicator_score[i] < position["score_entry"] - tp_val:
                        exit_price, exit_reason = close[i], "SCORE_REV"
                    elif position["score_entry"] < 50 and indicator_score[i] > position["score_entry"] + tp_val:
                        exit_price, exit_reason = close[i], "SCORE_REV"
                elif tp_mode == "score_opposite":
                    if position["score_entry"] > 50 and indicator_score[i] < 50 - tp_val / 2:
                        exit_price, exit_reason = close[i], "SCORE_OPP"
                    elif position["score_entry"] < 50 and indicator_score[i] > 50 + tp_val / 2:
                        exit_price, exit_reason = close[i], "SCORE_OPP"

            # Stop-loss
            if exit_price is None and position["sl"] > 0:
                if (d > 0 and low[i] <= position["sl"]) or (d < 0 and high[i] >= position["sl"]):
                    exit_price = position["sl"]
                    if position["be_activated"]: exit_reason = "BE"
                    elif position["trail_activated"]: exit_reason = "TRAIL"
                    else: exit_reason = "SL"

            # Time stop
            if exit_price is None and max_hold and (i - position["entry_bar"]) >= max_hold:
                exit_price, exit_reason = close[i], "TIME_STOP"

            if exit_price is not None:
                remaining = 1.0 - (partial_frac if position.get("partial_triggered") else 0.0)
                gross = (exit_price - entry) / entry * d * remaining
                if position.get("partial_triggered"):
                    gross += position.get("partial_pnl", 0.0)
                net = gross - total_cost_frac

                mfe_pct = ((position["mfe"] - entry) / entry * d * 100
                           if entry > 0 else 0)
                mae_pct = ((position["mae"] - entry) / entry * d * 100
                           if entry > 0 else 0)
                ts_entry = pd.Timestamp(timestamps[position["entry_bar"]])
                ts_exit = pd.Timestamp(timestamps[i])

                trade_list.append({
                    "entry_iso": ts_entry.isoformat(),
                    "exit_iso": ts_exit.isoformat(),
                    "entry_bar": int(position["entry_bar"]),
                    "exit_bar": int(i),
                    "bars": int(i - position["entry_bar"]),
                    "hour_entry": int(ts_entry.hour),
                    "dow_entry": int(ts_entry.dayofweek),
                    "direction": int(d),
                    "entry_price": float(entry),
                    "exit_price": float(exit_price),
                    "sl_initial": float(position["initial_sl"]),
                    "sl_final": float(position["sl"]),
                    "be_activated": bool(position["be_activated"]),
                    "trail_activated": bool(position["trail_activated"]),
                    "partial_triggered": bool(position.get("partial_triggered")),
                    "mfe_pct": round(mfe_pct, 4),
                    "mae_pct": round(mae_pct, 4),
                    "score_entry": float(position["score_entry"]),
                    "score_exit": float(indicator_score[i]),
                    "atr_entry": float(ea),
                    "atr_pct_entry": round(ea / entry * 100, 4) if entry > 0 else 0,
                    "rsi_entry": round(float(rsi[position["entry_bar"]]), 2),
                    "vol_ma_entry": (float(vol_ma[position["entry_bar"]])
                                     if vol_ma is not None else 0),
                    "vol_ratio_entry": (round(float(
                        volume[position["entry_bar"]] / vol_ma[position["entry_bar"]]), 3)
                        if vol_ma is not None and vol_ma[position["entry_bar"]] > 0 else 0),
                    "gross": float(gross), "net": float(net),
                    "commission": float(commission_frac),
                    "slippage": float(slippage_frac),
                    "spread": float(spread_frac),
                    "win": bool(net > 0),
                    "exit_reason": exit_reason,
                })
                position = None

        if position is None and signal_array[i] != 0:
            d = int(signal_array[i])
            ea = float(atr[i]) if np.isfinite(atr[i]) and atr[i] > 0 else 0.0
            if ea <= 0: continue
            entry = close[i]

            if sl_mode == "atr":
                sl_price = entry - d * sl_val * ea
            elif sl_mode == "pct":
                sl_price = entry * (1 - d * sl_val / 100.0)
            elif sl_mode == "swing":
                lb = int(sl_val)
                if i >= lb and lb > 0:
                    sl_price = (low[i - lb:i].min() if d > 0
                                else high[i - lb:i].max())
                else:
                    sl_price = entry - d * 1.5 * ea
            elif sl_mode == "fixed_pct":
                sl_price = entry * (1 - d * sl_val / 100.0)
            elif sl_mode == "dynamic":
                vm = 1.0
                if vol_ma is not None and vol_ma[i] > 0:
                    vm = min(2.0, max(0.5, volume[i] / vol_ma[i]))
                sl_price = entry - d * sl_val * ea * vm
            else:
                sl_price = entry - d * 1.5 * ea

            if d > 0 and sl_price >= entry: sl_price = entry * 0.99
            elif d < 0 and sl_price <= entry: sl_price = entry * 1.01

            position = {
                "entry": float(entry),
                "entry_bar": int(i),
                "direction": d,
                "score_entry": float(indicator_score[i]),
                "atr_entry": ea,
                "sl": sl_price,
                "initial_sl": sl_price,
                "be_activated": False,
                "trail_activated": False,
                "partial_triggered": False,
                "mfe": float(entry),
                "mae": float(entry),
            }

    # Close residual
    if position is not None:
        d = position["direction"]
        remaining = 1.0 - (partial_frac if position.get("partial_triggered") else 0.0)
        gross = (close[-1] - position["entry"]) / position["entry"] * d * remaining
        if position.get("partial_triggered"):
            gross += position.get("partial_pnl", 0.0)
        net = gross - total_cost_frac
        ts_entry = pd.Timestamp(timestamps[position["entry_bar"]])
        ts_exit = pd.Timestamp(timestamps[-1])
        trade_list.append({
            "entry_iso": ts_entry.isoformat(),
            "exit_iso": ts_exit.isoformat(),
            "entry_bar": int(position["entry_bar"]),
            "exit_bar": int(n - 1),
            "bars": int(n - 1 - position["entry_bar"]),
            "hour_entry": int(ts_entry.hour),
            "dow_entry": int(ts_entry.dayofweek),
            "direction": int(d),
            "entry_price": float(position["entry"]),
            "exit_price": float(close[-1]),
            "sl_initial": float(position["initial_sl"]),
            "sl_final": float(position["sl"]),
            "be_activated": bool(position["be_activated"]),
            "trail_activated": bool(position["trail_activated"]),
            "partial_triggered": bool(position.get("partial_triggered")),
            "mfe_pct": round((position["mfe"] - position["entry"]) / position["entry"] * d * 100, 4) if position["entry"] > 0 else 0,
            "mae_pct": round((position["mae"] - position["entry"]) / position["entry"] * d * 100, 4) if position["entry"] > 0 else 0,
            "score_entry": float(position["score_entry"]),
            "score_exit": float(indicator_score[-1]),
            "atr_entry": float(position["atr_entry"]),
            "atr_pct_entry": round(position["atr_entry"] / position["entry"] * 100, 4) if position["entry"] > 0 else 0,
            "rsi_entry": round(float(rsi[position["entry_bar"]]), 2),
            "vol_ma_entry": float(vol_ma[position["entry_bar"]]) if vol_ma is not None else 0,
            "vol_ratio_entry": round(float(volume[position["entry_bar"]] / vol_ma[position["entry_bar"]]), 3) if vol_ma is not None and vol_ma[position["entry_bar"]] > 0 else 0,
            "gross": float(gross), "net": float(net),
            "commission": float(commission_frac),
            "slippage": float(slippage_frac),
            "spread": float(spread_frac),
            "win": bool(net > 0),
            "exit_reason": "END",
        })
    return trade_list


# ══════════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════════
def calculate_metrics(trade_list):
    if not trade_list:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0}
    nets = np.array([t["net"] for t in trade_list], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0}

    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gross_profit = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float(-losses.sum()) if len(losses) else 0.0
    pf = (gross_profit / gross_loss if gross_loss > 0
          else (float("inf") if gross_profit > 0 else 0.0))
    exp_bps = float(nets.mean() * 10000)

    equity = (1 + nets).cumprod()
    peak = np.maximum.accumulate(equity)
    dd = float((equity / peak - 1).min() * 100) if len(equity) else 0.0

    if len(equity) >= 2:
        returns = np.diff(equity) / np.where(equity[:-1] != 0, equity[:-1], 1e-9)
        sharpe = float(np.mean(returns) / (np.std(returns) + 1e-9) * np.sqrt(365))
        downside = returns[returns < 0]
        sortino = (float(np.mean(returns) / (np.std(downside) + 1e-9) * np.sqrt(365))
                   if len(downside) > 1 and np.std(downside) > 1e-9 else 0.0)
    else:
        sharpe = sortino = 0.0

    return {
        "N": n, "WR": round(wr, 2),
        "PF": round(pf, 3) if np.isfinite(pf) else "inf",
        "Exp_bps": round(exp_bps, 3),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "DD": round(dd, 2),
        "AvgBars": round(float(np.mean([t["bars"] for t in trade_list])), 1),
    }


def information_coefficient(indicator_score, close, horizon=1):
    n = len(indicator_score) - horizon
    if n < 30: return 0.0
    rets = ((close[horizon:] - close[:n]) /
            np.where(close[:n] > 0, close[:n], 1.0))
    return rank_correlation(indicator_score[:n], rets)


def mutual_information(x, y, bins=10):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 30: return 0.0
    hist, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = hist / hist.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxy = pxy + 1e-12; px = px + 1e-12; py = py + 1e-12
    return float((pxy * np.log(pxy / (px * py))).sum())


# ══════════════════════════════════════════════════════════════════════════
#  ANALYTICS: hourly, sessions, weekday, volume, volatility, leverage
# ══════════════════════════════════════════════════════════════════════════
def metrics_by_hour(trade_list):
    grouped = defaultdict(list)
    for t in trade_list:
        grouped[t.get("hour_entry", 0)].append(t)
    return {f"{h:02d}": {**calculate_metrics(ts), "n": len(ts)}
            for h, ts in sorted(grouped.items())}


def metrics_by_session(trade_list):
    buckets = {"ASIA": [], "EUROPE": [], "USA": []}
    for t in trade_list:
        hour = t.get("hour_entry", 0)
        if 0 <= hour < 8: buckets["ASIA"].append(t)
        elif 8 <= hour < 16: buckets["EUROPE"].append(t)
        else: buckets["USA"].append(t)
    return {k: {**calculate_metrics(v), "n": len(v)} for k, v in buckets.items()}


def metrics_by_weekday(trade_list):
    names = ["MON", "TUE", "WED", "THU", "FRI", "SAT", "SUN"]
    grouped = defaultdict(list)
    for t in trade_list:
        grouped[t.get("dow_entry", 0)].append(t)
    return {names[d]: {**calculate_metrics(ts), "n": len(ts)}
            for d, ts in sorted(grouped.items())}


def metrics_by_volume_regime(trade_list):
    vols = [t.get("vol_ratio_entry", 0) for t in trade_list
            if t.get("vol_ratio_entry", 0) > 0]
    if len(vols) < 5: return {}
    q25, q75 = np.percentile(vols, [25, 75])
    buckets = {"LOW": [], "MEDIUM": [], "HIGH": [], "EXPLOSIVE": []}
    for t in trade_list:
        v = t.get("vol_ratio_entry", 0)
        if v <= 0: continue
        if v < q25: buckets["LOW"].append(t)
        elif v < q75: buckets["MEDIUM"].append(t)
        elif v < 3.0: buckets["HIGH"].append(t)
        else: buckets["EXPLOSIVE"].append(t)
    return {k: {**calculate_metrics(v), "n": len(v)} for k, v in buckets.items()}


def metrics_by_volatility_regime(trade_list):
    atrs = [t.get("atr_pct_entry", 0) for t in trade_list
            if t.get("atr_pct_entry", 0) > 0]
    if len(atrs) < 5: return {}
    q25, q75 = np.percentile(atrs, [25, 75])
    buckets = {"LOW": [], "MEDIUM": [], "HIGH": []}
    for t in trade_list:
        a = t.get("atr_pct_entry", 0)
        if a <= 0: continue
        if a < q25: buckets["LOW"].append(t)
        elif a < q75: buckets["MEDIUM"].append(t)
        else: buckets["HIGH"].append(t)
    return {k: {**calculate_metrics(v), "n": len(v)} for k, v in buckets.items()}


def simulate_leverage(trade_list, leverage_levels,
                      capital=10000, risk_per_trade=0.01):
    nets = np.array([t["net"] for t in trade_list], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0: return {}
    results = {}
    for lev in leverage_levels:
        amplified = nets * lev
        equity = np.cumprod(1 + amplified)
        if len(equity) == 0: continue
        peak = np.maximum.accumulate(equity)
        dd = float((equity / peak - 1).min() * 100)
        rng = np.random.default_rng(SEED)
        ruined = 0
        n_sims = 500
        for _ in range(n_sims):
            sample = amplified[rng.integers(0, len(amplified), size=len(amplified))]
            sim_eq = np.cumprod(1 + sample)
            if (sim_eq <= 0.5).any(): ruined += 1
        max_single = float(-amplified.min() * 100) if (amplified < 0).any() else 0.0
        recommended = (dd > -20.0) and (max_single < 20.0) and (ruined / n_sims < 0.05)
        results[f"{lev}x"] = {
            "leverage": lev, "max_dd_pct": round(dd, 2),
            "max_single_loss_pct": round(max_single, 2),
            "ruin_probability": round(ruined / n_sims, 4),
            "recommended": recommended,
        }
    return results


# ══════════════════════════════════════════════════════════════════════════
#  EXIT PARAMETER OPTIMIZATION (SL → TP → BE → Trailing)
# ══════════════════════════════════════════════════════════════════════════
def optimize_exit_parameters(indicator_score, candles, signal_array,
                              config, indicator_cache, reference_exit):
    """Sequential grid search over stop-loss, take-profit, BE, trailing."""
    out = {
        "base_metrics": None,
        "sl_results": [], "sl_best": None,
        "tp_results": [], "tp_best": None,
        "be_results": [], "be_best": None,
        "trail_results": [], "trail_best": None,
        "final_config": None, "final_metrics": None, "final_trades": [],
    }

    base_trades = run_simulation(indicator_score, candles, signal_array,
                                 config, reference_exit, indicator_cache)
    out["base_metrics"] = calculate_metrics(base_trades)
    if len(base_trades) < 3:
        out["note"] = "insufficient_base_trades"
        return out

    grid = config["optimization_grid"]

    # --- STOP LOSS ---
    sl_cfg = grid["stop_loss"]
    for mode in sl_cfg["modes"]:
        if mode == "atr": params = sl_cfg["atr_multiples"]
        elif mode == "pct": params = sl_cfg["percentages"]
        elif mode == "swing": params = sl_cfg["swing_lookbacks"]
        elif mode == "fixed_pct": params = sl_cfg["fixed_percents"]
        elif mode == "time_stop": params = sl_cfg["time_stop_bars"]
        elif mode == "dynamic": params = sl_cfg["atr_multiples"]
        else: continue
        for p in params:
            plan = {**reference_exit, "stop_loss_mode": mode, "stop_loss_value": p}
            trades = run_simulation(indicator_score, candles, signal_array,
                                    config, plan, indicator_cache)
            if len(trades) < 3: continue
            metric_block = calculate_metrics(trades)
            out["sl_results"].append({"mode": mode, "param": p, **metric_block})

    valid = [r for r in out["sl_results"] if r["N"] >= 5]
    out["sl_best"] = (max(valid, key=lambda r: r.get("Exp_bps", -1e9))
                      if valid else (out["sl_results"][0] if out["sl_results"] else None))
    if not out["sl_best"]: return out
    sl_mode, sl_val = out["sl_best"]["mode"], out["sl_best"]["param"]

    # --- TAKE PROFIT ---
    tp_cfg = grid["take_profit"]
    for mode in tp_cfg["modes"]:
        if mode == "rr": params = tp_cfg["risk_reward_ratios"]
        elif mode == "atr": params = tp_cfg["atr_multiples"]
        elif mode == "pct": params = tp_cfg["percentages"]
        elif mode == "score_reversal": params = tp_cfg.get("score_reversal_deltas", [10, 20, 30])
        elif mode == "score_opposite": params = [100]
        elif mode == "partial": params = tp_cfg["risk_reward_ratios"][:4]
        else: continue
        for p in params:
            plan = {**reference_exit, "stop_loss_mode": sl_mode, "stop_loss_value": sl_val}
            if mode == "partial":
                plan["take_profit_mode"] = "rr"
                plan["take_profit_value"] = p * 2
                plan["partial_tp_rr"] = p
                plan["partial_tp_frac"] = tp_cfg.get("partial_close_fraction", 0.5)
            else:
                plan["take_profit_mode"] = mode
                plan["take_profit_value"] = p
            trades = run_simulation(indicator_score, candles, signal_array,
                                    config, plan, indicator_cache)
            if len(trades) < 3: continue
            metric_block = calculate_metrics(trades)
            out["tp_results"].append({"mode": mode, "param": p, **metric_block})

    valid = [r for r in out["tp_results"] if r["N"] >= 5]
    out["tp_best"] = (max(valid, key=lambda r: r.get("Exp_bps", -1e9))
                      if valid else (out["tp_results"][0] if out["tp_results"] else None))
    if not out["tp_best"]: return out
    tp_mode, tp_val = out["tp_best"]["mode"], out["tp_best"]["param"]

    # --- BREAK EVEN ---
    base_no_be = {**reference_exit, "stop_loss_mode": sl_mode, "stop_loss_value": sl_val,
                  "take_profit_mode": tp_mode, "take_profit_value": tp_val}
    be_cfg = grid["breakeven"]
    no_be_trades = run_simulation(indicator_score, candles, signal_array,
                                   config, base_no_be, indicator_cache)
    if no_be_trades:
        out["be_results"].append({
            "breakeven_trigger": None, "breakeven_shift": 0.0,
            **calculate_metrics(no_be_trades)})
    for trig in be_cfg["trigger_levels"]:
        for shift in be_cfg["shift_levels"]:
            plan = {**base_no_be, "breakeven_trigger": trig, "breakeven_shift": shift}
            trades = run_simulation(indicator_score, candles, signal_array,
                                    config, plan, indicator_cache)
            if len(trades) < 3: continue
            out["be_results"].append({
                "breakeven_trigger": trig, "breakeven_shift": shift,
                **calculate_metrics(trades)})
    valid = [r for r in out["be_results"] if r["N"] >= 5]
    out["be_best"] = (max(valid, key=lambda r: r.get("Exp_bps", -1e9))
                      if valid else (out["be_results"][0] if out["be_results"] else None))
    be_trig = out["be_best"]["breakeven_trigger"] if out["be_best"] else None
    be_sh = out["be_best"]["breakeven_shift"] if out["be_best"] else 0.0

    # --- TRAILING ---
    base_no_trail = {**base_no_be, "breakeven_trigger": be_trig, "breakeven_shift": be_sh}
    tr_cfg = grid["trailing_stop"]
    no_trail_trades = run_simulation(indicator_score, candles, signal_array,
                                      config, base_no_trail, indicator_cache)
    if no_trail_trades:
        out["trail_results"].append({
            "trail_trigger": None, "trail_gap": None,
            **calculate_metrics(no_trail_trades)})
    for trig in tr_cfg["trigger_levels"]:
        for gap in tr_cfg["gap_levels"]:
            plan = {**base_no_trail, "trail_trigger": trig, "trail_gap": gap}
            trades = run_simulation(indicator_score, candles, signal_array,
                                    config, plan, indicator_cache)
            if len(trades) < 3: continue
            out["trail_results"].append({
                "trail_trigger": trig, "trail_gap": gap,
                **calculate_metrics(trades)})
    valid = [r for r in out["trail_results"] if r["N"] >= 5]
    out["trail_best"] = (max(valid, key=lambda r: r.get("Exp_bps", -1e9))
                         if valid else (out["trail_results"][0] if out["trail_results"] else None))
    tr_trig = out["trail_best"]["trail_trigger"] if out["trail_best"] else None
    tr_gap = out["trail_best"]["trail_gap"] if out["trail_best"] else None

    # --- FINAL ---
    final_plan = {**base_no_trail, "trail_trigger": tr_trig, "trail_gap": tr_gap}
    final_trades = run_simulation(indicator_score, candles, signal_array,
                                   config, final_plan, indicator_cache)
    out["final_config"] = final_plan
    out["final_metrics"] = calculate_metrics(final_trades)
    out["final_trades"] = final_trades
    return out


# ══════════════════════════════════════════════════════════════════════════
#  CERTIFICATION
# ══════════════════════════════════════════════════════════════════════════
def classify_certification(metrics, config):
    tiers = config["certification_tiers"]
    n = metrics.get("N", 0)
    pf = metrics.get("PF", 0) if isinstance(metrics.get("PF"), (int, float)) else 0
    wr = metrics.get("WR", 0)
    sh = metrics.get("Sharpe", 0)
    dd = metrics.get("DD", 0)
    for key, label in [("tier_platinum", "PLATINUM"),
                       ("tier_gold", "GOLD"),
                       ("tier_silver", "SILVER")]:
        t = tiers[key]
        if (n >= t["min_trades"] and pf >= t["min_profit_factor"]
                and wr >= t["min_win_rate"] and sh >= t["min_sharpe"]
                and dd >= t["max_drawdown"]):
            return label
    return "REJECTED"


# ══════════════════════════════════════════════════════════════════════════
#  RANKING (multi-criteria composite)
# ══════════════════════════════════════════════════════════════════════════
def rank_assets(per_asset, config):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        final_m = rep.get("grid_search", {}).get("final_metrics", {})
        base_m = rep.get("baseline", {})
        r = {"symbol": sym}
        r["PF"] = final_m.get("PF", 0) if isinstance(final_m.get("PF"), (int, float)) else 0
        r["Exp_bps"] = final_m.get("Exp_bps", 0)
        r["WR"] = final_m.get("WR", 0)
        r["Sharpe"] = final_m.get("Sharpe", 0)
        r["Sortino"] = final_m.get("Sortino", 0)
        r["DD"] = final_m.get("DD", 0)
        r["N"] = final_m.get("N", 0)
        r["baseline_PF"] = base_m.get("PF", 0) if isinstance(base_m.get("PF"), (int, float)) else 0
        r["baseline_Exp"] = base_m.get("Exp_bps", 0)
        r["baseline_N"] = base_m.get("N", 0)
        r["certification"] = rep.get("certification", "REJECTED")

        def norm_val(v, ceiling):
            if not isinstance(v, (int, float)): return 0.0
            return max(-1.0, min(1.0, v / ceiling))

        composite = (
            0.25 * norm_val(r["PF"], 2.0) +
            0.20 * norm_val(r["Exp_bps"], 30.0) +
            0.15 * norm_val(r["Sharpe"], 2.0) +
            0.10 * norm_val(r["Sortino"], 3.0) +
            0.10 * norm_val(-r["DD"], 20.0) +
            0.10 * min(1.0, r["N"] / 50.0) +
            0.10 * (1.0 if r["certification"] == "PLATINUM" else
                    0.6 if r["certification"] == "GOLD" else
                    0.3 if r["certification"] == "SILVER" else 0.0)
        )
        r["composite"] = round(composite, 4)
        rows.append(r)
    rows.sort(key=lambda x: -x["composite"])
    for idx, row in enumerate(rows):
        row["rank"] = idx + 1
    return rows


# ══════════════════════════════════════════════════════════════════════════
#  REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════════
def _export_bucket_metrics(out_dir, filename, per_asset, key):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        best = rep.get("grid_search", {}).get(key)
        if best:
            rows.append({"symbol": sym, **best})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / filename, index=False)


def _export_analytics_metrics(out_dir, filename, per_asset, key):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        data = rep.get("analytics", {}).get(key)
        if not data: continue
        for bucket, stats in data.items():
            if isinstance(stats, dict):
                rows.append({"symbol": sym, "bucket": bucket, **stats})
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / filename, index=False)


def save_artifacts(reports, per_asset, trade_ledgers, config):
    out_dir = Path(config["report_output"]["directory"])
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main JSONs
    write_json_atomic(_sanitize(reports), out_dir / "global_summary.json")
    write_json_atomic(_sanitize({"per_asset": per_asset}),
                      out_dir / "report_full.json")

    # Ranking CSV
    if reports["ranking"]:
        pd.DataFrame(reports["ranking"]).to_csv(out_dir / "ranking.csv", index=False)

    # Trade ledger
    ledger_rows = []
    for sym, trades in trade_ledgers.items():
        for t in trades:
            ledger_rows.append({**t, "symbol": sym})
    if ledger_rows:
        pd.DataFrame(ledger_rows).to_csv(out_dir / "trade_ledger.csv", index=False)

    # Category CSVs
    _export_bucket_metrics(out_dir, "stoploss_report.csv", per_asset, "sl_best")
    _export_bucket_metrics(out_dir, "takeprofit_report.csv", per_asset, "tp_best")
    _export_bucket_metrics(out_dir, "break_even_report.csv", per_asset, "be_best")
    _export_bucket_metrics(out_dir, "trailing_report.csv", per_asset, "trail_best")

    # Analytics CSVs
    _export_analytics_metrics(out_dir, "hourly_report.csv", per_asset, "hourly")
    _export_analytics_metrics(out_dir, "volatility_report.csv", per_asset, "volatility")
    _export_analytics_metrics(out_dir, "volume_report.csv", per_asset, "volume")
    _export_analytics_metrics(out_dir, "leverage_report.csv", per_asset, "leverage")
    _export_analytics_metrics(out_dir, "sessions_report.csv", per_asset, "sessions")
    _export_analytics_metrics(out_dir, "dow_report.csv", per_asset, "dow")

    # Top configurations CSV
    top_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        gs = rep.get("grid_search", {})
        final_cfg = gs.get("final_config", {})
        final_m = gs.get("final_metrics", {})
        top_rows.append({"symbol": sym, **final_cfg, **final_m,
                         "certification": rep.get("certification")})
    if top_rows:
        pd.DataFrame(top_rows).to_csv(out_dir / "top_configurations.csv", index=False)

    # Markdown
    if config["report_output"].get("export_markdown", True):
        md = [
            "# DAPS Ω Master Lab — Report", "",
            f"Generated: {datetime.now(timezone.utc).isoformat()}", "",
            f"Assets analyzed: {len(per_asset)}", "",
            "## Top 20 Ranking", "",
            "| # | Symbol | Cert | Composite | PF | Exp_bps | WR | N | Sharpe | DD |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for r in reports["ranking"][:20]:
            md.append(
                f"| {r['rank']} | {r['symbol']} | {r['certification']} | "
                f"{r['composite']:.3f} | {r['PF']} | {r['Exp_bps']:.1f} | "
                f"{r['WR']:.1f} | {r['N']} | {r['Sharpe']:.2f} | {r['DD']:.2f} |")
        (out_dir / "report.md").write_text("\n".join(md), encoding="utf-8")

    emit(f"Artifacts written → {out_dir}")


# ══════════════════════════════════════════════════════════════════════════
#  PER-SYMBOL ANALYSIS (baseline → grid → analytics → certify)
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol(symbol, candles, config, base_indicator, reference_exit):
    banner(f"ANALYZING {symbol}")
    try:
        indicator_score, _ = build_indicator_score(candles, config)
        close = candles["close"].values.astype(float)
        high = candles["high"].values.astype(float)
        low = candles["low"].values.astype(float)
        volume = candles["volume"].values.astype(float)

        indicator_cache = {
            "atr": atr_series(high, low, close,
                              config["base_indicator"]["score_lookbacks"]["atr"]),
            "rsi": rsi_series(close,
                              config["base_indicator"]["score_lookbacks"]["rsi"]),
            "vol_ma": pd.Series(volume).rolling(20, min_periods=10).mean().values,
        }

        signal_array = emit_signals(
            indicator_score,
            base_indicator["signal_type"],
            base_indicator["signal_params"],
            base_indicator["trade_direction"])

        # Phase 1 — Baseline
        base_trades = run_simulation(indicator_score, candles, signal_array,
                                     config, reference_exit, indicator_cache)
        base_metrics = calculate_metrics(base_trades)
        emit(f"Baseline N={base_metrics.get('N', 0)} "
             f"PF={base_metrics.get('PF', 0)} "
             f"Exp={base_metrics.get('Exp_bps', 0)}")

        if base_metrics.get("N", 0) < 5:
            return {
                "symbol": symbol, "status": "insufficient_signals",
                "baseline": base_metrics, "certification": "REJECTED",
            }, []

        # Phase 2 — Exit optimization
        emit("Grid search exits...")
        gs = optimize_exit_parameters(indicator_score, candles, signal_array,
                                       config, indicator_cache, reference_exit)

        final_trades = gs.get("final_trades", base_trades)
        final_metrics = gs.get("final_metrics", base_metrics)
        if not final_metrics:
            final_metrics = base_metrics

        # Phase 3 — Analytics
        hourly = metrics_by_hour(final_trades)
        sessions = metrics_by_session(final_trades)
        dow = metrics_by_weekday(final_trades)
        vol_an = metrics_by_volume_regime(final_trades)
        vola_an = metrics_by_volatility_regime(final_trades)
        lev_an = simulate_leverage(final_trades,
                                   config["market_analytics"]["leverage_levels"])

        certification = classify_certification(final_metrics, config)

        report = {
            "symbol": symbol, "status": "ok",
            "n_bars": len(candles),
            "baseline": base_metrics,
            "grid_search": {
                "sl_best": gs.get("sl_best"),
                "tp_best": gs.get("tp_best"),
                "be_best": gs.get("be_best"),
                "trail_best": gs.get("trail_best"),
                "final_config": gs.get("final_config"),
                "final_metrics": final_metrics,
            },
            "analytics": {
                "hourly": hourly, "sessions": sessions, "dow": dow,
                "volume": vol_an, "volatility": vola_an, "leverage": lev_an,
            },
            "certification": certification,
        }
        emit(f"✅ Final N={final_metrics.get('N', 0)} "
             f"PF={final_metrics.get('PF', 0)} → {certification}")
        return report, final_trades

    except Exception as exc:
        emit(f"❌ {symbol}: {exc}")
        return {
            "symbol": symbol, "status": "error",
            "error": str(exc), "traceback": traceback.format_exc(),
        }, []


# ══════════════════════════════════════════════════════════════════════════
#  MASTER ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
def run_master_analysis(config, symbols_override=None):
    banner("DAPS Ω — MASTER LABORATORY")
    t0 = time.time()

    universe = config["market_universe"]
    if symbols_override:
        symbols = symbols_override
    elif universe.get("discover_automatically"):
        emit("Discovering top assets...")
        symbols = discover_top_volume_assets(universe["top_volume_n"])
        if len(symbols) < 10:
            symbols = universe.get("fallback_tickers", symbols)
        emit(f"Top {len(symbols)}: {symbols[:15]}...")
    else:
        symbols = universe["fallback_tickers"]

    days = universe.get("primary_days", 90)
    emit(f"Loading {len(symbols)} assets, {days} days")
    data = fetch_universe_parallel(symbols, days)
    if not data:
        emit("❌ No data loaded")
        return None
    emit(f"✅ {len(data)} assets loaded")

    base_indicator = config["base_indicator"]
    reference_exit = base_indicator.get("reference_exit", {
        "stop_loss_mode": "atr", "stop_loss_value": 2.5,
        "take_profit_mode": "rr", "take_profit_value": 2.5,
        "breakeven_trigger": None, "breakeven_shift": 0.0,
        "trail_trigger": None, "trail_gap": None,
        "max_hold_bars": 60,
    })

    per_asset = {}
    trade_ledgers = {}

    for idx, (sym, candles) in enumerate(data.items()):
        banner(f"[{idx+1}/{len(data)}] {sym}")
        report, trades = analyze_symbol(sym, candles, config,
                                        base_indicator, reference_exit)
        per_asset[sym] = report
        trade_ledgers[sym] = trades

    banner("RANKING & CERTIFICATION")
    ranking = rank_assets(per_asset, config)
    for r in ranking[:10]:
        emit(f"  #{r['rank']} {r['symbol']:8s} comp={r['composite']:.3f} "
             f"PF={r['PF']} Exp={r['Exp_bps']} → {r['certification']}")

    reports = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "symbols": list(data.keys()), "n_assets": len(per_asset),
            "days": days, "runtime_sec": round(time.time() - t0, 1),
        },
        "ranking": ranking,
        "per_asset": per_asset,
        "ledger_counts": {s: len(t) for s, t in trade_ledgers.items()},
    }

    save_artifacts(reports, per_asset, trade_ledgers, config)
    banner("COMPLETE")
    emit(f"Total time: {time.time() - t0:.1f}s")
    return reports


# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def run_self_test():
    print("DAPS Ω Master Lab — self-test...")
    np.random.seed(SEED)
    n = 1000
    t0 = pd.Timestamp("2026-01-01")
    base = 100 + np.cumsum(np.random.randn(n) * 0.1)
    candles = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": base + np.random.randn(n) * 0.05,
        "high": base + np.abs(np.random.randn(n) * 0.5),
        "low": base - np.abs(np.random.randn(n) * 0.5),
        "close": base,
        "volume": np.abs(np.random.randn(n) * 1000) + 500,
    })

    config = {
        "base_indicator": {
            "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                              "weakness": 0.2, "structure": 0.2},
            "score_lookbacks": {"roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21,
                                "ema_slow": 50, "rsi": 14, "macd": [12, 26, 9],
                                "atr": 14, "volume_ma": 20, "vwap_ma": 20,
                                "high_low": 50},
            "score_normalization": {"zscore_window": 500,
                                    "zscore_min_periods": 100,
                                    "tanh_scale": 0.7},
        },
        "trading_costs": {"commission_basis_points": 10.0,
                          "slippage_basis_points": 5.0,
                          "spread_basis_points": 5.0,
                          "initial_capital": 10000.0,
                          "risk_per_position": 0.01},
    }

    score, _ = build_indicator_score(candles, config)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))

    signals = emit_signals(score, "level", {"threshold": 80}, "short")
    assert signals.shape[0] == n

    exit_plan = {
        "stop_loss_mode": "atr", "stop_loss_value": 2.5,
        "take_profit_mode": "rr", "take_profit_value": 2.5,
        "breakeven_trigger": None, "breakeven_shift": 0.0,
        "trail_trigger": None, "trail_gap": None,
        "max_hold_bars": 60,
    }
    trades = run_simulation(score, candles, signals, config, exit_plan)
    assert isinstance(trades, list)
    if trades:
        metrics = calculate_metrics(trades)
        assert "PF" in metrics

    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    print(f"  Trades: {len(trades)}")
    print("✅ PASSED")


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DAPS Ω Master Lab")
    parser.add_argument("--config", default="daps_omega_lab.yml",
                        help="Config YAML path")
    parser.add_argument("--symbols", help="Override symbols (comma-separated)")
    parser.add_argument("--days", type=int, help="Override primary days")
    parser.add_argument("--test", action="store_true", help="Run self-test")
    args = parser.parse_args()

    if args.test:
        run_self_test()
        return

    config = read_config(args.config) if Path(args.config).exists() else {}
    if args.days:
        config.setdefault("market_universe", {})["primary_days"] = args.days
    symbols = args.symbols.split(",") if args.symbols else None

    try:
        run_master_analysis(config, symbols_override=symbols)
    except Exception as exc:
        print(f"\n❌ FATAL: {exc}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
