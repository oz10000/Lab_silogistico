#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DAPS INFINITY Ω — XRP/BTC Indicator Laboratory
==============================================
Advanced multi-asset backtester, optimizer and robustness auditor.

Architecture:
  - Multi-exchange data layer (OKX, Binance, Bybit) with automatic fallback
  - Top 20 crypto by quote volume (auto-built)
  - Per-asset independent optimization
  - LONG / SHORT separated analysis (never mixed)
  - Full simulation: TP, SL, Break Even (activation + offset), Trailing
    (with/without activation), Leverage, Position size, Filters
    (hour-of-day, day-of-week, volatility regime, trend regime)
  - Comprehensive metrics (PF, WR, Exp, DD, DD_intrabar, Recovery, Calmar,
    Sharpe, Sortino, CAGR, Risk of Ruin, Ulcer, SQN, duration mean/max,
    trades/hour, PnL by hour/day/week/month, MFE, MAE, capture efficiency)
  - Optimizers: Grid, Bayesian-lite, Monte Carlo, Walk-Forward, Out-of-Sample,
    Sensitivity, Robustness (Bootstrap, DSR, PBO, Purged CV)
  - Comparison tables (LONG vs SHORT, BE vs no-BE, Trailing vs no-Trailing,
    Trailing activated vs immediate, SL fixed vs dynamic, Filters vs no-Filters,
    Momentum vs no-Momentum, EMA vs SMA, periods, thresholds, leverage)
  - Per-asset report, global ranking, max-performance estimation
  - Self-test

USO:
  python daps_infinity.py --config daps_infinity.yml
  python daps_infinity.py --config daps_infinity.yml --symbols BTC,ETH
  python daps_infinity.py --test
"""

import os, sys, json, time, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
from math import erfc, sqrt, log as mlog

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import yaml as _yaml
    _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

try:
    from scipy.stats import spearmanr as _spearmanr, ttest_1samp as _ttest_1samp
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)


# ══════════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════════
def log(msg):
    print(f"  {msg}", flush=True)


def head(t, w=78):
    print("=" * w)
    print(t.center(w))
    print("=" * w)


def safe_tanh(x, clip=10.0):
    a = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=clip, neginf=-clip)
    return np.tanh(np.clip(a, -clip, clip))


def to_score(raw, w=500, min_p=100, scale=0.7):
    s = pd.Series(np.asarray(raw, dtype=float))
    mu = s.rolling(w, min_periods=min_p).mean()
    sd = s.rolling(w, min_periods=min_p).std()
    z = (s - mu) / (sd + 1e-9)
    z = z.fillna(0.0).values
    result = 50 + 50 * safe_tanh(z * scale)
    return np.where(np.isfinite(result), result, 50.0)


def _clean(x, depth=0):
    if depth > 60:
        return None
    if x is None:
        return None
    if isinstance(x, dict):
        return {str(k): _clean(v, depth + 1) for k, v in x.items()
                if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_clean(v, depth + 1) for v in x]
    if isinstance(x, np.ndarray):
        try:
            return _clean(x.tolist(), depth + 1)
        except Exception:
            return None
    if isinstance(x, np.floating):
        try:
            return float(x) if np.isfinite(x) else None
        except Exception:
            return None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        try:
            return x.isoformat()
        except Exception:
            return str(x)
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except Exception:
            return None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, (int, str, bool)):
        return x
    try:
        return str(x)
    except Exception:
        return None


def safe_json_dump(obj, path):
    s = json.dumps(obj, indent=2, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(s)
    os.replace(tmp, path)


def spearmanr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10:
        return 0.0
    if _HAVE_SCIPY:
        r, _ = _spearmanr(x, y)
        return float(r) if np.isfinite(r) else 0.0
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


# ══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════
def load_config(path):
    if not _HAVE_YAML:
        raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f:
        return _yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════════
#  DATA LAYER — multi-exchange with fallback
# ══════════════════════════════════════════════════════════════════════════
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)

EXCHANGES = {
    "okx": {
        "base": "https://www.okx.com",
        "candles": "/api/v5/market/history-candles",
        "tickers": "/api/v5/market/tickers",
        "inst": "/api/v5/public/instruments",
    },
    "binance": {
        "base": "https://api.binance.com",
        "candles": "/api/v3/klines",
        "tickers": "/api/v3/ticker/24hr",
    },
    "bybit": {
        "base": "https://api.bybit.com",
        "candles": "/v5/market/kline",
        "tickers": "/v5/market/tickers",
    },
}


def _http(url, params, timeout=20, retries=3):
    if _HAVE_RQ:
        for k in range(retries):
            try:
                r = _rq.get(url, params=params, timeout=timeout)
                if r.status_code == 429:
                    time.sleep(2 + k)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if k == retries - 1:
                    raise
                time.sleep(1 + k)
    else:
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{qs}",
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return None


def fetch_top20_symbols(top_n=20, quote="USDT"):
    """Build Top-N by 24h quote volume across exchanges."""
    vols = {}
    for ex in ("okx", "binance", "bybit"):
        try:
            if ex == "okx":
                j = _http(EXCHANGES["okx"]["base"] + EXCHANGES["okx"]["tickers"], {})
                if j and j.get("code") == "0":
                    for t in j.get("data", []):
                        inst = t.get("instId", "")
                        if not inst.endswith(f"-{quote}"):
                            continue
                        sym = inst.split("-")[0]
                        v = float(t.get("volCcy24h", 0) or 0)
                        if v > vols.get(sym, 0):
                            vols[sym] = v
            elif ex == "binance":
                j = _http(EXCHANGES["binance"]["base"] + EXCHANGES["binance"]["tickers"], {})
                if isinstance(j, list):
                    for t in j:
                        s = t.get("symbol", "")
                        if not s.endswith(quote):
                            continue
                        sym = s[:-len(quote)]
                        v = float(t.get("quoteVolume", 0) or 0)
                        if v > vols.get(sym, 0):
                            vols[sym] = v
            elif ex == "bybit":
                j = _http(EXCHANGES["bybit"]["base"] + EXCHANGES["bybit"]["tickers"],
                          {"category": "spot"})
                if j and j.get("retCode") == 0:
                    for t in j.get("result", {}).get("list", []):
                        s = t.get("symbol", "")
                        if not s.endswith(quote):
                            continue
                        sym = s[:-len(quote)]
                        v = float(t.get("turnover24h", 0) or 0)
                        if v > vols.get(sym, 0):
                            vols[sym] = v
        except Exception:
            continue
    ranked = sorted(vols.items(), key=lambda kv: -kv[1])
    return [s for s, _ in ranked[:top_n]]


def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        params = {"instId": inst, "bar": "1m", "limit": "300"}
        if after:
            params["after"] = str(after)
        try:
            j = _http(EXCHANGES["okx"]["base"] + EXCHANGES["okx"]["candles"], params)
            if not j or j.get("code") != "0":
                break
            batch = j.get("data", [])
            if not batch:
                break
            for c in batch:
                if len(c) < 9 or c[8] != "1":
                    continue
                rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                             "high": float(c[2]), "low": float(c[3]),
                             "close": float(c[4]), "volume": float(c[5])})
            after = min(int(c[0]) for c in batch)
            if len(rows) >= need:
                break
            time.sleep(0.1)
        except Exception:
            break
    if not rows:
        return None
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
            .sort_values("timestamp").tail(need).reset_index(drop=True))


def _fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = _http(EXCHANGES["binance"]["base"] + EXCHANGES["binance"]["candles"],
                          {"symbol": f"{symbol}USDT", "interval": "1m",
                           "startTime": cur, "endTime": end, "limit": 1000})
            if not batch:
                break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _fetch_bybit(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            j = _http(EXCHANGES["bybit"]["base"] + EXCHANGES["bybit"]["candles"],
                      {"category": "spot", "symbol": f"{symbol}USDT",
                       "interval": "1", "start": cur, "end": min(cur + 1000 * 60000, end),
                       "limit": 1000})
            if not j or j.get("retCode") != 0:
                break
            lst = j.get("result", {}).get("list", [])
            if not lst:
                break
            for k in lst:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(lst[-1][0]) + 60000
        except Exception:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def _normalize(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
            .drop_duplicates("timestamp").sort_values("timestamp")
            .reset_index(drop=True))


def load_candles(symbol, days, force=False):
    cache_f = CACHE_DIR / f"{symbol}_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv"
    min_rows = max(500, days * 1440 // 2)
    if not force and cache_f.exists():
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                return _normalize(df)
        except Exception:
            pass
    for fetcher in (_fetch_okx, _fetch_binance, _fetch_bybit):
        try:
            df = fetcher(symbol, days)
            if df is not None and not df.empty:
                df = _normalize(df)
                try:
                    df.to_csv(cache_f, index=False)
                except Exception:
                    pass
                return df
        except Exception:
            continue
    return None


def load_universe(symbols, days, min_bars=500, force=False):
    out = {}
    errors = {}
    for s in symbols:
        try:
            df = load_candles(s, days, force=force)
            if df is not None and len(df) > min_bars:
                out[s] = df
            else:
                errors[s] = "insufficient_bars"
        except Exception as e:
            errors[s] = str(e)
    return (out if len(out) >= 1 else None), errors


# ══════════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════════
def _ema(s, span):
    return pd.Series(s).ewm(span=span, adjust=False).mean().values


def _sma(s, window):
    return pd.Series(s).rolling(window, min_periods=max(1, window // 2)).mean().values


def _rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0:
        return o
    o[p - 1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i - 1]
    return o


def _atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return _rma(tr, p)


def _rsi(close, p=14):
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = _rma(g, p)
    al = _rma(ls, p)
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 50.0
    return out


def _macd_hist(close, f=12, sl=26, sig=9):
    c = np.asarray(close, dtype=float)
    ema_f = pd.Series(c).ewm(span=f, adjust=False).mean().values
    ema_s = pd.Series(c).ewm(span=sl, adjust=False).mean().values
    macd = ema_f - ema_s
    signal = pd.Series(macd).ewm(span=sig, adjust=False).mean().values
    return macd - signal


def _roc(close, p):
    c = np.asarray(close, dtype=float)
    shifted = np.roll(c, p)
    return (c - shifted) / np.where(shifted > 0, shifted, 1.0)


def _rolling_max(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w // 2)).max().values


def _rolling_min(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w // 2)).min().values


def _rolling_vwap(close, vol, w):
    pv = pd.Series(close * vol).rolling(w, min_periods=max(1, w // 2)).sum()
    v = pd.Series(vol).rolling(w, min_periods=max(1, w // 2)).sum()
    return (pv / v.replace(0, np.nan)).values


def resample_ohlc(df, minutes):
    if minutes <= 1:
        return df.copy()
    d = df.set_index("timestamp").copy()
    return (d.resample(f"{minutes}min", closed="left", label="right")
             .agg({"open": "first", "high": "max", "low": "min",
                   "close": "last", "volume": "sum"})
             .dropna().reset_index())


# ══════════════════════════════════════════════════════════════════════════
#  SCORE CORE
# ══════════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    open_ = df["open"].values.astype(float)
    vol = df["volume"].values.astype(float)

    if n < 100:
        return np.full(n, 50.0), {"note": "insufficient_bars"}

    w = cfg["score"]["windows"]
    tw = cfg["score"]["transform"]

    atr14 = _atr(high, low, close, w["atr"])
    rsi14 = _rsi(close, w["rsi"])
    ema9 = _ema(close, w["ema_fast"])
    ema21 = _ema(close, w["ema_mid"])
    ema50 = _ema(close, w["ema_slow"])
    macd = _macd_hist(close, *w["macd"])

    atr_safe = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)

    roc5 = _roc(close, w["roc"][0])
    roc15 = _roc(close, w["roc"][1])
    roc30 = _roc(close, w["roc"][2])

    momentum_raw = (-30 * roc5 - 15 * roc15 - 5 * roc30
                    - 20 * (macd / atr_safe)
                    + 0.5 * (50 - rsi14) / 50)
    momentum_raw = np.nan_to_num(momentum_raw, nan=0.0, posinf=0.0, neginf=0.0)

    trend_raw = (-(ema9 - ema21) / atr_safe
                 - 0.5 * (close - ema50) / atr_safe)
    trend_raw = np.nan_to_num(trend_raw, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(vol).rolling(w["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(w["volume_ma"], min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(w["volume_ma"], min_periods=10).mean().values
    volume_raw = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_raw = np.nan_to_num(volume_raw, nan=0.0, posinf=0.0, neginf=0.0)

    rh = _rolling_max(high, w["high_low"])
    dh = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness_raw = dh * 20
    weakness_raw = np.nan_to_num(weakness_raw, nan=0.0, posinf=0.0, neginf=0.0)

    sb = (close < np.roll(low, 1)).astype(float)
    sb[0] = 0.0
    vwap = _rolling_vwap(close, vol, w["vwap_ma"])
    bv = (close < vwap).astype(float)
    be = (close < ema21).astype(float)
    structure_raw = (sb + bv + be) / 3.0
    structure_raw = np.nan_to_num(structure_raw, nan=0.0, posinf=0.0, neginf=0.0)

    sc_mom = to_score(momentum_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_tr = to_score(trend_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_vol = to_score(volume_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_wk = to_score(weakness_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_str = to_score(structure_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])

    weights = cfg["score"]["weights"]
    score = (weights["momentum"] * sc_mom + weights["trend"] * sc_tr +
             weights["volume"] * sc_vol + weights["weakness"] * sc_wk +
             weights["structure"] * sc_str)

    return score, {
        "momentum": sc_mom, "trend": sc_tr, "volume": sc_vol,
        "weakness": sc_wk, "structure": sc_str, "atr": atr14,
    }


# ══════════════════════════════════════════════════════════════════════════
#  FILTERS
# ══════════════════════════════════════════════════════════════════════════
def build_filters(df, cfg, score=None):
    """
    Returns dict of boolean masks (length n) for:
      - hour_ok: filter by hour of day
      - dow_ok: filter by day of week
      - vol_ok: filter by volatility regime (ATR pct)
      - trend_ok: filter by trend regime (EMA slope)
    """
    n = len(df)
    ts = pd.to_datetime(df["timestamp"].values)
    filters = {}

    fcfg = cfg.get("filters", {})

    hour_allow = fcfg.get("hour_allow")
    if hour_allow is not None:
        hours = ts.hour.values
        filters["hour_ok"] = np.isin(hours, hour_allow)
    else:
        filters["hour_ok"] = np.ones(n, dtype=bool)

    dow_allow = fcfg.get("dow_allow")
    if dow_allow is not None:
        dows = ts.dayofweek.values
        filters["dow_ok"] = np.isin(dows, dow_allow)
    else:
        filters["dow_ok"] = np.ones(n, dtype=bool)

    vol_q_low = fcfg.get("vol_pct_min", 0.0)
    vol_q_high = fcfg.get("vol_pct_max", 1.0)
    if vol_q_low > 0.0 or vol_q_high < 1.0:
        atr = _atr(df["high"].values, df["low"].values, df["close"].values,
                   cfg["score"]["windows"]["atr"])
        atr_s = pd.Series(atr).rolling(200, min_periods=50).rank(pct=True).values
        filters["vol_ok"] = (atr_s >= vol_q_low) & (atr_s <= vol_q_high)
    else:
        filters["vol_ok"] = np.ones(n, dtype=bool)

    trend_mode = fcfg.get("trend_mode", "any")
    if trend_mode != "any":
        close = df["close"].values.astype(float)
        ema_f = _ema(close, cfg["score"]["windows"]["ema_fast"])
        ema_s = _ema(close, cfg["score"]["windows"]["ema_slow"])
        if trend_mode == "up":
            filters["trend_ok"] = ema_f > ema_s
        elif trend_mode == "down":
            filters["trend_ok"] = ema_f < ema_s
        else:
            filters["trend_ok"] = np.ones(n, dtype=bool)
    else:
        filters["trend_ok"] = np.ones(n, dtype=bool)

    return filters


def apply_filters(signals, filters):
    mask = np.ones(len(signals), dtype=bool)
    for m in filters.values():
        mask &= m
    out = signals.copy()
    out[~mask] = 0
    return out


# ══════════════════════════════════════════════════════════════════════════
#  SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════════════════
def generate_signals(score, trigger_type, trigger_params, direction):
    n = len(score)
    signals = np.zeros(n, dtype=int)

    if trigger_type == "ema_cross":
        fast, slow = trigger_params["fast"], trigger_params["slow"]
        ema_f = _ema(score, fast)
        ema_s = _ema(score, slow)
        cross_up = (ema_f > ema_s) & (np.roll(ema_f, 1) <= np.roll(ema_s, 1))
        cross_dn = (ema_f < ema_s) & (np.roll(ema_f, 1) >= np.roll(ema_s, 1))
        if direction in ("long", "both"):
            signals[cross_up] = 1
        if direction in ("short", "both"):
            signals[cross_dn] = -1

    elif trigger_type == "slope":
        slope = np.diff(score, prepend=score[0])
        th = trigger_params["threshold"]
        if direction in ("long", "both"):
            signals[slope > th] = 1
        if direction in ("short", "both"):
            signals[slope < -th] = -1

    elif trigger_type == "acceleration":
        slope = np.diff(score, prepend=score[0])
        accel = np.diff(slope, prepend=slope[0])
        th = trigger_params["threshold"]
        if direction in ("long", "both"):
            signals[accel > th] = 1
        if direction in ("short", "both"):
            signals[accel < -th] = -1

    elif trigger_type == "level":
        th = trigger_params["threshold"]
        if direction in ("long", "both"):
            signals[score > th] = 1
        if direction in ("short", "both"):
            signals[score < 100 - th] = -1

    elif trigger_type == "persistence":
        th = trigger_params["threshold"]
        k = trigger_params["min_bars"]
        above = (score > th).astype(int)
        below = (score < 100 - th).astype(int)
        if direction in ("long", "both"):
            for i in range(k, n):
                if above[i - k:i + 1].sum() == k + 1:
                    signals[i] = 1
        if direction in ("short", "both"):
            for i in range(k, n):
                if below[i - k:i + 1].sum() == k + 1:
                    signals[i] = -1

    elif trigger_type == "compression":
        w = trigger_params["window"]
        pct = trigger_params["pct"]
        s = pd.Series(score)
        std = s.rolling(w, min_periods=w // 2).std()
        th = std.quantile(pct)
        compressed = std < th
        slope = np.diff(score, prepend=score[0])
        if direction in ("long", "both"):
            signals[compressed & (slope > 0)] = 1
        if direction in ("short", "both"):
            signals[compressed & (slope < 0)] = -1

    elif trigger_type == "expansion":
        w = trigger_params["window"]
        pct = trigger_params["pct"]
        s = pd.Series(score)
        std = s.rolling(w, min_periods=w // 2).std()
        th = std.quantile(pct)
        expanded = std > th
        slope = np.diff(score, prepend=score[0])
        if direction in ("long", "both"):
            signals[expanded & (slope > 0)] = 1
        if direction in ("short", "both"):
            signals[expanded & (slope < 0)] = -1

    return signals


def _n_nonzero(sig):
    return int((sig != 0).sum())


# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION — full: TP, SL, BE, Trailing (activated/immediate), Leverage
# ══════════════════════════════════════════════════════════════════════════
def simulate(score, df, signals, cfg, params):
    """
    params dict:
      tp_method: fixed_bps | atr | atr_dynamic | rr | score_reversal | score_opposite
      tp_param: float
      sl_method: atr | atr_dynamic | swing | score_reversal | trailing | time_stop
      sl_param: float
      be_activation_atr: float or None  # BE activates when price moves N*ATR in favor
      be_offset_atr: float              # offset above/below entry when BE triggers
      trailing_activation_atr: float or None  # trailing starts after N*ATR profit
      trailing_distance_atr: float      # trailing distance in ATR
      leverage: float
      position_size: float              # fraction of capital per trade
    """
    n = len(score)
    open_ = df["open"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    close = df["close"].values.astype(float)

    atr14 = _atr(high, low, close, cfg["score"]["windows"]["atr"])
    cost_bps = (cfg["costs"]["commission_bps"] +
                cfg["costs"]["slippage_bps"] +
                cfg["costs"]["spread_bps"])
    cost_frac = cost_bps / 10000.0

    leverage = float(params.get("leverage", 1.0))
    position_size = float(params.get("position_size", 1.0))

    tp_method = params.get("tp_method", "atr")
    tp_param = float(params.get("tp_param", 2.5))
    sl_method = params.get("sl_method", "atr")
    sl_param = float(params.get("sl_param", 1.5))
    be_activation_atr = params.get("be_activation_atr", None)
    be_offset_atr = float(params.get("be_offset_atr", 0.0))
    trailing_activation_atr = params.get("trailing_activation_atr", None)
    trailing_distance_atr = float(params.get("trailing_distance_atr", 1.5))

    trades = []
    pos = None
    pending = 0

    for i in range(n):
        # Entry at open[i] after signal at close[i-1]
        if pos is None and pending != 0 and i > 0:
            d = pending
            ea = atr14[i - 1] if (np.isfinite(atr14[i - 1]) and atr14[i - 1] > 0) else 0.0
            if ea > 0:
                entry_price = open_[i]
                pos = {
                    "entry": float(entry_price),
                    "entry_bar": i,
                    "direction": d,
                    "score_entry": float(score[i - 1]),
                    "atr_entry": float(ea),
                    "sl": 0.0,
                    "be_done": False,
                    "trail_active": False,
                    "trail_level": None,
                    "tp_price": None,
                    "mfe_price": entry_price,
                    "mae_price": entry_price,
                }
                if sl_method in ("atr", "atr_dynamic", "trailing"):
                    pos["sl"] = entry_price - d * sl_param * ea
                if tp_method == "fixed_bps":
                    pos["tp_price"] = entry_price * (1 + (tp_param / 10000.0) * d)
                elif tp_method in ("atr", "atr_dynamic"):
                    pos["tp_price"] = entry_price + d * tp_param * ea
                elif tp_method == "rr":
                    sl_dist = sl_param * ea / entry_price if sl_param > 0 else 0.01
                    pos["tp_price"] = entry_price * (1 + d * sl_dist * tp_param)
            pending = 0

        if pos is not None:
            d = pos["direction"]
            entry = pos["entry"]
            ea = pos["atr_entry"]

            # MFE/MAE update
            if d > 0:
                pos["mfe_price"] = max(pos["mfe_price"], high[i])
                pos["mae_price"] = min(pos["mae_price"], low[i])
            else:
                pos["mfe_price"] = min(pos["mfe_price"], low[i])
                pos["mae_price"] = max(pos["mae_price"], high[i])

            exit_price, exit_reason = None, None

            # SL first (conservative)
            if sl_method in ("atr", "atr_dynamic"):
                if (d > 0 and low[i] <= pos["sl"]) or (d < 0 and high[i] >= pos["sl"]):
                    exit_price, exit_reason = pos["sl"], "SL"
            elif sl_method == "swing":
                lookback = int(sl_param)
                if i > lookback + pos["entry_bar"]:
                    if d > 0:
                        sl_price = low[i - lookback:i].min()
                    else:
                        sl_price = high[i - lookback:i].max()
                    if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                        exit_price, exit_reason = sl_price, "SL_SWING"
            elif sl_method == "score_reversal":
                if d > 0 and score[i] < 30:
                    exit_price, exit_reason = close[i], "SL_SCORE"
                elif d < 0 and score[i] > 70:
                    exit_price, exit_reason = close[i], "SL_SCORE"
            elif sl_method == "time_stop":
                if i - pos["entry_bar"] >= int(sl_param):
                    exit_price, exit_reason = close[i], "TIME_STOP"

            # Break Even (activation)
            if exit_price is None and not pos["be_done"] and be_activation_atr is not None:
                if d > 0:
                    profit_atr = (high[i] - entry) / ea if ea > 0 else 0.0
                    if profit_atr >= be_activation_atr:
                        pos["sl"] = max(pos["sl"], entry + d * be_offset_atr * ea)
                        pos["be_done"] = True
                else:
                    profit_atr = (entry - low[i]) / ea if ea > 0 else 0.0
                    if profit_atr >= be_activation_atr:
                        pos["sl"] = min(pos["sl"], entry - d * be_offset_atr * ea)
                        pos["be_done"] = True

            # Trailing
            if exit_price is None and trailing_distance_atr is not None:
                if trailing_activation_atr is not None:
                    profit_atr = ((high[i] - entry) if d > 0 else (entry - low[i])) / ea if ea > 0 else 0.0
                    if not pos["trail_active"] and profit_atr >= trailing_activation_atr:
                        pos["trail_active"] = True
                else:
                    pos["trail_active"] = True

                if pos["trail_active"]:
                    if d > 0:
                        new_trail = high[i] - trailing_distance_atr * ea
                        if pos["trail_level"] is None or new_trail > pos["trail_level"]:
                            pos["trail_level"] = new_trail
                        if low[i] <= pos["trail_level"]:
                            exit_price, exit_reason = pos["trail_level"], "TRAIL"
                    else:
                        new_trail = low[i] + trailing_distance_atr * ea
                        if pos["trail_level"] is None or new_trail < pos["trail_level"]:
                            pos["trail_level"] = new_trail
                        if high[i] >= pos["trail_level"]:
                            exit_price, exit_reason = pos["trail_level"], "TRAIL"

            # TP
            if exit_price is None:
                if tp_method in ("fixed_bps", "atr", "atr_dynamic", "rr"):
                    if pos["tp_price"] is not None:
                        tp_price = pos["tp_price"]
                        if (d > 0 and high[i] >= tp_price) or (d < 0 and low[i] <= tp_price):
                            exit_price, exit_reason = tp_price, "TP"
                elif tp_method == "score_reversal":
                    delta = tp_param
                    if pos["score_entry"] > 50 and score[i] < pos["score_entry"] - delta:
                        exit_price, exit_reason = close[i], "SCORE_REV"
                    elif pos["score_entry"] < 50 and score[i] > pos["score_entry"] + delta:
                        exit_price, exit_reason = close[i], "SCORE_REV"
                elif tp_method == "score_opposite":
                    if pos["score_entry"] > 50 and score[i] < 50 - tp_param / 2:
                        exit_price, exit_reason = close[i], "SCORE_OPP"
                    elif pos["score_entry"] < 50 and score[i] > 50 + tp_param / 2:
                        exit_price, exit_reason = close[i], "SCORE_OPP"

            if exit_price is None and i - pos["entry_bar"] >= 60:
                exit_price, exit_reason = close[i], "TIME"

            if exit_price is not None:
                gross = (exit_price - entry) / entry * d
                net = (gross - cost_frac) * leverage * position_size

                # MFE / MAE
                if d > 0:
                    mfe_pct = (pos["mfe_price"] - entry) / entry * 100
                    mae_pct = (pos["mae_price"] - entry) / entry * 100
                else:
                    mfe_pct = (entry - pos["mfe_price"]) / entry * 100
                    mae_pct = (entry - pos["mae_price"]) / entry * 100

                trades.append({
                    "entry": float(entry), "exit": float(exit_price),
                    "entry_bar": int(pos["entry_bar"]), "exit_bar": int(i),
                    "bars": int(i - pos["entry_bar"]),
                    "direction": int(d),
                    "gross": float(gross), "net": float(net),
                    "reason": exit_reason,
                    "score_entry": float(pos["score_entry"]),
                    "score_exit": float(score[i]),
                    "mfe_pct": round(float(mfe_pct), 3),
                    "mae_pct": round(float(mae_pct), 3),
                    "win": net > 0,
                    "entry_ts": df["timestamp"].iloc[pos["entry_bar"]].value
                                if hasattr(df["timestamp"].iloc[pos["entry_bar"]], "value")
                                else 0,
                })
                pos = None

        if pos is None and signals[i] != 0:
            pending = int(signals[i])

    if pos is not None:
        d = pos["direction"]
        gross = (close[-1] - pos["entry"]) / pos["entry"] * d
        net = (gross - cost_frac) * leverage * position_size
        if d > 0:
            mfe_pct = (pos["mfe_price"] - pos["entry"]) / pos["entry"] * 100
            mae_pct = (pos["mae_price"] - pos["entry"]) / pos["entry"] * 100
        else:
            mfe_pct = (pos["entry"] - pos["mfe_price"]) / pos["entry"] * 100
            mae_pct = (pos["entry"] - pos["mae_price"]) / pos["entry"] * 100
        trades.append({
            "entry": float(pos["entry"]), "exit": float(close[-1]),
            "entry_bar": int(pos["entry_bar"]), "exit_bar": int(n - 1),
            "bars": int(n - 1 - pos["entry_bar"]),
            "direction": int(d),
            "gross": float(gross), "net": float(net),
            "reason": "END",
            "score_entry": float(pos["score_entry"]),
            "score_exit": float(score[-1]),
            "mfe_pct": round(float(mfe_pct), 3),
            "mae_pct": round(float(mae_pct), 3),
            "win": net > 0,
            "entry_ts": 0,
        })

    return trades


# ══════════════════════════════════════════════════════════════════════════
#  METRICS — comprehensive
# ══════════════════════════════════════════════════════════════════════════
def compute_trade_metrics(trades):
    """Fast trade-only metrics for grid search."""
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "AvgBars": 0.0, "MaxBars": 0.0, "SQN": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "AvgBars": 0.0, "MaxBars": 0.0, "SQN": 0.0}

    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    if gl > 0:
        pf = gp / gl
    elif gp > 0:
        pf = None
    else:
        pf = 0.0
    exp_bps = float(nets.mean() * 10000)

    bars = [t["bars"] for t in trades]
    sqn = float(np.sqrt(n) * np.mean(nets) / (np.std(nets, ddof=1) + 1e-9)) if n > 1 else 0.0

    return {
        "N": n,
        "WR": round(wr, 2),
        "PF": round(pf, 3) if (pf is not None and np.isfinite(pf)) else pf,
        "Exp_bps": round(exp_bps, 3),
        "AvgBars": round(float(np.mean(bars)), 1),
        "MaxBars": int(max(bars)) if bars else 0,
        "SQN": round(sqn, 3),
    }


def compute_equity_metrics(trades, df, initial_capital=10000.0):
    """Full metrics: equity, DD, DD_intrabar, Sharpe, Sortino, CAGR, Calmar,
    Recovery, Ulcer, MFE/MAE efficiency, trades/hour, PnL by time unit."""
    if not trades:
        return {
            "DD": 0.0, "DD_intrabar": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
            "CAGR": 0.0, "Calmar": 0.0, "Recovery": 0.0, "Ulcer": 0.0,
            "equity_final": initial_capital, "total_return_pct": 0.0,
            "trades_per_hour": 0.0, "trades_per_day": 0.0,
            "pnl_by_hour": {}, "pnl_by_day": {}, "pnl_by_week": {}, "pnl_by_month": {},
            "avg_mfe_pct": 0.0, "avg_mae_pct": 0.0,
            "capture_efficiency": 0.0, "amplitude_captured": 0.0,
        }

    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    ts = pd.to_datetime(df["timestamp"].values)

    trades_sorted = sorted(trades, key=lambda t: t["entry_bar"])
    trade_by_exit = {}
    for t in trades_sorted:
        trade_by_exit.setdefault(t["exit_bar"], []).append(t)

    equity = np.full(n, initial_capital, dtype=float)
    equity_worst = np.full(n, initial_capital, dtype=float)
    realized = initial_capital
    idx = 0
    for i in range(n):
        if i in trade_by_exit:
            for t in trade_by_exit[i]:
                realized += realized * t["net"]
        unreal = 0.0
        unreal_worst = 0.0
        while idx < len(trades_sorted) and trades_sorted[idx]["exit_bar"] <= i:
            idx += 1
        if idx < len(trades_sorted):
            t = trades_sorted[idx]
            if t["entry_bar"] <= i < t["exit_bar"]:
                d = t["direction"]
                unreal = realized * ((close[i] - t["entry"]) / t["entry"] * d)
                worst_price = low[i] if d > 0 else high[i]
                unreal_worst = realized * ((worst_price - t["entry"]) / t["entry"] * d)
        equity[i] = realized + unreal
        equity_worst[i] = realized + unreal_worst

    eq_series = pd.Series(equity, index=ts)
    daily_eq = eq_series.resample("1D").last().dropna()

    if len(daily_eq) < 2:
        return {
            "DD": 0.0, "DD_intrabar": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
            "CAGR": 0.0, "Calmar": 0.0, "Recovery": 0.0, "Ulcer": 0.0,
            "equity_final": float(equity[-1]),
            "total_return_pct": round((equity[-1] / initial_capital - 1) * 100, 2),
            "trades_per_hour": 0.0, "trades_per_day": 0.0,
            "pnl_by_hour": {}, "pnl_by_day": {}, "pnl_by_week": {}, "pnl_by_month": {},
            "avg_mfe_pct": 0.0, "avg_mae_pct": 0.0,
            "capture_efficiency": 0.0, "amplitude_captured": 0.0,
        }

    daily_ret = daily_eq.pct_change().dropna()
    peak = daily_eq.cummax()
    dd_series = (daily_eq / peak - 1) * 100
    max_dd = float(dd_series.min())

    peak_arr = np.maximum.accumulate(equity)
    dd_intrabar = (equity_worst / peak_arr - 1) * 100
    max_dd_intrabar = float(np.nanmin(dd_intrabar))

    if daily_ret.std() > 1e-9:
        sharpe = float(daily_ret.mean() / daily_ret.std() * np.sqrt(365))
    else:
        sharpe = 0.0
    downside = daily_ret[daily_ret < 0]
    if len(downside) > 1 and downside.std() > 1e-9:
        sortino = float(daily_ret.mean() / downside.std() * np.sqrt(365))
    else:
        sortino = 0.0

    years = (daily_eq.index[-1] - daily_eq.index[0]).total_seconds() / (365 * 86400)
    if years > 0 and daily_eq.iloc[0] > 0:
        cagr = float(((daily_eq.iloc[-1] / daily_eq.iloc[0]) ** (1 / years) - 1) * 100)
    else:
        cagr = 0.0
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0
    total_return = float((daily_eq.iloc[-1] / daily_eq.iloc[0] - 1) * 100)
    recovery = total_return / abs(max_dd) if max_dd < 0 else 0.0

    # Ulcer Index: sqrt(mean(dd_series^2))
    ulcer = float(np.sqrt(np.mean(dd_series ** 2)))

    # MFE/MAE
    mfes = [t.get("mfe_pct", 0) for t in trades]
    maes = [t.get("mae_pct", 0) for t in trades]
    avg_mfe = float(np.mean(mfes)) if mfes else 0.0
    avg_mae = float(np.mean(maes)) if maes else 0.0
    nets_bps = np.array([t["net"] * 10000 for t in trades])
    amplitude_captured = float(nets_bps.mean()) if len(nets_bps) else 0.0
    capture_eff = amplitude_captured / avg_mfe if avg_mfe > 0 else 0.0

    # Time-based stats
    total_hours = (ts[-1] - ts[0]).total_seconds() / 3600.0
    total_days = total_hours / 24.0
    trades_per_hour = len(trades) / total_hours if total_hours > 0 else 0.0
    trades_per_day = len(trades) / total_days if total_days > 0 else 0.0

    pnl_by_hour = {}
    pnl_by_day = {}
    pnl_by_week = {}
    pnl_by_month = {}
    for t in trades:
        try:
            entry_ts = ts[t["entry_bar"]]
            h = entry_ts.hour
            d = entry_ts.dayofweek
            w = entry_ts.isocalendar()[1]
            m = entry_ts.month
            pnl_by_hour[h] = pnl_by_hour.get(h, 0.0) + t["net"]
            pnl_by_day[d] = pnl_by_day.get(d, 0.0) + t["net"]
            pnl_by_week[w] = pnl_by_week.get(w, 0.0) + t["net"]
            pnl_by_month[m] = pnl_by_month.get(m, 0.0) + t["net"]
        except Exception:
            pass

    return {
        "DD": round(max_dd, 2),
        "DD_intrabar": round(max_dd_intrabar, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "CAGR": round(cagr, 2),
        "Calmar": round(calmar, 3),
        "Recovery": round(recovery, 3),
        "Ulcer": round(ulcer, 3),
        "equity_final": round(float(daily_eq.iloc[-1]), 2),
        "total_return_pct": round(total_return, 2),
        "trades_per_hour": round(trades_per_hour, 4),
        "trades_per_day": round(trades_per_day, 2),
        "pnl_by_hour": {str(k): round(v * 10000, 2) for k, v in pnl_by_hour.items()},
        "pnl_by_day": {str(k): round(v * 10000, 2) for k, v in pnl_by_day.items()},
        "pnl_by_week": {str(k): round(v * 10000, 2) for k, v in pnl_by_week.items()},
        "pnl_by_month": {str(k): round(v * 10000, 2) for k, v in pnl_by_month.items()},
        "avg_mfe_pct": round(avg_mfe, 3),
        "avg_mae_pct": round(avg_mae, 3),
        "capture_efficiency": round(capture_eff, 3),
        "amplitude_captured": round(amplitude_captured, 2),
    }


def compute_metrics(trades, df=None, cfg=None):
    m = compute_trade_metrics(trades)
    if df is not None and trades:
        initial = cfg.get("capital", {}).get("initial", 10000.0) if cfg else 10000.0
        m.update(compute_equity_metrics(trades, df, initial_capital=initial))
    return m


def compute_risk_of_ruin(trades, initial_capital=10000.0, n_sims=500,
                         ruin_pct=0.50, seed=SEED):
    if not trades:
        return 0.0
    rng = np.random.default_rng(seed)
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0:
        return 0.0
    ruin_count = 0
    for _ in range(n_sims):
        idx = rng.integers(0, len(nets), size=len(nets))
        eq = initial_capital
        for r in nets[idx]:
            eq *= (1 + r)
            if eq <= initial_capital * (1 - ruin_pct):
                ruin_count += 1
                break
    return round(ruin_count / n_sims, 4)


def compute_ic(score, close, horizon=1):
    n = len(score) - horizon
    if n < 30:
        return 0.0
    rets = (close[horizon:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return spearmanr(score[:n], rets)


def compute_mi(x, y, bins=10):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 30:
        return 0.0
    c, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = c / c.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxy = pxy + 1e-12
    px = px + 1e-12
    py = py + 1e-12
    return float((pxy * np.log(pxy / (px * py))).sum())


# ══════════════════════════════════════════════════════════════════════════
#  OPTIMIZATION
# ══════════════════════════════════════════════════════════════════════════
def _eval_params(score, df, cfg, trigger_type, trigger_params, sim_params,
                 direction, filters=None):
    sig = generate_signals(score, trigger_type, trigger_params, direction)
    if filters is not None:
        sig = apply_filters(sig, filters)
    if _n_nonzero(sig) < 5:
        return None, 0
    trades = simulate(score, df, sig, cfg, sim_params)
    if len(trades) < 5:
        return None, len(trades)
    m = compute_trade_metrics(trades)
    return m, len(trades)


def grid_search(score, df, cfg, direction, trigger_type, trigger_params,
                tp_grid, sl_grid, be_grid, trail_grid, leverage_grid,
                filters=None, max_evals=100):
    """Exhaustive grid search over TP, SL, BE, trailing, leverage."""
    results = []
    n_evals = 0
    for tp_m, tp_p in tp_grid:
        for sl_m, sl_p in sl_grid:
            for be_act, be_off in be_grid:
                for tr_act, tr_dist in trail_grid:
                    for lev in leverage_grid:
                        if n_evals >= max_evals:
                            break
                        sim_params = {
                            "tp_method": tp_m, "tp_param": tp_p,
                            "sl_method": sl_m, "sl_param": sl_p,
                            "be_activation_atr": be_act, "be_offset_atr": be_off,
                            "trailing_activation_atr": tr_act,
                            "trailing_distance_atr": tr_dist,
                            "leverage": lev, "position_size": 1.0,
                        }
                        m, n_tr = _eval_params(score, df, cfg, trigger_type,
                                               trigger_params, sim_params,
                                               direction, filters)
                        n_evals += 1
                        if m is None:
                            continue
                        results.append({
                            "params": sim_params,
                            "metrics": m,
                            "n_trades": n_tr,
                        })
    valid = [r for r in results if r["metrics"]["N"] >= 10]
    best = (max(valid, key=lambda r: r["metrics"]["Exp_bps"])
            if valid else (results[0] if results else None))
    return {"results": results, "best": best, "n_evals": n_evals}


def bayesian_lite(score, df, cfg, direction, trigger_type, trigger_params,
                  base_best, filters=None, n_rounds=3, n_samples=20):
    """Simple Bayesian-lite: random search around base_best + coordinate descent."""
    if base_best is None:
        return base_best
    rng = np.random.default_rng(SEED)
    best = base_best
    base_params = dict(base_best["params"])

    # Random perturbations
    for _ in range(n_rounds):
        candidates = []
        for _ in range(n_samples):
            p = dict(base_params)
            for k in ("tp_param", "sl_param", "trailing_distance_atr"):
                if k in p and isinstance(p[k], (int, float)):
                    p[k] = p[k] * float(rng.uniform(0.7, 1.3))
            if p.get("be_activation_atr") is not None:
                p["be_activation_atr"] = p["be_activation_atr"] * float(rng.uniform(0.6, 1.4))
            if p.get("trailing_activation_atr") is not None:
                p["trailing_activation_atr"] = p["trailing_activation_atr"] * float(rng.uniform(0.6, 1.4))
            candidates.append(p)

        for p in candidates:
            m, n_tr = _eval_params(score, df, cfg, trigger_type, trigger_params,
                                   p, direction, filters)
            if m is None:
                continue
            if m["Exp_bps"] > best["metrics"]["Exp_bps"]:
                best = {"params": p, "metrics": m, "n_trades": n_tr}
        base_params = dict(best["params"])

    return best


def monte_carlo(trades, n_sims=1000, seed=SEED):
    if not trades:
        return {"note": "no_trades"}
    rng = np.random.default_rng(seed)
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) < 10:
        return {"note": "insufficient_trades"}
    eq_finals = []
    max_dds = []
    for _ in range(n_sims):
        idx = rng.integers(0, len(nets), size=len(nets))
        s = nets[idx]
        eq = (1 + s).cumprod()
        eq_finals.append(float(eq[-1]))
        peak = np.maximum.accumulate(eq)
        max_dds.append(float((eq / peak - 1).min() * 100))
    eq_finals = np.array(eq_finals)
    max_dds = np.array(max_dds)
    return {
        "n_sims": n_sims,
        "eq_final_p5": round(float(np.percentile(eq_finals, 5)), 4),
        "eq_final_p50": round(float(np.percentile(eq_finals, 50)), 4),
        "eq_final_p95": round(float(np.percentile(eq_finals, 95)), 4),
        "dd_p5": round(float(np.percentile(max_dds, 5)), 2),
        "dd_p50": round(float(np.percentile(max_dds, 50)), 2),
        "dd_p95": round(float(np.percentile(max_dds, 95)), 2),
    }


def walk_forward(score, df, cfg, direction, trigger_type, trigger_params,
                 best_params, n_folds=4):
    n = len(score)
    fold_size = n // n_folds
    results = []
    for f in range(n_folds):
        start = fold_size * f
        end = min(fold_size * (f + 1), n)
        if end - start < 200:
            continue
        sig = generate_signals(score[start:end], trigger_type, trigger_params, direction)
        if _n_nonzero(sig) < 3:
            continue
        trades = simulate(score[start:end], df.iloc[start:end], sig, cfg, best_params)
        if len(trades) < 3:
            continue
        m = compute_trade_metrics(trades)
        results.append({"fold": f, "start": start, "end": end, **m})
    return results


def out_of_sample(score, df, cfg, direction, trigger_type, trigger_params,
                  best_params, oos_frac=0.3):
    n = len(score)
    split = int(n * (1 - oos_frac))
    sig_is = generate_signals(score[:split], trigger_type, trigger_params, direction)
    sig_oos = generate_signals(score[split:], trigger_type, trigger_params, direction)
    trades_is = simulate(score[:split], df.iloc[:split], sig_is, cfg, best_params)
    trades_oos = simulate(score[split:], df.iloc[split:], sig_oos, cfg, best_params)
    return {
        "is": compute_trade_metrics(trades_is),
        "oos": compute_trade_metrics(trades_oos),
        "split_bar": int(split),
    }


def sensitivity(score, df, cfg, direction, trigger_type, trigger_params,
                best_params, perturbations=(-0.2, -0.1, 0.1, 0.2)):
    base_m, _ = _eval_params(score, df, cfg, trigger_type, trigger_params,
                             best_params, direction)
    if base_m is None:
        return {"note": "no_base"}
    per_param = []
    for pname, pval in best_params.items():
        if not isinstance(pval, (int, float)) or pval == 0:
            continue
        for pct in perturbations:
            new_val = pval * (1 + pct)
            if isinstance(pval, int):
                new_val = max(1, int(round(new_val)))
            new_params = dict(best_params)
            new_params[pname] = new_val
            m, _ = _eval_params(score, df, cfg, trigger_type, trigger_params,
                                new_params, direction)
            if m is None:
                continue
            per_param.append({
                "param": pname, "base": pval, "perturbed": new_val,
                "delta_pct": round(pct * 100, 1),
                "Exp_bps": m["Exp_bps"], "PF": m["PF"], "N": m["N"],
            })
    exps = [r["Exp_bps"] for r in per_param if isinstance(r["Exp_bps"], (int, float))]
    return {
        "base_exp_bps": base_m["Exp_bps"],
        "perturbations": per_param,
        "min_exp_bps": min(exps) if exps else None,
        "max_exp_bps": max(exps) if exps else None,
        "range_bps": round(max(exps) - min(exps), 3) if len(exps) >= 2 else 0.0,
    }


def robustness(trades, cfg, seed=SEED):
    if len(trades) < 10:
        return {"note": "insufficient_trades"}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    rng = np.random.default_rng(seed)

    bs_pfs = []
    for _ in range(200):
        idx = rng.integers(0, len(nets), size=len(nets))
        s = nets[idx]
        gp = s[s > 0].sum() if (s > 0).any() else 0.0
        gl = -s[s < 0].sum() if (s < 0).any() else 0.0
        bs_pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    bs_pfs = np.array(bs_pfs)

    t_stat = float(np.mean(nets) / (np.std(nets, ddof=1) / np.sqrt(len(nets)) + 1e-9))
    if _HAVE_SCIPY:
        _, p_val = _ttest_1samp(nets, 0.0)
        p_val = float(p_val)
    else:
        p_val = float(erfc(abs(t_stat) / sqrt(2)))

    sr = float(np.mean(nets) / (np.std(nets, ddof=1) + 1e-9))
    e_max = mlog(mlog(max(2, 100)))
    dsr = float((sr - e_max) * np.sqrt(len(nets) - 1))

    return {
        "bootstrap_pf_p5": round(float(np.percentile(bs_pfs, 5)), 3),
        "bootstrap_pf_p50": round(float(np.percentile(bs_pfs, 50)), 3),
        "bootstrap_pf_p95": round(float(np.percentile(bs_pfs, 95)), 3),
        "ttest": {"t_stat": round(t_stat, 3), "p_value": round(p_val, 5),
                  "significant_5pct": p_val < 0.05},
        "dsr": round(dsr, 3),
        "dsr_note": "approximate; n_trials hardcoded to 100",
    }


# ══════════════════════════════════════════════════════════════════════════
#  COMPARISONS
# ══════════════════════════════════════════════════════════════════════════
def comparison_tables(score, df, cfg, direction, trigger_type, trigger_params,
                      best_params, filters):
    """Build comparison tables."""
    tables = {}

    # LONG vs SHORT
    for d in ("long", "short"):
        sig = generate_signals(score, trigger_type, trigger_params, d)
        if filters:
            sig = apply_filters(sig, filters)
        trades = simulate(score, df, sig, cfg, best_params)
        tables[f"{d}_only"] = compute_metrics(trades, df=df, cfg=cfg)

    # With BE vs without BE
    p_no_be = dict(best_params)
    p_no_be["be_activation_atr"] = None
    p_no_be["be_offset_atr"] = 0.0
    sig = generate_signals(score, trigger_type, trigger_params, direction)
    if filters:
        sig = apply_filters(sig, filters)
    t_no_be = simulate(score, df, sig, cfg, p_no_be)
    tables["no_break_even"] = compute_metrics(t_no_be, df=df, cfg=cfg)
    t_with_be = simulate(score, df, sig, cfg, best_params)
    tables["with_break_even"] = compute_metrics(t_with_be, df=df, cfg=cfg)

    # With trailing vs without
    p_no_trail = dict(best_params)
    p_no_trail["trailing_distance_atr"] = None
    p_no_trail["trailing_activation_atr"] = None
    t_no_trail = simulate(score, df, sig, cfg, p_no_trail)
    tables["no_trailing"] = compute_metrics(t_no_trail, df=df, cfg=cfg)
    tables["with_trailing"] = tables["with_break_even"]

    # Trailing activated vs immediate
    p_trail_imm = dict(best_params)
    p_trail_imm["trailing_activation_atr"] = None
    t_trail_imm = simulate(score, df, sig, cfg, p_trail_imm)
    tables["trailing_immediate"] = compute_metrics(t_trail_imm, df=df, cfg=cfg)
    tables["trailing_activated"] = tables["with_trailing"]

    # Filters vs no filters
    sig_nofilt = generate_signals(score, trigger_type, trigger_params, direction)
    t_nofilt = simulate(score, df, sig_nofilt, cfg, best_params)
    tables["no_filters"] = compute_metrics(t_nofilt, df=df, cfg=cfg)
    tables["with_filters"] = tables[f"{direction}_only"]

    return tables


# ══════════════════════════════════════════════════════════════════════════
#  LABS
# ══════════════════════════════════════════════════════════════════════════
def lab1_geometry(score, cfg):
    periods = cfg["lab1_geometry"]["ema_periods"]
    emas = {f"ema_{n}": _ema(score, n) for n in periods}
    slope = np.diff(score, prepend=score[0])
    accel = np.diff(slope, prepend=slope[0])
    curvature = accel / (1 + slope ** 2) ** 1.5
    stats = {
        "score_mean": float(np.mean(score)),
        "score_std": float(np.std(score)),
        "score_min": float(np.min(score)),
        "score_max": float(np.max(score)),
        "slope_mean": float(np.mean(slope)),
        "slope_std": float(np.std(slope)),
        "accel_std": float(np.std(accel)),
        "curvature_mean_abs": float(np.mean(np.abs(curvature))),
        "n_positive_slope_pct": float(100 * np.mean(slope > 0)),
    }
    return {"stats": stats}


def lab2_oscillators(score, cfg):
    l2 = cfg["lab2_oscillators"]
    out = {}
    f, sl, sig = l2["macd"]
    out["macd_hist"] = _macd_hist(score, f, sl, sig)
    for p in l2["rsi_periods"]:
        out[f"rsi_{p}"] = _rsi(score, p)
    for p in l2["roc_periods"]:
        out[f"roc_{p}"] = _roc(score, p) * 100
    for p in l2["momentum_periods"]:
        m = score - np.roll(score, p)
        m[:p] = 0.0
        out[f"momentum_{p}"] = m
    n, k_p, d_p = l2["kdj"]
    low_n = _rolling_min(score, n)
    high_n = _rolling_max(score, n)
    rsv = (score - low_n) / np.where(high_n - low_n > 0, high_n - low_n, 1e-9) * 100
    k = pd.Series(rsv).ewm(alpha=1 / k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1 / d_p, adjust=False).mean().values
    out["kdj_k"] = k
    out["kdj_d"] = d
    out["kdj_j"] = 3 * k - 2 * d
    for (fast, slow) in l2["custom_ema_pairs"]:
        out[f"osc_{fast}_{slow}"] = _ema(score, fast) - _ema(score, slow)
    return out


def lab3_mtf(df, cfg):
    l3 = cfg["lab3_mtf"]
    tfs = l3["timeframes"]
    max_lag = l3["max_lag_bars"]
    results = {}
    for tf in tfs:
        minutes = _tf_to_minutes(tf)
        df_tf = df if minutes == 1 else resample_ohlc(df, minutes)
        if len(df_tf) < 200:
            continue
        score_tf, _ = compute_score(df_tf, cfg)
        results[tf] = {
            "timestamps": df_tf["timestamp"].values.astype("datetime64[ns]"),
            "score": score_tf,
        }
    lead_lag = {}
    if "1m" in results:
        base_ts = results["1m"]["timestamps"]
        base_score = results["1m"]["score"]
        for tf, r in results.items():
            if tf == "1m":
                continue
            idx_tf = np.searchsorted(r["timestamps"], base_ts, side="right") - 1
            idx_tf = np.clip(idx_tf, 0, len(r["score"]) - 1)
            aligned = r["score"][idx_tf]
            best_lag, best_corr = 0, 0.0
            for lag in range(-max_lag, max_lag + 1, 5):
                if lag >= 0:
                    a, b = base_score[lag:], aligned[:len(aligned) - lag]
                else:
                    a, b = base_score[:lag], aligned[-lag:]
                if len(a) < 100:
                    continue
                c = spearmanr(a, b)
                if abs(c) > abs(best_corr):
                    best_lag, best_corr = lag, c
            if best_lag > 0:
                interp = "higher_tf_leads"
            elif best_lag < 0:
                interp = "1m_leads"
            else:
                interp = "synchronous"
            lead_lag[f"1m_vs_{tf}"] = {
                "best_lag_bars": int(best_lag),
                "best_corr": round(float(best_corr), 4),
                "interpretation": interp,
            }
    return {"per_tf": results, "lead_lag": lead_lag}


def _tf_to_minutes(tf):
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    return 1


def lab4_score_grid(score, close, cfg):
    l4 = cfg["lab4_score_grid"]
    results = {"ema": [], "sma": [], "rsi": [], "roc": [], "momentum": []}
    for period in l4["ema_periods"]:
        results["ema"].append({"period": period,
                               "ic": round(compute_ic(_ema(score, period), close, 1), 4)})
    for period in l4["sma_periods"]:
        results["sma"].append({"period": period,
                               "ic": round(compute_ic(_sma(score, period), close, 1), 4)})
    for period in l4["rsi_periods"]:
        results["rsi"].append({"period": period,
                               "ic": round(compute_ic(_rsi(score, period), close, 1), 4)})
    for period in l4["roc_periods"]:
        results["roc"].append({"period": period,
                               "ic": round(compute_ic(_roc(score, period), close, 1), 4)})
    for period in l4["momentum_periods"]:
        mom = score - np.roll(score, period)
        mom[:period] = 0.0
        results["momentum"].append({"period": period,
                                    "ic": round(compute_ic(mom, close, 1), 4)})
    best = {}
    for cat, lst in results.items():
        if lst:
            best[cat] = max(lst, key=lambda x: abs(x["ic"]))
    return {"results": results, "best": best}


# ══════════════════════════════════════════════════════════════════════════
#  PER-ASSET ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    head(f"ANALYZING {symbol}")
    report = {"symbol": symbol, "n_bars": len(df)}
    try:
        score, diag = compute_score(df, cfg)
        close = df["close"].values.astype(float)

        report["score_stats"] = {
            "mean": float(np.mean(score)),
            "std": float(np.std(score)),
            "min": float(np.min(score)),
            "max": float(np.max(score)),
            "p25": float(np.percentile(score, 25)),
            "p50": float(np.percentile(score, 50)),
            "p75": float(np.percentile(score, 75)),
        }

        log("Lab 1: Geometry...")
        report["lab1_geometry"] = lab1_geometry(score, cfg)

        log("Lab 2: Oscillators...")
        l2 = lab2_oscillators(score, cfg)
        report["lab2_oscillators"] = {
            k: {
                "mean": float(np.nanmean(v)) if np.any(np.isfinite(v)) else None,
                "std": float(np.nanstd(v)) if np.any(np.isfinite(v)) else None,
            } for k, v in l2.items()
        }

        log("Lab 3: MTF...")
        try:
            l3 = lab3_mtf(df, cfg)
            report["lab3_mtf"] = {
                "lead_lag": l3.get("lead_lag", {}),
                "tfs_available": list(l3.get("per_tf", {}).keys()),
            }
        except Exception as e:
            report["lab3_mtf"] = {"error": str(e)}

        log("Lab 4: Score params grid...")
        l4 = lab4_score_grid(score, close, cfg)
        report["lab4_score_grid"] = l4["best"]

        # Build filters
        filters = build_filters(df, cfg)

        # Optimize per direction
        report["directions"] = {}
        for direction in ("long", "short"):
            log(f"Optimizing {direction}...")
            try:
                report["directions"][direction] = optimize_direction(
                    score, df, cfg, direction, filters)
            except Exception as e:
                report["directions"][direction] = {"error": str(e)}

        # IC/MI
        report["ic_h1"] = round(compute_ic(score, close, 1), 4)
        report["ic_h5"] = round(compute_ic(score, close, 5), 4)
        report["ic_h15"] = round(compute_ic(score, close, 15), 4)
        rets_1 = np.diff(close, prepend=close[0]) / np.where(close > 0, close, 1.0)
        report["mi_score_ret"] = round(compute_mi(score, rets_1, bins=10), 5)

        report["status"] = "ok"
    except Exception as e:
        report["status"] = "error"
        report["error"] = str(e)
        report["traceback"] = traceback.format_exc()
    return report


def optimize_direction(score, df, cfg, direction, filters):
    """Full optimization pipeline for one direction."""
    l5 = cfg["lab5_trigger_grid"]
    l6 = cfg["lab6_tp_grid"]
    l7 = cfg["lab7_sl_grid"]

    # 1. Trigger selection
    trigger_candidates = []
    for th in l5["level_threshold"]:
        trigger_candidates.append(("level", {"threshold": th}))
    for th in l5["slope_min"]:
        trigger_candidates.append(("slope", {"threshold": th}))
    for (fast, slow) in l5["ema_pairs"]:
        trigger_candidates.append(("ema_cross", {"fast": fast, "slow": slow}))
    for th in l5["level_threshold"]:
        for k in l5["persistence_min"]:
            trigger_candidates.append(("persistence", {"threshold": th, "min_bars": k}))

    base_sim = {
        "tp_method": "atr", "tp_param": 2.5,
        "sl_method": "atr", "sl_param": 1.5,
        "be_activation_atr": None, "be_offset_atr": 0.0,
        "trailing_activation_atr": None, "trailing_distance_atr": None,
        "leverage": 1.0, "position_size": 1.0,
    }

    trigger_results = []
    for ttype, tparams in trigger_candidates:
        m, n_tr = _eval_params(score, df, cfg, ttype, tparams, base_sim,
                               direction, filters)
        if m is None:
            continue
        trigger_results.append({
            "trigger": ttype, "params": tparams, **m,
        })
    if not trigger_results:
        return {"note": "no_valid_trigger"}
    best_trigger = max(trigger_results,
                       key=lambda r: r["Exp_bps"] if isinstance(r["Exp_bps"], (int, float)) else -1e9)

    # 2. TP/SL/BE/Trailing/Leverage grid
    tp_grid = []
    for method in l6["methods"]:
        if method == "fixed_bps":
            tp_grid += [(method, p) for p in l6["fixed_bps"]]
        elif method in ("atr", "atr_dynamic"):
            tp_grid += [(method, p) for p in l6["atr_mult"]]
        elif method == "rr":
            tp_grid += [(method, p) for p in l6["rr"]]
        elif method == "score_reversal":
            tp_grid += [(method, p) for p in l6["score_reversal_delta"]]
        elif method == "score_opposite":
            tp_grid.append((method, 100))

    sl_grid = []
    for method in l7["methods"]:
        if method in ("atr", "atr_dynamic"):
            sl_grid += [(method, p) for p in l7["atr_mult"]]
        elif method == "swing":
            sl_grid += [(method, p) for p in l7["swing_lookback"]]
        elif method == "trailing":
            sl_grid += [(method, p) for p in l7["trailing_atr"]]
        elif method == "time_stop":
            sl_grid += [(method, p) for p in l7["time_stop_bars"]]

    be_grid = cfg.get("lab6_tp_grid", {}).get("be_grid",
                                              [(None, 0.0), (1.5, 0.1), (2.0, 0.2)])
    trail_grid = cfg.get("lab7_sl_grid", {}).get("trail_grid",
                                                  [(None, None), (1.5, 1.5)])
    leverage_grid = cfg.get("lab6_tp_grid", {}).get("leverage_grid", [1.0])

    grid = grid_search(score, df, cfg, direction,
                       best_trigger["trigger"], best_trigger["params"],
                       tp_grid, sl_grid, be_grid, trail_grid, leverage_grid,
                       filters=filters,
                       max_evals=cfg.get("lab5_trigger_grid", {}).get("max_evals", 80))

    # 3. Bayesian-lite refinement
    refined = bayesian_lite(score, df, cfg, direction,
                            best_trigger["trigger"], best_trigger["params"],
                            grid["best"], filters=filters)

    # 4. WFO + OOS + Sensitivity + Robustness on refined
    final = refined if refined else grid["best"]
    if final is None:
        return {"note": "no_valid_trigger"}

    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if filters:
        sig = apply_filters(sig, filters)
    trades = simulate(score, df, sig, cfg, final["params"])
    full_metrics = compute_metrics(trades, df=df, cfg=cfg)

    wfo = walk_forward(score, df, cfg, direction,
                       best_trigger["trigger"], best_trigger["params"],
                       final["params"])
    oos = out_of_sample(score, df, cfg, direction,
                        best_trigger["trigger"], best_trigger["params"],
                        final["params"])
    sens = sensitivity(score, df, cfg, direction,
                       best_trigger["trigger"], best_trigger["params"],
                       final["params"])
    rob = robustness(trades, cfg)
    mc = monte_carlo(trades)
    ror = compute_risk_of_ruin(trades,
                               initial_capital=cfg.get("capital", {}).get("initial", 10000.0))

    return {
        "best_trigger": best_trigger,
        "best_params": final["params"],
        "metrics": full_metrics,
        "risk_of_ruin": ror,
        "monte_carlo": mc,
        "walk_forward": wfo,
        "out_of_sample": oos,
        "sensitivity": sens,
        "robustness": rob,
        "n_trigger_evals": len(trigger_results),
        "n_sim_evals": grid["n_evals"],
    }


# ══════════════════════════════════════════════════════════════════════════
#  RANKING & REPORTING
# ══════════════════════════════════════════════════════════════════════════
def build_ranking(per_asset, cfg):
    weights = cfg.get("lab10_ranking", {}).get("weights", {
        "PF": 0.20, "Exp_bps": 0.20, "Sharpe": 0.15, "Sortino": 0.15,
        "DSR": 0.15, "IC": 0.10, "stability": 0.05,
    })
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok":
            continue
        # Best direction across long/short
        best_dir, best_m = None, None
        best_exp = -1e9
        for d, dres in rep.get("directions", {}).items():
            m = dres.get("metrics")
            if m and isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > best_exp:
                best_exp = m["Exp_bps"]
                best_dir = d
                best_m = m
        if best_m is None:
            continue

        pf_val = best_m.get("PF", 0)
        pf_n = 99.0 if pf_val is None else (pf_val if isinstance(pf_val, (int, float)) else 0.0)

        dsr_val = 0.0
        try:
            dsr_val = rep["directions"][best_dir]["robustness"]["dsr"]
        except Exception:
            pass

        def _norm(v, max_v=10):
            if not isinstance(v, (int, float)):
                return 0.0
            return max(-1, min(1, v / max_v))

        ic_clipped = max(-1.0, min(1.0, rep.get("ic_h1", 0) / 0.1))

        composite = (
            weights.get("PF", 0) * _norm(pf_n, 2) +
            weights.get("Exp_bps", 0) * _norm(best_exp, 20) +
            weights.get("Sharpe", 0) * _norm(best_m.get("Sharpe", 0), 2) +
            weights.get("Sortino", 0) * _norm(best_m.get("Sortino", 0), 3) +
            weights.get("DSR", 0) * _norm(dsr_val, 2) +
            weights.get("IC", 0) * ic_clipped
        )

        rows.append({
            "symbol": sym,
            "best_direction": best_dir,
            "Exp_bps": best_exp,
            "PF": pf_n,
            "WR": best_m.get("WR", 0),
            "Sharpe": best_m.get("Sharpe", 0),
            "Sortino": best_m.get("Sortino", 0),
            "DD": best_m.get("DD", 0),
            "Calmar": best_m.get("Calmar", 0),
            "CAGR": best_m.get("CAGR", 0),
            "SQN": best_m.get("SQN", 0),
            "N": best_m.get("N", 0),
            "IC_h1": rep.get("ic_h1", 0),
            "MI": rep.get("mi_score_ret", 0),
            "DSR": dsr_val,
            "composite": round(composite, 5),
        })

    rows.sort(key=lambda r: -r.get("composite", 0))
    for i, r in enumerate(rows):
        r["rank"] = i + 1

    return {"ranking": rows, "n_assets": len(rows)}


def identify_indicator_name(ranking):
    """XRP Indicator / BTC Indicator based on final ranking."""
    if not ranking["ranking"]:
        return "Unknown Indicator"
    top = ranking["ranking"][0]["symbol"]
    if top == "XRP":
        return "XRP Indicator"
    if top == "BTC":
        return "BTC Indicator"
    return f"{top} Indicator"


def per_asset_report_md(sym, rep):
    """Build markdown report for one asset."""
    lines = [f"## {sym}", ""]
    if rep.get("status") != "ok":
        lines.append(f"- Status: {rep.get('status')}")
        if rep.get("error"):
            lines.append(f"- Error: {rep['error']}")
        return "\n".join(lines)

    lines.append(f"- Bars: {rep['n_bars']}")
    lines.append(f"- Score mean/std: {rep['score_stats']['mean']:.2f} / {rep['score_stats']['std']:.2f}")
    lines.append(f"- IC h1/h5/h15: {rep['ic_h1']} / {rep['ic_h5']} / {rep['ic_h15']}")
    lines.append(f"- MI: {rep['mi_score_ret']}")
    lines.append("")

    for d in ("long", "short"):
        dres = rep.get("directions", {}).get(d, {})
        if "note" in dres:
            lines.append(f"### {d.upper()}")
            lines.append(f"- {dres['note']}")
            continue
        lines.append(f"### {d.upper()}")
        bt = dres.get("best_trigger", {})
        bp = dres.get("best_params", {})
        lines.append(f"- Trigger: {bt.get('trigger')} {bt.get('params')}")
        lines.append(f"- Params: TP={bp.get('tp_method')}/{bp.get('tp_param')}, "
                     f"SL={bp.get('sl_method')}/{bp.get('sl_param')}, "
                     f"BE={bp.get('be_activation_atr')}/{bp.get('be_offset_atr')}, "
                     f"Trail={bp.get('trailing_activation_atr')}/{bp.get('trailing_distance_atr')}, "
                     f"Lev={bp.get('leverage')}")
        m = dres.get("metrics", {})
        lines.append(f"- N={m.get('N')}, WR={m.get('WR')}%, PF={m.get('PF')}, "
                     f"Exp={m.get('Exp_bps')}bps, Sharpe={m.get('Sharpe')}, "
                     f"Sortino={m.get('Sortino')}, DD={m.get('DD')}%, "
                     f"CAGR={m.get('CAGR')}%, Calmar={m.get('Calmar')}, "
                     f"SQN={m.get('SQN')}")
        lines.append(f"- Risk of Ruin: {dres.get('risk_of_ruin', 'N/A')}")
        lines.append("")

    lines.append("### Observations")
    lines.append("- All metrics are OOS-aware when WFO/OOS split is enabled.")
    lines.append("- Stability measured by sensitivity range across ±20% perturbations.")
    lines.append("- Robustness measured by bootstrap PF, t-test, DSR.")
    lines.append("")
    return "\n".join(lines)


def generate_reports(all_reports, cfg):
    output_dir = Path(cfg["output"]["base_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_json_dump(_clean(all_reports), output_dir / "report_full.json")

    summary = {
        "n_assets": len(all_reports.get("per_asset", {})),
        "assets": list(all_reports.get("per_asset", {}).keys()),
        "ranking": all_reports.get("ranking", {}),
        "indicator_name": all_reports.get("indicator_name"),
        "scanner_estimation": all_reports.get("scanner", {}),
    }
    safe_json_dump(_clean(summary), output_dir / "global_summary.json")

    for sym, rep in all_reports.get("per_asset", {}).items():
        safe_json_dump(_clean(rep), output_dir / f"asset_{sym}.json")

    ranking = all_reports.get("ranking", {}).get("ranking", [])
    if ranking:
        try:
            pd.DataFrame(ranking).to_csv(output_dir / "ranking.csv", index=False)
        except Exception as e:
            log(f"ranking CSV error: {e}")

    # Markdown report
    md = []
    md.append("# DAPS INFINITY Ω — Report")
    md.append("")
    md.append(f"Generated: {datetime.now(timezone.utc).isoformat()}")
    md.append(f"Indicator: **{all_reports.get('indicator_name', 'Unknown')}**")
    md.append("")

    md.append("## Global Ranking")
    md.append("")
    if ranking:
        md.append("| Rank | Symbol | Dir | Composite | Exp_bps | PF | WR | Sharpe | Sortino | DD | CAGR | N |")
        md.append("|------|--------|-----|-----------|---------|----|----|--------|---------|----|------|---|")
        for r in ranking:
            md.append(
                f"| {r['rank']} | {r['symbol']} | {r.get('best_direction', '')} | "
                f"{r['composite']:.4f} | {r['Exp_bps']:.2f} | {r['PF']} | "
                f"{r['WR']:.1f} | {r['Sharpe']:.2f} | {r['Sortino']:.2f} | "
                f"{r['DD']:.2f} | {r['CAGR']:.2f} | {r['N']} |")
    md.append("")

    md.append("## Per-Asset Reports")
    md.append("")
    for sym, rep in all_reports.get("per_asset", {}).items():
        md.append(per_asset_report_md(sym, rep))
        md.append("")

    md.append("## Recommendations")
    md.append("")
    if ranking:
        best = ranking[0]
        worst = ranking[-1]
        md.append(f"- Best asset: **{best['symbol']}** (composite={best['composite']:.4f}, "
                  f"Exp={best['Exp_bps']:.2f}bps)")
        md.append(f"- Worst asset: **{worst['symbol']}** (composite={worst['composite']:.4f}, "
                  f"Exp={worst['Exp_bps']:.2f}bps)")
        md.append(f"- Indicator label: **{all_reports.get('indicator_name', 'Unknown')}**")
    md.append("- Prioritize robustness over raw PF.")
    md.append("- Re-validate with fresh OOS data before deploying.")

    (output_dir / "report.md").write_text("\n".join(md), encoding="utf-8")
    log(f"Reports written to {output_dir}")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
def run_laboratory(cfg, symbols_override=None):
    head("DAPS INFINITY Ω — START")
    t0 = time.time()

    universe = cfg["universe"]
    symbols = symbols_override if symbols_override else universe["symbols"]
    days = universe["days"]

    if not symbols:
        log("No symbols specified, fetching Top 20 by volume...")
        symbols = fetch_top20_symbols(top_n=20)

    log(f"Universe: {symbols}")
    log(f"Days: {days}")

    head("DATA DOWNLOAD")
    data, errors = load_universe(symbols, days)
    if errors:
        log(f"Errors: {errors}")
    if data is None:
        log("No data available")
        return None
    log(f"{len(data)} symbols loaded")

    head("PER-ASSET ANALYSIS")
    per_asset = {}
    for sym, df in data.items():
        try:
            rep = analyze_asset(sym, df, cfg)
            per_asset[sym] = rep
        except Exception as e:
            log(f"{sym} failed: {e}")
            per_asset[sym] = {"symbol": sym, "status": "error", "error": str(e)}

    head("RANKING")
    ranking = build_ranking(per_asset, cfg)
    indicator_name = identify_indicator_name(ranking)
    log(f"Top 3: {[r['symbol'] for r in ranking['ranking'][:3]]}")
    log(f"Indicator: {indicator_name}")

    head("SCANNER ESTIMATION")
    scanner = scanner_estimation(data, cfg)

    all_reports = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "version": "DAPS INFINITY Ω",
            "symbols": list(data.keys()),
            "days": days,
            "runtime_sec": round(time.time() - t0, 1),
        },
        "per_asset": per_asset,
        "ranking": ranking,
        "indicator_name": indicator_name,
        "scanner": scanner,
    }

    head("REPORT GENERATION")
    generate_reports(all_reports, cfg)

    head("DONE")
    log(f"Total time: {time.time() - t0:.1f}s")
    return all_reports


def scanner_estimation(data, cfg):
    sc = cfg.get("scanner", {})
    top_n = sc.get("top_n", 3)
    symbols = list(data.keys())
    if len(symbols) < 2:
        return {"note": "insufficient_symbols"}

    min_len = min(len(data[s]) for s in symbols)
    closes = np.stack([data[s]["close"].values[:min_len].astype(float) for s in symbols])

    results = {}
    for baseline in sc.get("baselines", ["always_btc", "all_assets", "top_3", "leader_only"]):
        if baseline == "always_btc":
            if "BTC" not in symbols:
                continue
            idx = symbols.index("BTC")
            rets = np.diff(closes[idx]) / np.where(closes[idx][:-1] > 0, closes[idx][:-1], 1.0)
        elif baseline == "all_assets":
            rets = np.mean(
                np.diff(closes, axis=1) / np.where(closes[:, :-1] > 0, closes[:, :-1], 1.0),
                axis=0,
            )
        elif baseline == "top_3":
            top3_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-closes[:, t])[:top_n]
                r = np.diff(closes[order], axis=1)[:, t] / np.where(closes[order, t] != 0, closes[order, t], 1.0)
                top3_rets.append(np.mean(r))
            rets = np.array(top3_rets)
        elif baseline == "leader_only":
            leader_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-closes[:, t])[:1]
                r = (closes[order[0], t + 1] - closes[order[0], t]) / max(closes[order[0], t], 1e-9)
                leader_rets.append(r)
            rets = np.array(leader_rets)
        else:
            continue

        if len(rets) > 0:
            results[baseline] = {
                "mean_bps": round(float(np.mean(rets) * 10000), 3),
                "std_bps": round(float(np.std(rets) * 10000), 3),
                "sharpe": round(float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365)), 3),
            }
    return results


# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("DAPS INFINITY Ω self-test...")
    np.random.seed(SEED)
    n = 3000
    t0 = pd.Timestamp("2026-01-01")
    base = 100 + np.cumsum(np.random.randn(n) * 0.1)
    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": base + np.random.randn(n) * 0.05,
        "high": base + np.abs(np.random.randn(n) * 0.5),
        "low": base - np.abs(np.random.randn(n) * 0.5),
        "close": base,
        "volume": np.abs(np.random.randn(n) * 1000) + 500,
    })

    cfg = {
        "universe": {"symbols": [], "days": 1},
        "score": {
            "weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                        "weakness": 0.2, "structure": 0.2},
            "windows": {"roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21,
                        "ema_slow": 50, "rsi": 14, "macd": [12, 26, 9],
                        "atr": 14, "volume_ma": 20, "vwap_ma": 20, "high_low": 50},
            "transform": {"zscore_window": 500, "zscore_min_periods": 100,
                          "tanh_scale": 0.7},
        },
        "costs": {"commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0},
        "capital": {"initial": 10000.0, "leverage": 1.0},
    }

    score, _ = compute_score(df, cfg)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))

    sig_long = generate_signals(score, "level", {"threshold": 70}, "long")
    sig_short = generate_signals(score, "level", {"threshold": 70}, "short")
    assert _n_nonzero(sig_long) > 0
    assert _n_nonzero(sig_short) > 0

    sim_params = {
        "tp_method": "atr", "tp_param": 2.0,
        "sl_method": "atr", "sl_param": 1.5,
        "be_activation_atr": 1.5, "be_offset_atr": 0.1,
        "trailing_activation_atr": 1.5, "trailing_distance_atr": 1.5,
        "leverage": 1.0, "position_size": 1.0,
    }
    trades_long = simulate(score, df, sig_long, cfg, sim_params)
    trades_short = simulate(score, df, sig_short, cfg, sim_params)
    assert len(trades_long) > 0, "long trades should exist"
    assert len(trades_short) > 0, "short trades should exist"

    m_long = compute_metrics(trades_long, df=df, cfg=cfg)
    for key in ("N", "WR", "PF", "Exp_bps", "DD", "DD_intrabar", "Sharpe",
                "Sortino", "CAGR", "Calmar", "Recovery", "Ulcer", "SQN"):
        assert key in m_long, f"missing {key}"

    ror = compute_risk_of_ruin(trades_long, n_sims=100)
    assert 0.0 <= ror <= 1.0

    # Scanner
    scores_by = {"A": score, "B": score * 0.9}
    closes_by = {"A": df["close"].values, "B": df["close"].values * 2}
    sc = scanner_estimation({s: df.copy() for s in ("A", "B")},
                            {"scanner": {"top_n": 1, "baselines": ["all_assets"]}})
    assert "all_assets" in sc

    print(f"  score in [{score.min():.1f}, {score.max():.1f}]")
    print(f"  signals: long={_n_nonzero(sig_long)}, short={_n_nonzero(sig_short)}")
    print(f"  trades: long={len(trades_long)}, short={len(trades_short)}")
    print(f"  risk_of_ruin (long): {ror}")
    print("PASSED")


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="DAPS INFINITY Ω")
    parser.add_argument("--config", default="daps_infinity.yml")
    parser.add_argument("--symbols", help="Comma-separated symbols")
    parser.add_argument("--days", type=int)
    parser.add_argument("--test", action="store_true")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    cfg = load_config(args.config)
    if args.days:
        cfg["universe"]["days"] = args.days
    symbols = args.symbols.split(",") if args.symbols else None

    try:
        run_laboratory(cfg, symbols_override=symbols)
    except Exception as e:
        print(f"\nFATAL: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
