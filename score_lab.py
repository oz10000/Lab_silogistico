#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCORE LABORATORY v2 — Fixed & Audited
======================================
Single autonomous file. Configurable via score_lab.yml.

FIXES vs v1:
  - Short bug: signal count uses (sig != 0).sum() instead of sig.sum()
  - Execution: enter at open[i+1] after signal at close[i]
  - TP/SL: SL checked before TP on same bar (conservative)
  - L3 MTF: label="right", causal alignment, corrected lead/lag interpretation
  - L13 permutation: replaced with t-test + bootstrap (mean is permutation-invariant)
  - PF="inf" stored as None, handled in composite
  - Sharpe/Sortino on daily equity returns (not sqrt(365) per trade)
  - DD on mark-to-market intrabar equity (high/low of open position)
  - Added CAGR, Calmar, Recovery, Risk of Ruin
  - Leverage applied to PnL
  - L12 sensitivity actually runs perturbations
  - classify_trades removed (dead code)
  - KDJ uses nanmean/nanstd
  - both / long / short reported separately; short.N truthful

USO:
  python score_lab.py --config score_lab.yml
  python score_lab.py --config score_lab.yml --symbols BTC,ETH
  python score_lab.py --test
"""

import os, sys, json, time, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
from math import erfc, sqrt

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
    from scipy.stats import spearmanr as _spearmanr
    from scipy.stats import ttest_1samp as _ttest_1samp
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
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════════
CACHE_DIR = Path("cache")
CACHE_DIR.mkdir(exist_ok=True)
OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"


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
        req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    return None


def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        params = {"instId": inst, "bar": "1m", "limit": "300"}
        if after:
            params["after"] = str(after)
        try:
            j = _http(OKX_BASE + OKX_PATH, params)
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
            batch = _http(f"{BINANCE_BASE}/api/v3/klines",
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
    df = _fetch_okx(symbol, days)
    if df is None or df.empty:
        df = _fetch_binance(symbol, days)
    if df is None or df.empty:
        return None
    df = _normalize(df)
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df


def load_universe(symbols, days, force=False):
    out = {}
    for s in symbols:
        df = load_candles(s, days, force=force)
        if df is not None and len(df) > 500:
            out[s] = df
    return out if len(out) >= 1 else None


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
    """
    FIX: label="right" so the resampled timestamp is the CLOSE time.
    This makes alignment with 1m bars causal: a 15m bar at time T uses
    data up to T and is only visible at T.
    """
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
#  SIMULATION  (v2: enter at next open, SL before TP, leverage applied)
# ══════════════════════════════════════════════════════════════════════════
def simulate(score, df, signals, tp_method, tp_param,
             sl_method, sl_param, cfg):
    """
    v2 changes:
      - Signal at bar i close -> enter at open[i+1]
      - SL checked BEFORE TP on the same bar (conservative)
      - Leverage applied to net return
      - ATR entry uses atr[i] (known at open[i+1] because it only uses
        data up to close[i], which is before open[i+1])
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
    leverage = cfg.get("capital", {}).get("leverage", 1.0)

    trades = []
    pos = None
    pending = 0

    for i in range(n):
        # ---- Entry at open[i] if pending signal from close[i-1] ----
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
                }
                if sl_method in ("atr", "atr_dynamic", "trailing"):
                    pos["sl"] = entry_price - d * sl_param * ea
            pending = 0

        # ---- Exit checks (from entry bar onwards) ----
        if pos is not None:
            d = pos["direction"]
            entry = pos["entry"]
            ea = pos["atr_entry"]
            exit_price, exit_reason = None, None

            # SL first (conservative)
            if sl_method in ("atr", "atr_dynamic"):
                sl_price = entry - d * sl_param * ea
                if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                    exit_price, exit_reason = sl_price, "SL"
            elif sl_method == "swing":
                lookback = int(sl_param)
                if i > lookback + pos["entry_bar"]:
                    if d > 0:
                        sl_price = low[i - lookback:i].min()
                    else:
                        sl_price = high[i - lookback:i].max()
                    if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                        exit_price, exit_reason = sl_price, "SL_SWING"
            elif sl_method == "trailing":
                if i > pos["entry_bar"]:
                    if d > 0:
                        new_sl = high[i] - sl_param * ea
                        pos["sl"] = max(pos["sl"], new_sl)
                    else:
                        new_sl = low[i] + sl_param * ea
                        pos["sl"] = min(pos["sl"], new_sl)
                if (d > 0 and low[i] <= pos["sl"]) or (d < 0 and high[i] >= pos["sl"]):
                    exit_price, exit_reason = pos["sl"], "SL_TRAIL"
            elif sl_method == "score_reversal":
                if d > 0 and score[i] < 30:
                    exit_price, exit_reason = close[i], "SL_SCORE"
                elif d < 0 and score[i] > 70:
                    exit_price, exit_reason = close[i], "SL_SCORE"
            elif sl_method == "time_stop":
                if i - pos["entry_bar"] >= int(sl_param):
                    exit_price, exit_reason = close[i], "TIME_STOP"

            # TP only if no SL exit
            if exit_price is None:
                if tp_method == "fixed_bps":
                    tp_pct = tp_param / 10000.0
                    tp_price = entry * (1 + tp_pct * d)
                    if (d > 0 and high[i] >= tp_price) or (d < 0 and low[i] <= tp_price):
                        exit_price, exit_reason = tp_price, "TP"
                elif tp_method == "atr":
                    tp_price = entry + d * tp_param * ea
                    if (d > 0 and high[i] >= tp_price) or (d < 0 and low[i] <= tp_price):
                        exit_price, exit_reason = tp_price, "TP"
                elif tp_method == "atr_dynamic":
                    if ea > 0 and i > pos["entry_bar"]:
                        tp_price = entry + d * tp_param * ea
                        if (d > 0 and high[i] >= tp_price) or (d < 0 and low[i] <= tp_price):
                            exit_price, exit_reason = tp_price, "TP"
                elif tp_method == "rr":
                    sl_dist = abs(entry - pos["sl"]) / entry if pos["sl"] > 0 else 0.01
                    tp_dist = sl_dist * tp_param
                    tp_price = entry * (1 + d * tp_dist)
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
                net = (gross - cost_frac) * leverage
                trades.append({
                    "entry": float(entry), "exit": float(exit_price),
                    "entry_bar": int(pos["entry_bar"]), "exit_bar": int(i),
                    "bars": int(i - pos["entry_bar"]),
                    "direction": int(d),
                    "gross": float(gross), "net": float(net),
                    "reason": exit_reason,
                    "score_entry": float(pos["score_entry"]),
                    "score_exit": float(score[i]),
                    "win": net > 0,
                })
                pos = None

        # ---- Capture signal for next bar ----
        if pos is None and signals[i] != 0:
            pending = int(signals[i])

    # Close remaining at last close
    if pos is not None:
        d = pos["direction"]
        gross = (close[-1] - pos["entry"]) / pos["entry"] * d
        net = (gross - cost_frac) * leverage
        trades.append({
            "entry": float(pos["entry"]), "exit": float(close[-1]),
            "entry_bar": int(pos["entry_bar"]), "exit_bar": int(n - 1),
            "bars": int(n - 1 - pos["entry_bar"]),
            "direction": int(d),
            "gross": float(gross), "net": float(net),
            "reason": "END",
            "score_entry": float(pos["score_entry"]),
            "score_exit": float(score[-1]),
            "win": net > 0,
        })

    return trades


# ══════════════════════════════════════════════════════════════════════════
#  METRICS  (v2: trade-level fast + equity-level full)
# ══════════════════════════════════════════════════════════════════════════
def compute_trade_metrics(trades):
    """Fast trade-only metrics for grid search."""
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "AvgBars": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "AvgBars": 0.0}

    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    if gl > 0:
        pf = gp / gl
    elif gp > 0:
        pf = None  # inf -> None (handled in composite)
    else:
        pf = 0.0
    exp_bps = float(nets.mean() * 10000)

    return {
        "N": n,
        "WR": round(wr, 2),
        "PF": round(pf, 3) if (pf is not None and np.isfinite(pf)) else pf,
        "Exp_bps": round(exp_bps, 3),
        "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1),
    }


def compute_equity_metrics(trades, df, initial_capital=10000.0, leverage=None):
    """
    v2: daily equity mark-to-market + intrabar DD from high/low.
    Sharpe/Sortino on daily returns (not sqrt(365) per trade).
    """
    if not trades:
        return {
            "DD": 0.0, "DD_intrabar": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
            "CAGR": 0.0, "Calmar": 0.0, "Recovery": 0.0,
            "equity_final": initial_capital, "total_return_pct": 0.0,
        }

    if leverage is None:
        leverage = 1.0

    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)

    trades_sorted = sorted(trades, key=lambda t: t["entry_bar"])
    trade_map = {}
    for t in trades_sorted:
        trade_map.setdefault(t["exit_bar"], []).append(t)

    equity = np.full(n, initial_capital, dtype=float)
    equity_worst = np.full(n, initial_capital, dtype=float)
    realized = initial_capital
    trade_idx = 0

    for i in range(n):
        # Realize trades closing at this bar
        if i in trade_map:
            for t in trade_map[i]:
                realized += realized * t["net"]

        # Mark open trade
        unreal = 0.0
        unreal_worst = 0.0
        if trade_idx < len(trades_sorted):
            while (trade_idx < len(trades_sorted)
                   and trades_sorted[trade_idx]["exit_bar"] <= i):
                trade_idx += 1
            if trade_idx < len(trades_sorted):
                t = trades_sorted[trade_idx]
                if t["entry_bar"] <= i < t["exit_bar"]:
                    d = t["direction"]
                    unreal = realized * ((close[i] - t["entry"]) / t["entry"] * d)
                    worst_price = low[i] if d > 0 else high[i]
                    unreal_worst = realized * ((worst_price - t["entry"]) / t["entry"] * d)

        equity[i] = realized + unreal
        equity_worst[i] = realized + unreal_worst

    # Daily resample of close equity
    ts = pd.to_datetime(df["timestamp"].values)
    eq_series = pd.Series(equity, index=ts)
    daily_eq = eq_series.resample("1D").last().dropna()

    if len(daily_eq) < 2:
        return {
            "DD": 0.0, "DD_intrabar": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
            "CAGR": 0.0, "Calmar": 0.0, "Recovery": 0.0,
            "equity_final": float(equity[-1]),
            "total_return_pct": round((equity[-1] / initial_capital - 1) * 100, 2),
        }

    daily_ret = daily_eq.pct_change().dropna()

    peak = daily_eq.cummax()
    dd = (daily_eq / peak - 1) * 100
    max_dd = float(dd.min())

    # Intrabar DD: use worst equity vs running peak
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

    return {
        "DD": round(max_dd, 2),
        "DD_intrabar": round(max_dd_intrabar, 2),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "CAGR": round(cagr, 2),
        "Calmar": round(calmar, 3),
        "Recovery": round(recovery, 3),
        "equity_final": round(float(daily_eq.iloc[-1]), 2),
        "total_return_pct": round(total_return, 2),
    }


def compute_metrics(trades, df=None, cfg=None):
    """
    Fast trade metrics + optional full equity metrics.
    Grid search calls this with df=None (fast).
    Final reports call with df and cfg (full).
    """
    m = compute_trade_metrics(trades)
    if df is not None and trades:
        leverage = cfg.get("capital", {}).get("leverage", 1.0) if cfg else 1.0
        initial = cfg.get("capital", {}).get("initial", 10000.0) if cfg else 10000.0
        eq = compute_equity_metrics(trades, df, initial_capital=initial, leverage=leverage)
        m.update(eq)
    return m


def compute_risk_of_ruin(trades, initial_capital=10000.0, n_sims=500,
                         ruin_pct=0.50, seed=SEED):
    """Probability of equity falling below (1 - ruin_pct) * initial."""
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
#  LAB 1 — SCORE GEOMETRY
# ══════════════════════════════════════════════════════════════════════════
def lab1_score_geometry(score, cfg):
    l1 = cfg["lab1_geometry"]
    periods = l1["ema_periods"]

    emas = {}
    for n in periods:
        emas[f"ema_{n}"] = _ema(score, n)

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


# ══════════════════════════════════════════════════════════════════════════
#  LAB 2 — SCORE OSCILLATORS
# ══════════════════════════════════════════════════════════════════════════
def lab2_score_oscillators(score, cfg):
    l2 = cfg["lab2_oscillators"]
    out = {}

    f, sl, sig = l2["macd"]
    ema_f = _ema(score, f)
    ema_s = _ema(score, sl)
    macd_line = ema_f - ema_s
    signal_line = _ema(macd_line, sig)
    out["macd_hist"] = macd_line - signal_line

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


# ══════════════════════════════════════════════════════════════════════════
#  LAB 3 — MULTI-TIMEFRAME  (v2: causal alignment)
# ══════════════════════════════════════════════════════════════════════════
def _tf_to_minutes(tf):
    if tf.endswith("m"):
        return int(tf[:-1])
    if tf.endswith("h"):
        return int(tf[:-1]) * 60
    if tf.endswith("d"):
        return int(tf[:-1]) * 1440
    return 1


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
            "close": df_tf["close"].values,
        }

    lead_lag = {}
    if "1m" in results:
        base_ts = results["1m"]["timestamps"]
        base_score = results["1m"]["score"]
        for tf, r in results.items():
            if tf == "1m":
                continue
            # FIX: resample uses label="right" -> timestamp is close time.
            # Align base (1m) at t with the latest higher-TF bar whose close <= t.
            idx_tf = np.searchsorted(r["timestamps"], base_ts, side="right") - 1
            idx_tf = np.clip(idx_tf, 0, len(r["score"]) - 1)
            aligned = r["score"][idx_tf]

            best_lag, best_corr = 0, 0.0
            for lag in range(-max_lag, max_lag + 1, 5):
                if lag >= 0:
                    # base[lag:] vs aligned[:-lag]:
                    # base at t+lag correlates with aligned at t
                    # -> aligned (higher TF) leads base (1m)
                    a, b = base_score[lag:], aligned[:len(aligned) - lag]
                else:
                    # base[:lag] vs aligned[-lag:]:
                    # base at t correlates with aligned at t+|lag|
                    # -> base (1m) leads higher TF
                    a, b = base_score[:lag], aligned[-lag:]
                if len(a) < 100:
                    continue
                c = spearmanr(a, b)
                if abs(c) > abs(best_corr):
                    best_lag, best_corr = lag, c

            # FIX: interpretation corrected
            if best_lag > 0:
                interp = "higher_tf_leads"  # aligned at t -> base at t+lag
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


# ══════════════════════════════════════════════════════════════════════════
#  TRIGGER GENERATION  (v2: no change in logic, but callers fixed)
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


def _n_nonzero_signals(sig):
    """FIX: count non-zero signals, not sum (short signals are -1)."""
    return int((sig != 0).sum())


# ══════════════════════════════════════════════════════════════════════════
#  LAB 4 — SCORE PARAMS GRID
# ══════════════════════════════════════════════════════════════════════════
def lab4_score_grid(score, close, high, low, cfg):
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
#  LAB 5 — TRIGGER GRID  (v2: short bug fixed)
# ══════════════════════════════════════════════════════════════════════════
def _eval_trigger(score, df, sig, cfg, tp_method="atr", tp_param=2.5,
                  sl_method="atr", sl_param=1.5):
    trades = simulate(score, df, sig, tp_method, tp_param, sl_method, sl_param, cfg)
    return compute_trade_metrics(trades), trades


def lab5_trigger_grid(score, df, cfg, direction="long"):
    l5 = cfg["lab5_trigger_grid"]
    close = df["close"].values.astype(float)
    results = []
    tp_method, tp_param = "atr", 2.5
    sl_method, sl_param = "atr", 1.5

    def try_add(trigger_type, params, label=None):
        sig = generate_signals(score, trigger_type, params, direction)
        n_sig = _n_nonzero_signals(sig)
        if n_sig < 5:
            return
        m, _ = _eval_trigger(score, df, sig, cfg, tp_method, tp_param, sl_method, sl_param)
        results.append({"trigger": trigger_type, "params": params, **m})

    for th in l5["level_threshold"]:
        try_add("level", {"threshold": th})
    for th in l5["slope_min"]:
        try_add("slope", {"threshold": th})
    for th in l5["accel_min"]:
        try_add("acceleration", {"threshold": th})
    for (fast, slow) in l5["ema_pairs"]:
        try_add("ema_cross", {"fast": fast, "slow": slow})
    for th in l5["level_threshold"]:
        for k in l5["persistence_min"]:
            try_add("persistence", {"threshold": th, "min_bars": k})
    for pct in l5.get("compression_pct", [0.3]):
        try_add("compression", {"window": 20, "pct": pct})
    for pct in l5.get("expansion_pct", [0.7]):
        try_add("expansion", {"window": 20, "pct": pct})

    valid = [r for r in results if r["N"] >= 10]
    if valid:
        best = max(valid, key=lambda r: r["Exp_bps"] if isinstance(r["Exp_bps"], (int, float)) else -1e9)
    else:
        best = results[0] if results else None

    # Recompute full metrics for the best
    if best is not None:
        sig = generate_signals(score, best["trigger"], best["params"], direction)
        trades = simulate(score, df, sig, tp_method, tp_param, sl_method, sl_param, cfg)
        full = compute_metrics(trades, df=df, cfg=cfg)
        best.update(full)

    return {"results": results[:50], "best": best, "n_evals": len(results)}


# ══════════════════════════════════════════════════════════════════════════
#  LAB 6 — TP GRID  (v2: short bug fixed via caller)
# ══════════════════════════════════════════════════════════════════════════
def lab6_tp_grid(score, df, cfg, direction="long", best_trigger=None):
    l6 = cfg["lab6_tp_grid"]
    if best_trigger is None:
        return {"note": "no_trigger"}

    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if _n_nonzero_signals(sig) < 5:
        return {"note": "insufficient_signals"}

    results = []
    sl_method, sl_param = "atr", 1.5

    for method in l6["methods"]:
        params_list = []
        if method == "fixed_bps":
            params_list = [(method, p) for p in l6["fixed_bps"]]
        elif method in ("atr", "atr_dynamic"):
            params_list = [(method, p) for p in l6["atr_mult"]]
        elif method == "rr":
            params_list = [(method, p) for p in l6["rr"]]
        elif method == "score_reversal":
            params_list = [(method, p) for p in l6["score_reversal_delta"]]
        elif method == "score_opposite":
            params_list = [(method, 100)]

        for tp_m, tp_p in params_list:
            trades = simulate(score, df, sig, tp_m, tp_p, sl_method, sl_param, cfg)
            if len(trades) < 5:
                continue
            m = compute_trade_metrics(trades)
            results.append({"method": tp_m, "param": tp_p, **m})

    valid = [r for r in results if r["N"] >= 10]
    best = (max(valid, key=lambda r: r["Exp_bps"]
                if isinstance(r["Exp_bps"], (int, float)) else -1e9)
            if valid else None)

    if best is not None:
        sig = generate_signals(score, best_trigger["trigger"],
                               best_trigger["params"], direction)
        trades = simulate(score, df, sig, best["method"], best["param"],
                          sl_method, sl_param, cfg)
        full = compute_metrics(trades, df=df, cfg=cfg)
        best.update(full)

    return {"results": results, "best": best}


# ══════════════════════════════════════════════════════════════════════════
#  LAB 7 — SL GRID
# ══════════════════════════════════════════════════════════════════════════
def lab7_sl_grid(score, df, cfg, direction="long",
                 best_trigger=None, best_tp=None):
    l7 = cfg["lab7_sl_grid"]
    if best_trigger is None:
        return {"note": "no_trigger"}
    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if _n_nonzero_signals(sig) < 5:
        return {"note": "insufficient_signals"}

    tp_method = best_tp["method"] if best_tp else "atr"
    tp_param = best_tp["param"] if best_tp else 2.5

    results = []
    for method in l7["methods"]:
        params_list = []
        if method in ("atr", "atr_dynamic"):
            params_list = [(method, p) for p in l7["atr_mult"]]
        elif method == "swing":
            params_list = [(method, p) for p in l7["swing_lookback"]]
        elif method == "trailing":
            params_list = [(method, p) for p in l7["trailing_atr"]]
        elif method == "time_stop":
            params_list = [(method, p) for p in l7["time_stop_bars"]]
        elif method == "score_reversal":
            params_list = [(method, 100)]

        for sl_m, sl_p in params_list:
            trades = simulate(score, df, sig, tp_method, tp_param, sl_m, sl_p, cfg)
            if len(trades) < 5:
                continue
            m = compute_trade_metrics(trades)
            results.append({"method": sl_m, "param": sl_p, **m})

    valid = [r for r in results if r["N"] >= 10]
    best = (max(valid, key=lambda r: r["Exp_bps"]
                if isinstance(r["Exp_bps"], (int, float)) else -1e9)
            if valid else None)

    if best is not None:
        sig = generate_signals(score, best_trigger["trigger"],
                               best_trigger["params"], direction)
        trades = simulate(score, df, sig, tp_method, tp_param,
                          best["method"], best["param"], cfg)
        full = compute_metrics(trades, df=df, cfg=cfg)
        best.update(full)

    return {"results": results, "best": best}


# ══════════════════════════════════════════════════════════════════════════
#  LAB 8 — DIRECTION  (v2: separate long / short / both, short not suppressed)
# ══════════════════════════════════════════════════════════════════════════
def lab8_direction(score, df, cfg, best_trigger=None):
    """
    v2: runs long-only, short-only and both separately.
    Uses (sig != 0).sum() so short signals are NOT suppressed.
    Returns dict with keys: long, short, both, and a consistency check.
    """
    if best_trigger is None:
        return {"note": "no_trigger"}

    tp_method, tp_param = "atr", 2.5
    sl_method, sl_param = "atr", 1.5

    results = {}
    for d in ("long", "short", "both"):
        sig = generate_signals(score, best_trigger["trigger"],
                               best_trigger["params"], d)
        n_sig = _n_nonzero_signals(sig)
        if n_sig < 5:
            results[d] = {"N": 0, "Exp_bps": 0.0, "n_signals": n_sig}
            continue
        trades = simulate(score, df, sig, tp_method, tp_param, sl_method, sl_param, cfg)
        m = compute_metrics(trades, df=df, cfg=cfg)
        m["n_signals"] = n_sig
        results[d] = m

    # Consistency: both.N should be between max(long.N, short.N) and long.N + short.N
    long_n = results.get("long", {}).get("N", 0)
    short_n = results.get("short", {}).get("N", 0)
    both_n = results.get("both", {}).get("N", 0)
    results["consistency"] = {
        "long_N": long_n, "short_N": short_n, "both_N": both_n,
        "expected_range": [max(long_n, short_n), long_n + short_n],
        "ok": (max(long_n, short_n) - 2 <= both_n <= long_n + short_n + 2),
    }
    return results


# ══════════════════════════════════════════════════════════════════════════
#  LAB 9 — PER ASSET
# ══════════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    head(f"ANALYZING {symbol}")
    report = {"symbol": symbol, "n_bars": len(df)}
    try:
        score, diag = compute_score(df, cfg)
        close = df["close"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)

        report["score_stats"] = {
            "mean": float(np.mean(score)),
            "std": float(np.std(score)),
            "min": float(np.min(score)),
            "max": float(np.max(score)),
            "p25": float(np.percentile(score, 25)),
            "p50": float(np.percentile(score, 50)),
            "p75": float(np.percentile(score, 75)),
        }

        log("Lab 1: Score Geometry...")
        report["lab1_geometry"] = lab1_score_geometry(score, cfg)

        log("Lab 2: Score Oscillators...")
        l2 = lab2_score_oscillators(score, cfg)
        report["lab2_oscillators"] = {
            k: {
                "mean": float(np.nanmean(v)) if np.any(np.isfinite(v)) else None,
                "std": float(np.nanstd(v)) if np.any(np.isfinite(v)) else None,
            } for k, v in l2.items()
        }

        log("Lab 3: Multi-Timeframe...")
        try:
            l3 = lab3_mtf(df, cfg)
            report["lab3_mtf"] = {
                "lead_lag": l3.get("lead_lag", {}),
                "tfs_available": list(l3.get("per_tf", {}).keys()),
            }
        except Exception as e:
            report["lab3_mtf"] = {"error": str(e)}

        log("Lab 4: Score Params Grid...")
        l4 = lab4_score_grid(score, close, high, low, cfg)
        report["lab4_score_grid"] = l4["best"]

        report["directions"] = {}
        for direction in ("long", "short"):
            log(f"Lab 5-7: Triggers for {direction}...")
            l5 = lab5_trigger_grid(score, df, cfg, direction)
            if l5["best"] is None:
                report["directions"][direction] = {"note": "no_valid_trigger"}
                continue
            l6 = lab6_tp_grid(score, df, cfg, direction, l5["best"])
            l7 = lab7_sl_grid(score, df, cfg, direction, l5["best"], l6.get("best"))
            report["directions"][direction] = {
                "best_trigger": l5["best"],
                "best_tp": l6.get("best"),
                "best_sl": l7.get("best"),
                "n_triggers_evaluated": l5["n_evals"],
            }

        log("Lab 8: Direction comparison...")
        best_t = None
        best_exp = -1e9
        for d, dres in report["directions"].items():
            t = dres.get("best_trigger")
            if t and isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                best_t = t
        if best_t:
            report["lab8_direction"] = lab8_direction(score, df, cfg, best_t)
        else:
            report["lab8_direction"] = {}

        report["ic_h1"] = round(compute_ic(score, close, 1), 4)
        report["ic_h5"] = round(compute_ic(score, close, 5), 4)
        report["ic_h15"] = round(compute_ic(score, close, 15), 4)
        rets_1 = np.diff(close, prepend=close[0]) / np.where(close > 0, close, 1.0)
        report["mi_score_ret"] = round(compute_mi(score, rets_1, bins=10), 5)

        # Risk of ruin for the best direction's trigger
        if best_t is not None:
            d_best = None
            for d, dres in report["directions"].items():
                if dres.get("best_trigger") is best_t:
                    d_best = d
                    break
            if d_best:
                sig = generate_signals(score, best_t["trigger"],
                                       best_t["params"], d_best)
                trades = simulate(score, df, sig, "atr", 2.5, "atr", 1.5, cfg)
                report["risk_of_ruin"] = compute_risk_of_ruin(
                    trades,
                    initial_capital=cfg.get("capital", {}).get("initial", 10000.0),
                    n_sims=cfg.get("lab13_robustness", {}).get("bootstrap_iters", 500),
                )

        report["status"] = "ok"
    except Exception as e:
        report["status"] = "error"
        report["error"] = str(e)
        report["traceback"] = traceback.format_exc()
    return report


# ══════════════════════════════════════════════════════════════════════════
#  LAB 10 — RANKING  (v2: PF=None handled, IC clipped, no constant stability)
# ══════════════════════════════════════════════════════════════════════════
def lab10_ranking(per_asset_reports, cfg):
    l10 = cfg["lab10_ranking"]
    weights = l10["weights"]
    rows = []

    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok":
            continue
        row = {"symbol": sym}

        best_exp = -1e9
        best_pf = 0.0
        best_sharpe = 0.0
        best_sortino = 0.0
        best_n = 0
        for d, dres in rep.get("directions", {}).items():
            t = dres.get("best_trigger")
            if not t:
                continue
            if isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                pf_val = t.get("PF", 0)
                # FIX: PF=None (inf) treated as large positive, not 0
                if pf_val is None:
                    best_pf = 99.0
                elif isinstance(pf_val, (int, float)):
                    best_pf = pf_val
                else:
                    best_pf = 0.0
                best_sharpe = t.get("Sharpe", 0) if isinstance(t.get("Sharpe", 0), (int, float)) else 0.0
                best_sortino = t.get("Sortino", 0) if isinstance(t.get("Sortino", 0), (int, float)) else 0.0
                best_n = t.get("N", 0)

        row["Exp_bps"] = best_exp
        row["PF"] = best_pf
        row["Sharpe"] = best_sharpe
        row["Sortino"] = best_sortino
        row["N"] = best_n
        row["IC_h1"] = rep.get("ic_h1", 0)
        row["MI"] = rep.get("mi_score_ret", 0)

        def _norm(v, max_v=10):
            if not isinstance(v, (int, float)):
                return 0.0
            return max(-1, min(1, v / max_v))

        ic_clipped = max(-1.0, min(1.0, rep.get("ic_h1", 0) / 0.1))

        row["composite"] = (
            weights.get("PF", 0) * _norm(best_pf, 2) +
            weights.get("Exp_bps", 0) * _norm(best_exp, 20) +
            weights.get("Sharpe", 0) * _norm(best_sharpe, 2) +
            weights.get("Sortino", 0) * _norm(best_sortino, 3) +
            weights.get("IC", 0) * ic_clipped
            # FIX: removed constant stability term
        )
        rows.append(row)

    rows.sort(key=lambda r: -r.get("composite", 0))
    for i, r in enumerate(rows):
        r["rank"] = i + 1

    return {"ranking": rows, "n_assets": len(rows)}


# ══════════════════════════════════════════════════════════════════════════
#  LAB 11 — EXPLAINABILITY
# ══════════════════════════════════════════════════════════════════════════
def lab11_explainability(per_asset_reports, cfg):
    l11 = cfg["lab11_explainability"]
    if not l11.get("enabled", True):
        return {"note": "disabled"}

    explanations = {}
    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok":
            continue
        expl = {
            "ic_h1": rep.get("ic_h1", 0),
            "ic_h5": rep.get("ic_h5", 0),
            "ic_h15": rep.get("ic_h15", 0),
            "mi_score_ret": rep.get("mi_score_ret", 0),
            "score_std": rep.get("score_stats", {}).get("std", 0),
        }
        dirs = rep.get("directions", {})
        best_dir = None
        best_exp = -1e9
        for d, dres in dirs.items():
            t = dres.get("best_trigger")
            if t and isinstance(t.get("Exp_bps"), (int, float)):
                if t["Exp_bps"] > best_exp:
                    best_exp = t["Exp_bps"]
                    best_dir = d
        expl["best_direction"] = best_dir
        expl["best_exp_bps"] = best_exp
        expl["best_trigger_type"] = (
            dirs.get(best_dir, {}).get("best_trigger", {}).get("trigger")
        )
        explanations[sym] = expl

    return explanations


# ══════════════════════════════════════════════════════════════════════════
#  LAB 12 — SENSITIVITY  (v2: actually runs perturbations)
# ══════════════════════════════════════════════════════════════════════════
def lab12_sensitivity(per_asset_reports, data, cfg):
    """
    v2: perturb the best trigger's params by ±20% and re-simulate.
    Reports the range of Exp_bps across perturbations.
    """
    l12 = cfg["lab12_sensitivity"]
    perturbations = l12.get("perturbations", [-0.2, 0.2])
    results = {}

    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok":
            continue
        if sym not in data:
            continue
        df = data[sym]
        score, _ = compute_score(df, cfg)

        best_dir, best_trigger = None, None
        best_exp = -1e9
        for d, dres in rep.get("directions", {}).items():
            t = dres.get("best_trigger")
            if t and isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                best_dir = d
                best_trigger = t

        if best_trigger is None:
            results[sym] = {"note": "no_trigger"}
            continue

        base_params = dict(best_trigger["params"])
        base_type = best_trigger["trigger"]
        per_param = []

        for pname, pval in base_params.items():
            for pct in perturbations:
                new_val = pval * (1 + pct)
                if isinstance(pval, int):
                    new_val = max(1, int(round(new_val)))
                new_params = dict(base_params)
                new_params[pname] = new_val

                sig = generate_signals(score, base_type, new_params, best_dir)
                if _n_nonzero_signals(sig) < 5:
                    continue
                trades = simulate(score, df, sig, "atr", 2.5, "atr", 1.5, cfg)
                m = compute_trade_metrics(trades)
                per_param.append({
                    "param": pname,
                    "base_value": pval,
                    "perturbed_value": new_val,
                    "delta_pct": round(pct * 100, 1),
                    "Exp_bps": m["Exp_bps"],
                    "N": m["N"],
                    "PF": m["PF"],
                })

        exps = [r["Exp_bps"] for r in per_param if isinstance(r["Exp_bps"], (int, float))]
        results[sym] = {
            "base_exp_bps": best_exp,
            "direction": best_dir,
            "trigger": base_type,
            "perturbations": per_param,
            "min_exp_bps": min(exps) if exps else None,
            "max_exp_bps": max(exps) if exps else None,
            "range_bps": round(max(exps) - min(exps), 3) if len(exps) >= 2 else 0.0,
        }

    return results


# ══════════════════════════════════════════════════════════════════════════
#  LAB 13 — ROBUSTNESS  (v2: permutation replaced by t-test + bootstrap)
# ══════════════════════════════════════════════════════════════════════════
def lab13_robustness(score, df, cfg, best_trigger, direction):
    l13 = cfg["lab13_robustness"]
    results = {}

    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if _n_nonzero_signals(sig) < 5:
        return {"note": "insufficient_signals"}

    tp_m, tp_p = "atr", 2.5
    sl_m, sl_p = "atr", 1.5
    trades = simulate(score, df, sig, tp_m, tp_p, sl_m, sl_p, cfg)
    if len(trades) < 10:
        return {"note": "insufficient_trades"}

    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]

    # Bootstrap PF
    rng = np.random.default_rng(SEED)
    bs_pfs = []
    for _ in range(l13["bootstrap_iters"]):
        idx = rng.integers(0, len(nets), size=len(nets))
        s = nets[idx]
        gp = s[s > 0].sum() if (s > 0).any() else 0.0
        gl = -s[s < 0].sum() if (s < 0).any() else 0.0
        bs_pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    bs_pfs = np.array(bs_pfs)
    results["bootstrap"] = {
        "pf_p5": round(float(np.percentile(bs_pfs, 5)), 3),
        "pf_p50": round(float(np.percentile(bs_pfs, 50)), 3),
        "pf_p95": round(float(np.percentile(bs_pfs, 95)), 3),
    }

    # v2: t-test against 0 + bootstrap p-value (permutation of mean is invariant)
    if len(nets) >= 10:
        t_stat = float(np.mean(nets) / (np.std(nets, ddof=1) / np.sqrt(len(nets)) + 1e-9))
        if _HAVE_SCIPY:
            _, p_val = _ttest_1samp(nets, 0.0)
            p_val = float(p_val)
        else:
            p_val = float(erfc(abs(t_stat) / sqrt(2)))
        results["ttest"] = {
            "t_stat": round(t_stat, 3),
            "p_value": round(p_val, 5),
            "significant_5pct": p_val < 0.05,
        }

    # Bootstrap p-value: fraction of bootstrap means <= 0
    bs_means = []
    for _ in range(min(500, l13["bootstrap_iters"])):
        idx = rng.integers(0, len(nets), size=len(nets))
        bs_means.append(float(np.mean(nets[idx])))
    bs_means = np.array(bs_means)
    p_boot = float(np.mean(bs_means <= 0))
    results["bootstrap_p_mean_le_0"] = round(p_boot, 4)

    # DSR approximation
    sr = float(np.mean(nets) / (np.std(nets, ddof=1) + 1e-9))
    n_trials = 100
    e_max = np.log(np.log(max(2, n_trials)))
    results["dsr"] = round(float((sr - e_max) * np.sqrt(len(nets) - 1)), 3)
    results["dsr_note"] = "approximate; n_trials hardcoded to 100"

    # Walk-forward
    n = len(score)
    fold_size = n // 4
    wf_results = []
    for f in range(l13["wfo_folds"]):
        start = fold_size * (f + 1)
        end = min(fold_size * (f + 2), n)
        if end - start < 100:
            continue
        sig_f = generate_signals(score[start:end],
                                 best_trigger["trigger"],
                                 best_trigger["params"], direction)
        if _n_nonzero_signals(sig_f) < 3:
            continue
        trades_f = simulate(score[start:end], df.iloc[start:end],
                            sig_f, tp_m, tp_p, sl_m, sl_p, cfg)
        if len(trades_f) < 3:
            continue
        wf_results.append(compute_trade_metrics(trades_f))
    results["wfo"] = wf_results

    return results


# ══════════════════════════════════════════════════════════════════════════
#  SCANNER ESTIMATION
# ══════════════════════════════════════════════════════════════════════════
def scanner_estimation(scores_by_symbol, close_by_symbol, cfg):
    sc = cfg["scanner"]
    top_n = sc["top_n"]
    symbols = list(scores_by_symbol.keys())
    if len(symbols) < 2:
        return {"note": "insufficient_symbols"}

    min_len = min(len(scores_by_symbol[s]) for s in symbols)
    scores = np.stack([scores_by_symbol[s][:min_len] for s in symbols])
    closes = np.stack([close_by_symbol[s][:min_len] for s in symbols])

    results = {}
    for baseline in sc["baselines"]:
        if baseline == "always_btc":
            if "BTC" not in symbols:
                continue
            idx = symbols.index("BTC")
            rets = np.diff(closes[idx]) / np.where(closes[idx][:-1] > 0,
                                                   closes[idx][:-1], 1.0)
        elif baseline == "all_assets":
            rets = np.mean(
                np.diff(closes, axis=1) /
                np.where(closes[:, :-1] > 0, closes[:, :-1], 1.0),
                axis=0,
            )
        elif baseline == "top_3":
            top3_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-scores[:, t])[:top_n]
                r = np.diff(closes[order], axis=1)[:, t] / np.where(
                    closes[order, t] != 0, closes[order, t], 1.0)
                top3_rets.append(np.mean(r))
            rets = np.array(top3_rets)
        elif baseline == "leader_only":
            leader_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-scores[:, t])[:1]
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
#  REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════════
def generate_reports(all_reports, cfg, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_json_dump(_clean(all_reports), output_dir / "report_full.json")

    summary = {
        "n_assets": len(all_reports.get("per_asset", {})),
        "assets": list(all_reports.get("per_asset", {}).keys()),
        "ranking": all_reports.get("ranking", {}),
        "scanner_estimation": all_reports.get("scanner", {}),
        "explainability": all_reports.get("explainability", {}),
        "sensitivity": all_reports.get("sensitivity", {}),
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

    md_lines = ["# Score Laboratory Report v2", "",
                f"Generated: {datetime.now(timezone.utc).isoformat()}", ""]
    md_lines.append("## Global Ranking")
    md_lines.append("")
    if ranking:
        md_lines.append("| Rank | Symbol | Composite | Exp_bps | PF | Sharpe | IC |")
        md_lines.append("|------|--------|-----------|---------|----|----|-----|")
        for r in ranking:
            md_lines.append(
                f"| {r.get('rank')} | {r.get('symbol')} | "
                f"{r.get('composite', 0):.3f} | {r.get('Exp_bps', 0):.2f} | "
                f"{r.get('PF', 0)} | {r.get('Sharpe', 0):.2f} | "
                f"{r.get('IC_h1', 0):.4f} |")
        md_lines.append("")

    md_lines.append("## Direction Consistency Check")
    md_lines.append("")
    for sym, rep in all_reports.get("per_asset", {}).items():
        l8 = rep.get("lab8_direction", {})
        if isinstance(l8, dict) and "consistency" in l8:
            c = l8["consistency"]
            md_lines.append(
                f"- **{sym}**: long={c['long_N']}, short={c['short_N']}, "
                f"both={c['both_N']}, expected={c['expected_range']}, "
                f"ok={c['ok']}")
    md_lines.append("")

    md_lines.append("## Scanner Estimation")
    md_lines.append("")
    for k, v in all_reports.get("scanner", {}).items():
        md_lines.append(f"- **{k}**: mean={v.get('mean_bps', 0):+.2f}bps, "
                        f"sharpe={v.get('sharpe', 0):.2f}")
    md_lines.append("")

    (output_dir / "report.md").write_text("\n".join(md_lines), encoding="utf-8")
    log(f"Reports written to {output_dir}")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
def run_laboratory(cfg, symbols_override=None):
    head("SCORE LABORATORY v2 — SCIENTIFIC ANALYSIS")
    t0 = time.time()

    universe = cfg["universe"]
    symbols = symbols_override if symbols_override else universe["symbols"]
    days = universe["days"]

    log(f"Universe: {symbols}")
    log(f"Days: {days}")

    head("DATA DOWNLOAD")
    data = load_universe(symbols, days)
    if data is None or len(data) == 0:
        log("No data available")
        return None
    log(f"{len(data)} symbols loaded")

    head("PER-ASSET ANALYSIS")
    per_asset = {}
    scores_by_symbol = {}
    close_by_symbol = {}

    for sym, df in data.items():
        try:
            rep = analyze_asset(sym, df, cfg)
            per_asset[sym] = rep
            score, _ = compute_score(df, cfg)
            scores_by_symbol[sym] = score
            close_by_symbol[sym] = df["close"].values.astype(float)
        except Exception as e:
            log(f"{sym} failed: {e}")
            per_asset[sym] = {"symbol": sym, "status": "error", "error": str(e)}

    head("LAB 10 — RANKING")
    ranking = lab10_ranking(per_asset, cfg)
    log(f"Top 3: {[r['symbol'] for r in ranking['ranking'][:3]]}")

    head("LAB 11 — EXPLAINABILITY")
    explainability = lab11_explainability(per_asset, cfg)

    head("LAB 12 — SENSITIVITY")
    sensitivity = lab12_sensitivity(per_asset, data, cfg)

    head("LAB 13 — ROBUSTNESS")
    robustness = {}
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok" or sym not in data:
            continue
        best_dir, best_trigger = None, None
        best_exp = -1e9
        for d, dres in rep.get("directions", {}).items():
            t = dres.get("best_trigger")
            if t and isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                best_dir = d
                best_trigger = t
        if best_trigger is not None:
            score, _ = compute_score(data[sym], cfg)
            try:
                robustness[sym] = lab13_robustness(
                    score, data[sym], cfg, best_trigger, best_dir)
            except Exception as e:
                robustness[sym] = {"error": str(e)}

    head("SCANNER ESTIMATION")
    scanner = scanner_estimation(scores_by_symbol, close_by_symbol, cfg)

    all_reports = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "version": "v2",
            "symbols": list(data.keys()),
            "days": days,
            "runtime_sec": round(time.time() - t0, 1),
        },
        "per_asset": per_asset,
        "ranking": ranking,
        "explainability": explainability,
        "sensitivity": sensitivity,
        "robustness": robustness,
        "scanner": scanner,
    }

    head("REPORT GENERATION")
    generate_reports(all_reports, cfg, cfg["output"]["base_dir"])

    head("LABORATORY COMPLETE")
    log(f"Total time: {time.time() - t0:.1f}s")
    return all_reports


# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("Score Lab v2 self-test...")
    np.random.seed(SEED)
    n = 2000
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
        "capital": {"initial": 10000.0, "leverage": 1.0, "risk_per_trade": 0.01},
    }

    score, diag = compute_score(df, cfg)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))

    # Short bug fix test
    sig_long = generate_signals(score, "level", {"threshold": 70}, "long")
    sig_short = generate_signals(score, "level", {"threshold": 70}, "short")
    n_long = _n_nonzero_signals(sig_long)
    n_short = _n_nonzero_signals(sig_short)
    assert n_long > 0 and n_short > 0, f"signal counts: long={n_long}, short={n_short}"
    assert sig_short.sum() < 0 or sig_short.sum() == 0, "short signals should be <= 0"
    assert n_short == int((sig_short != 0).sum()), "nonzero count must match"
    assert n_short != sig_short.sum() or n_short == 0, "sum != nonzero for short"

    # Simulate long and short separately
    trades_long = simulate(score, df, sig_long, "atr", 2.0, "atr", 1.5, cfg)
    trades_short = simulate(score, df, sig_short, "atr", 2.0, "atr", 1.5, cfg)
    assert len(trades_long) > 0, "long trades should exist"
    assert len(trades_short) > 0, "short trades should exist"

    # Both should be between max and sum
    sig_both = generate_signals(score, "level", {"threshold": 70}, "both")
    trades_both = simulate(score, df, sig_both, "atr", 2.0, "atr", 1.5, cfg)
    assert len(trades_both) >= max(len(trades_long), len(trades_short)) - 2
    assert len(trades_both) <= len(trades_long) + len(trades_short) + 2

    # Metrics
    m_long = compute_metrics(trades_long, df=df, cfg=cfg)
    m_short = compute_metrics(trades_short, df=df, cfg=cfg)
    for key in ("N", "WR", "PF", "Exp_bps", "DD", "Sharpe", "Sortino",
                "CAGR", "Calmar", "Recovery"):
        assert key in m_long, f"missing {key} in long metrics"
        assert key in m_short, f"missing {key} in short metrics"

    # Risk of ruin
    ror = compute_risk_of_ruin(trades_long, n_sims=100)
    assert 0.0 <= ror <= 1.0

    print(f"  score in [{score.min():.1f}, {score.max():.1f}]")
    print(f"  signals: long={n_long}, short={n_short}")
    print(f"  trades: long={len(trades_long)}, short={len(trades_short)}, both={len(trades_both)}")
    print(f"  risk_of_ruin (long): {ror}")
    print("PASSED")


# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Score Laboratory v2")
    parser.add_argument("--config", default="score_lab.yml")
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
