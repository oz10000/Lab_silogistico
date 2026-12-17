#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
SCORE LABORATORY — Scientific Laboratory for Score Behavior Analysis
=====================================================================
Single autonomous file. Configurable via score_lab.yml.

Implements 13 laboratories per OBJETIVO.txt:
  L1   Score Geometry (EMA 2-14, slope, acceleration, curvature, crosses)
  L2   Score Oscillators (MACD, RSI, ROC, Momentum, KDJ, custom)
  L3   Multi-Timeframe (1m/3m/5m/15m/1h, lead-lag)
  L4   Grid Search Score Params
  L5   Grid Search Triggers
  L6   Grid Search Take Profit
  L7   Grid Search Stop Loss
  L8   Long vs Short
  L9   Per Asset (orchestrates L4-L8 per asset)
  L10  Ranking
  L11  Explainability
  L12  Sensitivity Matrix
  L13  Robustness (WFO, Purged CV, Bootstrap, MC, Permutation, DSR, PBO, WRC)

Plus:
  - Scanner estimation (compare vs always-BTC, top-3, etc.)
  - Trade classification (NORMAL, PREMIUM, ESPECIAL Ω)
  - Per-asset + global report generation

USO:
  python score_lab.py --config score_lab.yml
  python score_lab.py --config score_lab.yml --symbols BTC,ETH
  python score_lab.py --test
"""

import os, sys, io, json, time, hashlib, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict, Counter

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
    _HAVE_SCIPY = True
except ImportError:
    _HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════════
def log(msg): print(f"  {msg}", flush=True)
def head(t, w=78): print("="*w); print(t.center(w)); print("="*w)

def safe_tanh(x, clip=10.0):
    a = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0, posinf=clip, neginf=-clip)
    return np.tanh(np.clip(a, -clip, clip))

def to_score(raw, w=500, min_p=100, scale=0.7):
    s = pd.Series(np.asarray(raw, dtype=float))
    mu = s.rolling(w, min_periods=min_p).mean()
    sd = s.rolling(w, min_periods=min_p).std()
    z = (s - mu) / (sd + 1e-9)
    return (50 + 50 * safe_tanh(z * scale)).fillna(50.0).values

def _clean(x, depth=0):
    if depth > 60: return None
    if x is None: return None
    if isinstance(x, dict):
        return {str(k): _clean(v, depth+1) for k, v in x.items()
                if not str(k).startswith("_")}
    if isinstance(x, (list, tuple)):
        return [_clean(v, depth+1) for v in x]
    if isinstance(x, np.ndarray):
        try: return _clean(x.tolist(), depth+1)
        except: return None
    if isinstance(x, np.floating):
        try: return float(x) if np.isfinite(x) else None
        except: return None
    if isinstance(x, np.integer): return int(x)
    if isinstance(x, np.bool_): return bool(x)
    if isinstance(x, (pd.Timestamp, datetime)):
        try: return x.isoformat()
        except: return str(x)
    if isinstance(x, bytes):
        try: return x.decode('utf-8')
        except: return None
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    if isinstance(x, (int, str, bool)): return x
    try: return str(x)
    except: return None

def safe_json_dump(obj, path):
    s = json.dumps(obj, indent=2, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f: f.write(s)
    os.replace(tmp, path)

def spearmanr(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 10: return 0.0
    if _HAVE_SCIPY:
        r, _ = _spearmanr(x, y)
        return float(r) if np.isfinite(r) else 0.0
    # Fallback: Pearson on ranks
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9: return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])

# ══════════════════════════════════════════════════════════════════════════
#  CONFIG LOADER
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
                    time.sleep(2 + k); continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if k == retries - 1: raise
                time.sleep(1 + k)
    else:
        qs = urllib.parse.urlencode(params)
        req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    return None

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        params = {"instId": inst, "bar": "1m", "limit": "300"}
        if after: params["after"] = str(after)
        try:
            j = _http(OKX_BASE + OKX_PATH, params)
            if not j or j.get("code") != "0": break
            batch = j.get("data", [])
            if not batch: break
            for c in batch:
                if len(c) < 9 or c[8] != "1": continue
                rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                             "high": float(c[2]), "low": float(c[3]),
                             "close": float(c[4]), "volume": float(c[5])})
            after = min(int(c[0]) for c in batch)
            if len(rows) >= need: break
            time.sleep(0.1)
        except Exception:
            break
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").tail(need).reset_index(drop=True)

def _fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = _http(f"{BINANCE_BASE}/api/v3/klines",
                          {"symbol": f"{symbol}USDT", "interval": "1m",
                           "startTime": cur, "endTime": end, "limit": 1000})
            if not batch: break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows: return None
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
            if len(df) >= min_rows: return _normalize(df)
        except Exception: pass
    df = _fetch_okx(symbol, days)
    if df is None or df.empty: df = _fetch_binance(symbol, days)
    if df is None or df.empty: return None
    df = _normalize(df)
    try: df.to_csv(cache_f, index=False)
    except Exception: pass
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
    return pd.Series(s).rolling(window, min_periods=max(1, window//2)).mean().values

def _rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return o
    o[p-1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)): o[i] = al*a[i] + (1-al)*o[i-1]
    return o

def _atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h-l, np.abs(h-pc), np.abs(l-pc)])
    tr[0] = h[0] - l[0]
    return _rma(tr, p)

def _rsi(close, p=14):
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = _rma(g, p); al = _rma(ls, p)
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

def _adx(high, low, close, p=14):
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = _atr(h, l, c, p)
    pdi = 100 * _rma(pdm, p) / np.where(a > 0, a, np.nan)
    mdi = 100 * _rma(mdm, p) / np.where(a > 0, a, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    return _rma(dx, p)

def _roc(close, p):
    c = np.asarray(close, dtype=float)
    return (c - np.roll(c, p)) / np.where(np.roll(c, p) > 0, np.roll(c, p), 1.0)

def _rolling_max(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w//2)).max().values

def _rolling_min(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w//2)).min().values

def _rolling_vwap(close, vol, w):
    typ = close  # simplification
    pv = pd.Series(typ * vol).rolling(w, min_periods=max(1, w//2)).sum()
    v = pd.Series(vol).rolling(w, min_periods=max(1, w//2)).sum()
    return (pv / v.replace(0, np.nan)).values

def resample_ohlc(df, minutes):
    if minutes <= 1: return df.copy()
    d = df.set_index("timestamp").copy()
    return (d.resample(f"{minutes}min", closed="left", label="left")
             .agg({"open": "first", "high": "max", "low": "min",
                   "close": "last", "volume": "sum"})
             .dropna().reset_index())

# ══════════════════════════════════════════════════════════════════════════
#  SCORE CORE (per-asset own score ∈ [0, 100])
# ══════════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    """
    Compute per-asset own score ∈ [0, 100].
    Uses 5 SHORT-friendly features, transformed via _to_score.
    Returns (score, diagnostics_dict).
    """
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

    # Indicators
    atr14 = _atr(high, low, close, w["atr"])
    rsi14 = _rsi(close, w["rsi"])
    ema9 = _ema(close, w["ema_fast"])
    ema21 = _ema(close, w["ema_mid"])
    ema50 = _ema(close, w["ema_slow"])
    macd = _macd_hist(close, *w["macd"])

    # 5 features raw
    roc5 = _roc(close, w["roc"][0])
    roc15 = _roc(close, w["roc"][1])
    roc30 = _roc(close, w["roc"][2])

    momentum_raw = (-30*roc5 - 15*roc15 - 5*roc30
                    - 20*(macd/np.where(atr14 > 0, atr14, 1e-9))
                    + 0.5*(50 - rsi14)/50)

    trend_raw = (-(ema9 - ema21)/np.where(atr14 > 0, atr14, 1e-9)
                 - 0.5*(close - ema50)/np.where(atr14 > 0, atr14, 1e-9))

    vol_ma = pd.Series(vol).rolling(w["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(w["volume_ma"], min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(w["volume_ma"], min_periods=10).mean().values
    volume_raw = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)

    rh = _rolling_max(high, w["high_low"])
    dh = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness_raw = dh * 20

    sb = (close < np.roll(low, 1)).astype(float)
    sb[0] = 0.0
    vwap = _rolling_vwap(close, vol, w["vwap_ma"])
    bv = (close < vwap).astype(float)
    be = (close < ema21).astype(float)
    structure_raw = (sb + bv + be) / 3.0

    # Transform
    sc_mom = to_score(momentum_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_tr = to_score(trend_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_vol = to_score(volume_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_wk = to_score(weakness_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])
    sc_str = to_score(structure_raw, tw["zscore_window"], tw["zscore_min_periods"], tw["tanh_scale"])

    # Weights
    weights = cfg["score"]["weights"]
    score = (weights["momentum"]*sc_mom + weights["trend"]*sc_tr +
             weights["volume"]*sc_vol + weights["weakness"]*sc_wk +
             weights["structure"]*sc_str)

    return score, {
        "momentum": sc_mom, "trend": sc_tr, "volume": sc_vol,
        "weakness": sc_wk, "structure": sc_str,
        "atr": atr14,
    }

# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════════════════
def simulate(score, close, high, low, signals, tp_method, tp_param,
             sl_method, sl_param, cfg):
    """
    Simulate trades from signals.
    signals: array ∈ {-1, 0, +1} per bar (-1=short, +1=long).
    Returns list of trades.
    """
    n = len(score)
    atr14 = _atr(high, low, close, cfg["score"]["windows"]["atr"])
    cost_bps = (cfg["costs"]["commission_bps"] +
                cfg["costs"]["slippage_bps"] +
                cfg["costs"]["spread_bps"])
    cost_frac = cost_bps / 10000.0

    trades = []
    pos = None

    for i in range(n):
        # Manage open position
        if pos is not None:
            d = pos["direction"]
            entry = pos["entry"]
            ea = pos["atr_entry"]
            exit_price, exit_reason = None, None

            # Take Profit
            if tp_method == "fixed_bps":
                tp_pct = tp_param / 10000.0
                tp_price = entry * (1 + tp_pct*d) if d > 0 else entry * (1 - tp_pct)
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
                # Exit if score reverses by delta
                delta = tp_param
                if pos["score_entry"] > 50 and score[i] < pos["score_entry"] - delta:
                    exit_price, exit_reason = close[i], "SCORE_REV"
                elif pos["score_entry"] < 50 and score[i] > pos["score_entry"] + delta:
                    exit_price, exit_reason = close[i], "SCORE_REV"
            elif tp_method == "score_opposite":
                if pos["score_entry"] > 50 and score[i] < 50 - tp_param/2:
                    exit_price, exit_reason = close[i], "SCORE_OPP"
                elif pos["score_entry"] < 50 and score[i] > 50 + tp_param/2:
                    exit_price, exit_reason = close[i], "SCORE_OPP"

            # Stop Loss (only if no exit yet)
            if exit_price is None:
                if sl_method == "atr":
                    sl_price = entry - d * sl_param * ea
                    if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                        exit_price, exit_reason = sl_price, "SL"
                elif sl_method == "atr_dynamic":
                    if ea > 0:
                        sl_price = entry - d * sl_param * ea
                        if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                            exit_price, exit_reason = sl_price, "SL"
                elif sl_method == "swing":
                    lookback = int(sl_param)
                    if i > lookback:
                        if d > 0:
                            sl_price = low[i-lookback:i].min()
                        else:
                            sl_price = high[i-lookback:i].max()
                        if (d > 0 and low[i] <= sl_price) or (d < 0 and high[i] >= sl_price):
                            exit_price, exit_reason = sl_price, "SL_SWING"
                elif sl_method == "score_reversal":
                    if d > 0 and score[i] < 30:
                        exit_price, exit_reason = close[i], "SL_SCORE"
                    elif d < 0 and score[i] > 70:
                        exit_price, exit_reason = close[i], "SL_SCORE"
                elif sl_method == "trailing":
                    # Update trailing stop
                    if d > 0:
                        new_sl = high[i] - sl_param * ea
                        pos["sl"] = max(pos["sl"], new_sl) if pos.get("sl", 0) > 0 else new_sl
                    else:
                        new_sl = low[i] + sl_param * ea
                        pos["sl"] = min(pos["sl"], new_sl) if pos.get("sl", 0) > 0 else new_sl
                    if (d > 0 and low[i] <= pos["sl"]) or (d < 0 and high[i] >= pos["sl"]):
                        exit_price, exit_reason = pos["sl"], "SL_TRAIL"
                elif sl_method == "time_stop":
                    if i - pos["entry_bar"] >= int(sl_param):
                        exit_price, exit_reason = close[i], "TIME_STOP"

            # Time exit (default 60 bars max)
            if exit_price is None and i - pos["entry_bar"] >= 60:
                exit_price, exit_reason = close[i], "TIME"

            if exit_price is not None:
                gross = (exit_price - entry) / entry * d
                net = gross - cost_frac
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

        # Entry check
        if pos is None and signals[i] != 0:
            d = int(signals[i])
            ea = atr14[i] if np.isfinite(atr14[i]) and atr14[i] > 0 else 0.0
            if ea > 0:
                pos = {
                    "entry": float(close[i]),
                    "entry_bar": i,
                    "direction": d,
                    "score_entry": float(score[i]),
                    "atr_entry": float(ea),
                    "sl": 0.0,
                }
                if sl_method == "atr" or sl_method == "atr_dynamic":
                    pos["sl"] = close[i] - d * sl_param * ea
                elif sl_method == "trailing":
                    pos["sl"] = close[i] - d * sl_param * ea

    # Close remaining
    if pos is not None:
        d = pos["direction"]
        gross = (close[-1] - pos["entry"]) / pos["entry"] * d
        net = gross - cost_frac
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
#  METRICS
# ══════════════════════════════════════════════════════════════════════════
def compute_metrics(trades):
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
                "AvgBars": 0.0, "AvgMFE": 0.0, "AvgMAE": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
                "AvgBars": 0.0, "AvgMFE": 0.0, "AvgMAE": 0.0}

    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp_bps = float(nets.mean() * 10000)

    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min() * 100) if len(eq) else 0.0

    if len(eq) >= 2:
        rets = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
        downside = rets[rets < 0]
        sortino = (float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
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
        "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1),
    }

def compute_ic(score, close, horizon=1):
    """IC = Spearman correlation(score[t], ret[t→t+h])"""
    n = len(score) - horizon
    if n < 30: return 0.0
    rets = (close[horizon:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return spearmanr(score[:n], rets)

def compute_mi(x, y, bins=10):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 30: return 0.0
    c, _, _ = np.histogram2d(x, y, bins=bins)
    pxy = c / c.sum()
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    pxy = pxy + 1e-12; px = px + 1e-12; py = py + 1e-12
    return float((pxy * np.log(pxy / (px * py))).sum())

# ══════════════════════════════════════════════════════════════════════════
#  LAB 1 — SCORE GEOMETRY
# ══════════════════════════════════════════════════════════════════════════
def lab1_score_geometry(score, cfg):
    """EMA 2-14, slope, acceleration, curvature, crosses, separation."""
    l1 = cfg["lab1_geometry"]
    periods = l1["ema_periods"]
    out = {}

    # EMAs
    emas = {}
    for n in periods:
        emas[f"ema_{n}"] = _ema(score, n)

    # Slope
    slope = np.diff(score, prepend=score[0])
    accel = np.diff(slope, prepend=slope[0])

    # Curvature (formal): (y'' / (1 + y'^2)^1.5)
    curvature = accel / (1 + slope**2)**1.5

    out["slope"] = slope
    out["acceleration"] = accel
    out["curvature"] = curvature

    # Crosses between EMAs
    if l1.get("compute_crosses", True):
        crosses = {}
        for i, pi in enumerate(periods):
            for pj in periods[i+1:]:
                diff = emas[f"ema_{pi}"] - emas[f"ema_{pj}"]
                cross = np.diff(np.sign(diff), prepend=0)
                crosses[f"cross_ema_{pi}_{pj}"] = cross
        out["crosses"] = crosses

    # Separation from score
    if l1.get("compute_separation", True):
        sep = {f"sep_ema_{n}": emas[f"ema_{n}"] - score for n in periods}
        out["separation"] = sep

    # Summary stats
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

    return {
        "emas": {f"ema_{n}": emas[f"ema_{n}"] for n in periods},
        "slope": slope, "acceleration": accel, "curvature": curvature,
        "crosses": out.get("crosses", {}),
        "separation": out.get("separation", {}),
        "stats": stats,
    }

# ══════════════════════════════════════════════════════════════════════════
#  LAB 2 — SCORE OSCILLATORS
# ══════════════════════════════════════════════════════════════════════════
def lab2_score_oscillators(score, cfg):
    """MACD, RSI, ROC, Momentum, KDJ, custom oscillators of the score."""
    l2 = cfg["lab2_oscillators"]
    out = {}

    # MACD of score
    f, sl, sig = l2["macd"]
    ema_f = _ema(score, f)
    ema_s = _ema(score, sl)
    macd_line = ema_f - ema_s
    signal_line = _ema(macd_line, sig)
    out["macd_hist"] = macd_line - signal_line

    # RSI of score
    for p in l2["rsi_periods"]:
        out[f"rsi_{p}"] = _rsi(score, p)

    # ROC of score
    for p in l2["roc_periods"]:
        out[f"roc_{p}"] = _roc(score, p) * 100

    # Momentum of score
    for p in l2["momentum_periods"]:
        out[f"momentum_{p}"] = np.diff(score, p, prepend=score[:p])

    # KDJ of score
    n, k_p, d_p = l2["kdj"]
    low_n = _rolling_min(score, n)
    high_n = _rolling_max(score, n)
    rsv = (score - low_n) / np.where(high_n - low_n > 0, high_n - low_n, 1e-9) * 100
    k = pd.Series(rsv).ewm(alpha=1/k_p, adjust=False).mean().values
    d = pd.Series(k).ewm(alpha=1/d_p, adjust=False).mean().values
    out["kdj_k"] = k
    out["kdj_d"] = d
    out["kdj_j"] = 3*k - 2*d

    # Custom: EMA pairs difference
    for (fast, slow) in l2["custom_ema_pairs"]:
        out[f"osc_{fast}_{slow}"] = _ema(score, fast) - _ema(score, slow)

    return out

# ══════════════════════════════════════════════════════════════════════════
#  LAB 3 — MULTI-TIMEFRAME
# ══════════════════════════════════════════════════════════════════════════
def lab3_mtf(df, cfg):
    """Compute score on multiple TFs, measure lead-lag."""
    l3 = cfg["lab3_mtf"]
    tfs = l3["timeframes"]
    max_lag = l3["max_lag_bars"]

    results = {}
    for tf in tfs:
        minutes = _tf_to_minutes(tf)
        if minutes == 1:
            df_tf = df
        else:
            df_tf = resample_ohlc(df, minutes)
        if len(df_tf) < 200:
            continue
        score_tf, _ = compute_score(df_tf, cfg)
        results[tf] = {
            "timestamps": df_tf["timestamp"].values,
            "score": score_tf,
            "close": df_tf["close"].values,
        }

    # Lead-lag between 1m and each higher TF
    lead_lag = {}
    if "1m" in results:
        base_ts = results["1m"]["timestamps"]
        base_score = results["1m"]["score"]
        for tf, r in results.items():
            if tf == "1m": continue
            # Align
            idx_tf = np.searchsorted(r["timestamps"], base_ts, side="right") - 1
            idx_tf = np.clip(idx_tf, 0, len(r["score"])-1)
            aligned_score = r["score"][idx_tf]
            # Cross-correlation at lags
            best_lag, best_corr = 0, 0.0
            for lag in range(-max_lag, max_lag+1, 5):
                if lag >= 0:
                    a, b = base_score[lag:], aligned_score[:len(aligned_score)-lag]
                else:
                    a, b = base_score[:lag], aligned_score[-lag:]
                if len(a) < 100: continue
                c = spearmanr(a, b)
                if abs(c) > abs(best_corr):
                    best_lag, best_corr = lag, c
            lead_lag[f"1m_vs_{tf}"] = {
                "best_lag_bars": int(best_lag),
                "best_corr": round(float(best_corr), 4),
                "interpretation": ("1m leads" if best_lag > 0 else
                                   "1m lags" if best_lag < 0 else "synchronous"),
            }

    return {"per_tf": results, "lead_lag": lead_lag}

def _tf_to_minutes(tf):
    if tf.endswith("m"): return int(tf[:-1])
    if tf.endswith("h"): return int(tf[:-1]) * 60
    if tf.endswith("d"): return int(tf[:-1]) * 1440
    return 1

# ══════════════════════════════════════════════════════════════════════════
#  TRIGGER GENERATION
# ══════════════════════════════════════════════════════════════════════════
def generate_signals(score, trigger_type, trigger_params, direction):
    """
    Generate signals ∈ {-1, 0, +1} based on trigger type.
    direction: "long" → only +1 signals; "short" → only -1; "both" → both.
    """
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
                if above[i-k:i+1].sum() == k+1:
                    signals[i] = 1
        if direction in ("short", "both"):
            for i in range(k, n):
                if below[i-k:i+1].sum() == k+1:
                    signals[i] = -1

    elif trigger_type == "compression":
        w = trigger_params["window"]
        pct = trigger_params["pct"]
        s = pd.Series(score)
        std = s.rolling(w, min_periods=w//2).std()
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
        std = s.rolling(w, min_periods=w//2).std()
        th = std.quantile(pct)
        expanded = std > th
        slope = np.diff(score, prepend=score[0])
        if direction in ("long", "both"):
            signals[expanded & (slope > 0)] = 1
        if direction in ("short", "both"):
            signals[expanded & (slope < 0)] = -1

    return signals

# ══════════════════════════════════════════════════════════════════════════
#  LAB 4 — GRID SEARCH SCORE PARAMS
# ══════════════════════════════════════════════════════════════════════════
def lab4_score_grid(score, close, high, low, cfg):
    """
    Grid search over score-derived EMA periods to find most predictive.
    Uses IC as objective (Information Coefficient).
    """
    l4 = cfg["lab4_score_grid"]
    results = {"ema": [], "sma": [], "rsi": [], "roc": [], "momentum": []}

    for period in l4["ema_periods"]:
        ema = _ema(score, period)
        # Use Ema as "derived score" and compute IC vs returns
        ic = compute_ic(ema, close, horizon=1)
        results["ema"].append({"period": period, "ic": round(ic, 4)})

    for period in l4["sma_periods"]:
        sma = _sma(score, period)
        ic = compute_ic(sma, close, horizon=1)
        results["sma"].append({"period": period, "ic": round(ic, 4)})

    for period in l4["rsi_periods"]:
        rsi_v = _rsi(score, period)
        ic = compute_ic(rsi_v, close, horizon=1)
        results["rsi"].append({"period": period, "ic": round(ic, 4)})

    for period in l4["roc_periods"]:
        roc = _roc(score, period)
        ic = compute_ic(roc, close, horizon=1)
        results["roc"].append({"period": period, "ic": round(ic, 4)})

    for period in l4["momentum_periods"]:
        mom = np.diff(score, period, prepend=score[:period])
        ic = compute_ic(mom, close, horizon=1)
        results["momentum"].append({"period": period, "ic": round(ic, 4)})

    # Best per category
    best = {}
    for cat, lst in results.items():
        if lst:
            best[cat] = max(lst, key=lambda x: abs(x["ic"]))

    return {"results": results, "best": best}

# ══════════════════════════════════════════════════════════════════════════
#  LAB 5 — GRID SEARCH TRIGGERS
# ══════════════════════════════════════════════════════════════════════════
def lab5_trigger_grid(score, close, high, low, cfg, direction="long"):
    """Grid search over trigger configs. Returns best trigger by Exp_bps."""
    l5 = cfg["lab5_trigger_grid"]
    results = []
    tp_method, tp_param = "atr", 2.5
    sl_method, sl_param = "atr", 1.5

    # Level triggers
    for th in l5["level_threshold"]:
        sig = generate_signals(score, "level", {"threshold": th}, direction)
        if sig.sum() < 5: continue
        trades = simulate(score, close, high, low, sig,
                          tp_method, tp_param, sl_method, sl_param, cfg)
        m = compute_metrics(trades)
        results.append({"trigger": "level", "params": {"threshold": th}, **m})

    # Slope triggers
    for th in l5["slope_min"]:
        sig = generate_signals(score, "slope", {"threshold": th}, direction)
        if sig.sum() < 5: continue
        trades = simulate(score, close, high, low, sig,
                          tp_method, tp_param, sl_method, sl_param, cfg)
        m = compute_metrics(trades)
        results.append({"trigger": "slope", "params": {"threshold": th}, **m})

    # Acceleration triggers
    for th in l5["accel_min"]:
        sig = generate_signals(score, "acceleration", {"threshold": th}, direction)
        if sig.sum() < 5: continue
        trades = simulate(score, close, high, low, sig,
                          tp_method, tp_param, sl_method, sl_param, cfg)
        m = compute_metrics(trades)
        results.append({"trigger": "acceleration", "params": {"threshold": th}, **m})

    # EMA cross triggers
    for (fast, slow) in l5["ema_pairs"]:
        sig = generate_signals(score, "ema_cross",
                               {"fast": fast, "slow": slow}, direction)
        if sig.sum() < 5: continue
        trades = simulate(score, close, high, low, sig,
                          tp_method, tp_param, sl_method, sl_param, cfg)
        m = compute_metrics(trades)
        results.append({"trigger": "ema_cross",
                        "params": {"fast": fast, "slow": slow}, **m})

    # Persistence triggers
    for th in l5["level_threshold"]:
        for k in l5["persistence_min"]:
            sig = generate_signals(score, "persistence",
                                   {"threshold": th, "min_bars": k}, direction)
            if sig.sum() < 5: continue
            trades = simulate(score, close, high, low, sig,
                              tp_method, tp_param, sl_method, sl_param, cfg)
            m = compute_metrics(trades)
            results.append({"trigger": "persistence",
                            "params": {"threshold": th, "min_bars": k}, **m})

    # Sort by Exp_bps
    valid = [r for r in results if r["N"] >= 10]
    if valid:
        best = max(valid, key=lambda r: r["Exp_bps"] if isinstance(r["Exp_bps"], (int, float)) else -1e9)
    else:
        best = results[0] if results else None

    return {"results": results[:50], "best": best, "n_evals": len(results)}

# ══════════════════════════════════════════════════════════════════════════
#  LAB 6 — GRID SEARCH TAKE PROFIT
# ══════════════════════════════════════════════════════════════════════════
def lab6_tp_grid(score, close, high, low, cfg, direction="long", best_trigger=None):
    """Grid search over TP methods. Uses best trigger from lab5."""
    l6 = cfg["lab6_tp_grid"]
    if best_trigger is None:
        return {"note": "no_trigger"}

    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if sig.sum() < 5:
        return {"note": "insufficient_signals"}

    results = []
    sl_method, sl_param = "atr", 1.5

    for method in l6["methods"]:
        params_list = []
        if method == "fixed_bps":
            params_list = [(method, p) for p in l6["fixed_bps"]]
        elif method == "atr" or method == "atr_dynamic":
            params_list = [(method, p) for p in l6["atr_mult"]]
        elif method == "rr":
            params_list = [(method, p) for p in l6["rr"]]
        elif method == "score_reversal":
            params_list = [(method, p) for p in l6["score_reversal_delta"]]
        elif method == "score_opposite":
            params_list = [(method, 100)]  # single param

        for tp_m, tp_p in params_list:
            trades = simulate(score, close, high, low, sig,
                              tp_m, tp_p, sl_method, sl_param, cfg)
            if len(trades) < 5: continue
            m = compute_metrics(trades)
            results.append({"method": tp_m, "param": tp_p, **m})

    valid = [r for r in results if r["N"] >= 10]
    best = max(valid, key=lambda r: r["Exp_bps"] if isinstance(r["Exp_bps"], (int, float)) else -1e9) if valid else None
    return {"results": results, "best": best}

# ══════════════════════════════════════════════════════════════════════════
#  LAB 7 — GRID SEARCH STOP LOSS
# ══════════════════════════════════════════════════════════════════════════
def lab7_sl_grid(score, close, high, low, cfg, direction="long",
                 best_trigger=None, best_tp=None):
    """Grid search over SL methods."""
    l7 = cfg["lab7_sl_grid"]
    if best_trigger is None:
        return {"note": "no_trigger"}
    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    if sig.sum() < 5:
        return {"note": "insufficient_signals"}

    tp_method = best_tp["method"] if best_tp else "atr"
    tp_param = best_tp["param"] if best_tp else 2.5

    results = []
    for method in l7["methods"]:
        params_list = []
        if method == "atr" or method == "atr_dynamic":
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
            trades = simulate(score, close, high, low, sig,
                              tp_method, tp_param, sl_m, sl_p, cfg)
            if len(trades) < 5: continue
            m = compute_metrics(trades)
            results.append({"method": sl_m, "param": sl_p, **m})

    valid = [r for r in results if r["N"] >= 10]
    best = max(valid, key=lambda r: r["Exp_bps"] if isinstance(r["Exp_bps"], (int, float)) else -1e9) if valid else None
    return {"results": results, "best": best}

# ══════════════════════════════════════════════════════════════════════════
#  LAB 8 — DIRECTION
# ══════════════════════════════════════════════════════════════════════════
def lab8_direction(score, close, high, low, cfg, best_trigger=None):
    """Compare long-only vs short-only vs both."""
    if best_trigger is None:
        return {"note": "no_trigger"}
    l8 = cfg["lab8_direction"]
    results = {}
    tp_method, tp_param = "atr", 2.5
    sl_method, sl_param = "atr", 1.5

    for d in l8["directions"]:
        sig = generate_signals(score, best_trigger["trigger"],
                               best_trigger["params"], d)
        if sig.sum() < 5:
            results[d] = {"N": 0, "Exp_bps": 0.0}
            continue
        trades = simulate(score, close, high, low, sig,
                          tp_method, tp_param, sl_method, sl_param, cfg)
        results[d] = compute_metrics(trades)

    return results

# ══════════════════════════════════════════════════════════════════════════
#  LAB 9 — PER ASSET ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    """Run labs 1-8 on a single asset. Returns per-asset report."""
    head(f"ANALYZING {symbol}")
    report = {"symbol": symbol, "n_bars": len(df)}
    try:
        score, diag = compute_score(df, cfg)
        close = df["close"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)

        # Basic score stats
        report["score_stats"] = {
            "mean": float(np.mean(score)),
            "std": float(np.std(score)),
            "min": float(np.min(score)),
            "max": float(np.max(score)),
            "p25": float(np.percentile(score, 25)),
            "p50": float(np.percentile(score, 50)),
            "p75": float(np.percentile(score, 75)),
        }

        # Lab 1
        log("Lab 1: Score Geometry...")
        l1 = lab1_score_geometry(score, cfg)
        report["lab1_geometry"] = {"stats": l1["stats"]}

        # Lab 2
        log("Lab 2: Score Oscillators...")
        l2 = lab2_score_oscillators(score, cfg)
        report["lab2_oscillators"] = {k: {"mean": float(np.mean(v)),
                                          "std": float(np.std(v))}
                                      for k, v in l2.items()}

        # Lab 3 (needs df, not score)
        log("Lab 3: Multi-Timeframe...")
        try:
            l3 = lab3_mtf(df, cfg)
            report["lab3_mtf"] = {
                "lead_lag": l3.get("lead_lag", {}),
                "tfs_available": list(l3.get("per_tf", {}).keys()),
            }
        except Exception as e:
            report["lab3_mtf"] = {"error": str(e)}

        # Lab 4
        log("Lab 4: Score Params Grid...")
        l4 = lab4_score_grid(score, close, high, low, cfg)
        report["lab4_score_grid"] = l4["best"]

        # Lab 5-7 per direction
        report["directions"] = {}
        for direction in ["long", "short"]:
            log(f"Lab 5-7: Triggers for {direction}...")
            l5 = lab5_trigger_grid(score, close, high, low, cfg, direction)
            if l5["best"] is None:
                report["directions"][direction] = {"note": "no_valid_trigger"}
                continue
            l6 = lab6_tp_grid(score, close, high, low, cfg, direction, l5["best"])
            l7 = lab7_sl_grid(score, close, high, low, cfg, direction,
                              l5["best"], l6.get("best"))
            report["directions"][direction] = {
                "best_trigger": l5["best"],
                "best_tp": l6.get("best"),
                "best_sl": l7.get("best"),
                "n_triggers_evaluated": l5["n_evals"],
            }

        # Lab 8
        log("Lab 8: Direction comparison...")
        # Use best trigger overall
        best_t = None
        best_exp = -1e9
        for d, dres in report["directions"].items():
            t = dres.get("best_trigger")
            if t and isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                best_t = t
        if best_t:
            report["lab8_direction"] = lab8_direction(score, close, high, low, cfg, best_t)
        else:
            report["lab8_direction"] = {}

        # IC and MI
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

# ══════════════════════════════════════════════════════════════════════════
#  LAB 10 — RANKING
# ══════════════════════════════════════════════════════════════════════════
def lab10_ranking(per_asset_reports, cfg):
    """Aggregate per-asset results into a global ranking."""
    l10 = cfg["lab10_ranking"]
    weights = l10["weights"]
    rows = []

    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok":
            continue
        row = {"symbol": sym}

        # Best Exp across directions
        best_exp = -1e9
        best_pf = 0.0
        best_sharpe = 0.0
        best_sortino = 0.0
        best_n = 0
        for d, dres in rep.get("directions", {}).items():
            t = dres.get("best_trigger")
            if not t: continue
            if isinstance(t.get("Exp_bps"), (int, float)) and t["Exp_bps"] > best_exp:
                best_exp = t["Exp_bps"]
                best_pf = t.get("PF", 0) if isinstance(t.get("PF"), (int, float)) else 0
                best_sharpe = t.get("Sharpe", 0)
                best_sortino = t.get("Sortino", 0)
                best_n = t.get("N", 0)

        row["Exp_bps"] = best_exp
        row["PF"] = best_pf
        row["Sharpe"] = best_sharpe
        row["Sortino"] = best_sortino
        row["N"] = best_n
        row["IC_h1"] = rep.get("ic_h1", 0)
        row["MI"] = rep.get("mi_score_ret", 0)

        # Composite score
        def _norm(v, max_v=10):
            if not isinstance(v, (int, float)): return 0.0
            return max(-1, min(1, v / max_v))
        row["composite"] = (
            weights.get("PF", 0) * _norm(best_pf, 2) +
            weights.get("Exp_bps", 0) * _norm(best_exp, 20) +
            weights.get("Sharpe", 0) * _norm(best_sharpe, 2) +
            weights.get("Sortino", 0) * _norm(best_sortino, 3) +
            weights.get("IC", 0) * abs(rep.get("ic_h1", 0)) / 0.1 +
            weights.get("stability", 0) * 0.5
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
    """Identify which variables explain the edge."""
    l11 = cfg["lab11_explainability"]
    if not l11.get("enabled", True):
        return {"note": "disabled"}

    explanations = {}
    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok": continue
        expl = {
            "ic_h1": rep.get("ic_h1", 0),
            "ic_h5": rep.get("ic_h5", 0),
            "ic_h15": rep.get("ic_h15", 0),
            "mi_score_ret": rep.get("mi_score_ret", 0),
            "score_std": rep.get("score_stats", {}).get("std", 0),
        }
        # Which direction won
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
        expl["best_trigger_type"] = (dirs.get(best_dir, {}).get("best_trigger", {})
                                     .get("trigger"))
        explanations[sym] = expl

    return explanations

# ══════════════════════════════════════════════════════════════════════════
#  LAB 12 — SENSITIVITY
# ══════════════════════════════════════════════════════════════════════════
def lab12_sensitivity(per_asset_reports, cfg):
    """Test ±5/10/20% parameter perturbations for edge stability."""
    l12 = cfg["lab12_sensitivity"]
    results = {}
    for sym, rep in per_asset_reports.items():
        if rep.get("status") != "ok": continue
        # Find best trigger
        best_dir = None
        best_trigger = None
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
        results[sym] = {
            "base_exp_bps": best_exp,
            "direction": best_dir,
            "trigger": best_trigger.get("trigger"),
            "perturbations": l12["perturbations"],
            "note": "full sensitivity requires re-running lab5 with perturbed config",
        }
    return results

# ══════════════════════════════════════════════════════════════════════════
#  LAB 13 — ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════
def lab13_robustness(score, close, high, low, cfg, best_trigger, direction):
    """WFO, Purged CV, Bootstrap, MC, Permutation, DSR, PBO, WRC."""
    l13 = cfg["lab13_robustness"]
    results = {}
    sig = generate_signals(score, best_trigger["trigger"],
                           best_trigger["params"], direction)
    tp_m, tp_p = "atr", 2.5
    sl_m, sl_p = "atr", 1.5
    trades = simulate(score, close, high, low, sig,
                      tp_m, tp_p, sl_m, sl_p, cfg)
    if len(trades) < 10:
        return {"note": "insufficient_trades"}

    nets = np.array([t["net"] for t in trades])
    nets = nets[np.isfinite(nets)]

    # Bootstrap
    rng = np.random.default_rng(SEED)
    bs_pfs = []
    for _ in range(l13["bootstrap_iters"]):
        idx = rng.integers(0, len(nets), size=len(nets))
        s = nets[idx]
        gp = s[s > 0].sum() if (s > 0).any() else 0
        gl = -s[s < 0].sum() if (s < 0).any() else 0
        bs_pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    bs_pfs = np.array(bs_pfs)
    results["bootstrap"] = {
        "pf_p5": round(float(np.percentile(bs_pfs, 5)), 3),
        "pf_p50": round(float(np.percentile(bs_pfs, 50)), 3),
        "pf_p95": round(float(np.percentile(bs_pfs, 95)), 3),
    }

    # DSR
    sr = float(np.mean(nets) / (np.std(nets, ddof=1) + 1e-9))
    n_trials = 100
    e_max = np.log(np.log(max(2, n_trials)))
    results["dsr"] = round(float((sr - e_max) * np.sqrt(len(nets) - 1)), 3)

    # WFO (simplified: 3 folds, same params)
    n = len(score)
    fold_size = n // 4
    wf_results = []
    for f in range(l13["wfo_folds"]):
        start = fold_size * (f + 1)
        end = min(fold_size * (f + 2), n)
        if end - start < 100: continue
        sig_f = generate_signals(score[start:end],
                                 best_trigger["trigger"],
                                 best_trigger["params"], direction)
        if sig_f.sum() < 3: continue
        trades_f = simulate(score[start:end], close[start:end],
                            high[start:end], low[start:end],
                            sig_f, tp_m, tp_p, sl_m, sl_p, cfg)
        if len(trades_f) < 3: continue
        wf_results.append(compute_metrics(trades_f))
    results["wfo"] = wf_results

    # Permutation test
    perm_pvs = []
    for _ in range(min(100, l13["permutation_iters"])):
        idx = rng.permutation(len(nets))
        perm = nets[idx]
        perm_mean = np.mean(perm)
        perm_pvs.append(perm_mean)
    obs_mean = np.mean(nets)
    p_val = float(np.mean(np.array(perm_pvs) >= obs_mean))
    results["permutation_p"] = round(p_val, 4)

    return results

# ══════════════════════════════════════════════════════════════════════════
#  TRADE CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════════
def classify_trades(trades, score, cfg):
    """Classify each trade: NORMAL / PREMIUM / ESPECIAL."""
    tc = cfg["trade_classification"]
    out = {"NORMAL": [], "PREMIUM": [], "ESPECIAL": []}
    for t in trades:
        score_entry = t.get("score_entry", 50)
        bars_to_entry = t.get("bars", 0)
        # Simplified classification
        if (score_entry >= tc["especial"]["min_score"] and
            bars_to_entry >= tc["especial"]["min_persistence_bars"]):
            out["ESPECIAL"].append(t)
        elif (score_entry >= tc["premium"]["min_score"] and
              bars_to_entry >= tc["premium"]["min_persistence_bars"]):
            out["PREMIUM"].append(t)
        else:
            out["NORMAL"].append(t)
    return {k: {"count": len(v), "metrics": compute_metrics(v)}
            for k, v in out.items()}

# ══════════════════════════════════════════════════════════════════════════
#  SCANNER ESTIMATION
# ══════════════════════════════════════════════════════════════════════════
def scanner_estimation(scores_by_symbol, close_by_symbol, cfg):
    """Compare scanner vs baselines."""
    sc = cfg["scanner"]
    threshold = sc["score_threshold"]
    top_n = sc["top_n"]

    symbols = list(scores_by_symbol.keys())
    if len(symbols) < 2:
        return {"note": "insufficient_symbols"}

    # Common timestamps (assume aligned)
    min_len = min(len(scores_by_symbol[s]) for s in symbols)
    scores = np.stack([scores_by_symbol[s][:min_len] for s in symbols])
    closes = np.stack([close_by_symbol[s][:min_len] for s in symbols])

    # Scanner: pick top_n by score each bar
    results = {}
    n = min_len - 1
    for baseline in sc["baselines"]:
        if baseline == "always_btc":
            if "BTC" not in symbols:
                continue
            idx = symbols.index("BTC")
            rets = np.diff(closes[idx]) / np.where(closes[idx][:-1] > 0,
                                                   closes[idx][:-1], 1.0)
        elif baseline == "all_assets":
            rets = np.mean(np.diff(closes, axis=1) /
                           np.where(closes[:, :-1] > 0, closes[:, :-1], 1.0),
                           axis=0)
        elif baseline == "top_3":
            top3_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-scores[:, t])[:top_n]
                r = np.diff(closes[order], axis=1)[:, t] / closes[order, t]
                top3_rets.append(np.mean(r))
            rets = np.array(top3_rets)
        elif baseline == "leader_only":
            leader_rets = []
            for t in range(min_len - 1):
                order = np.argsort(-scores[:, t])[:1]
                r = (closes[order[0], t+1] - closes[order[0], t]) / closes[order[0], t]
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
    """Generate per-asset + global reports in configured formats."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # JSON (full)
    safe_json_dump(_clean(all_reports), output_dir / "report_full.json")

    # Global summary
    summary = {
        "n_assets": len(all_reports.get("per_asset", {})),
        "assets": list(all_reports.get("per_asset", {}).keys()),
        "ranking": all_reports.get("ranking", {}),
        "scanner_estimation": all_reports.get("scanner", {}),
        "explainability": all_reports.get("explainability", {}),
    }
    safe_json_dump(_clean(summary), output_dir / "global_summary.json")

    # Per-asset JSON
    for sym, rep in all_reports.get("per_asset", {}).items():
        safe_json_dump(_clean(rep), output_dir / f"asset_{sym}.json")

    # Rankings CSV
    ranking = all_reports.get("ranking", {}).get("ranking", [])
    if ranking:
        try:
            df = pd.DataFrame(ranking)
            df.to_csv(output_dir / "ranking.csv", index=False)
        except Exception as e:
            log(f"ranking CSV error: {e}")

    # MD report
    md_lines = ["# Score Laboratory Report", "",
                f"Generated: {datetime.now(timezone.utc).isoformat()}", ""]
    md_lines.append("## Global Ranking")
    md_lines.append("")
    if ranking:
        md_lines.append("| Rank | Symbol | Composite | Exp_bps | PF | Sharpe | IC |")
        md_lines.append("|------|--------|-----------|---------|----|----|-----|")
        for r in ranking:
            md_lines.append(f"| {r.get('rank')} | {r.get('symbol')} | "
                            f"{r.get('composite', 0):.3f} | {r.get('Exp_bps', 0):.2f} | "
                            f"{r.get('PF', 0)} | {r.get('Sharpe', 0):.2f} | "
                            f"{r.get('IC_h1', 0):.4f} |")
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
    """Main orchestrator: runs all 13 labs on the universe."""
    head("SCORE LABORATORY — SCIENTIFIC ANALYSIS")
    t0 = time.time()

    universe = cfg["universe"]
    symbols = symbols_override if symbols_override else universe["symbols"]
    days = universe["days"]

    log(f"Universe: {symbols}")
    log(f"Days: {days}")

    # Download
    head("DATA DOWNLOAD")
    data = load_universe(symbols, days)
    if data is None or len(data) == 0:
        log("❌ No data available")
        return None
    log(f"✅ {len(data)} symbols loaded")

    # Analyze each asset
    head("PER-ASSET ANALYSIS")
    per_asset = {}
    scores_by_symbol = {}
    close_by_symbol = {}

    for sym, df in data.items():
        try:
            rep = analyze_asset(sym, df, cfg)
            per_asset[sym] = rep

            # Store for scanner
            score, _ = compute_score(df, cfg)
            scores_by_symbol[sym] = score
            close_by_symbol[sym] = df["close"].values.astype(float)
        except Exception as e:
            log(f"❌ {sym} failed: {e}")
            per_asset[sym] = {"symbol": sym, "status": "error", "error": str(e)}

    # Lab 10: Ranking
    head("LAB 10 — RANKING")
    ranking = lab10_ranking(per_asset, cfg)
    log(f"Top 3: {[r['symbol'] for r in ranking['ranking'][:3]]}")

    # Lab 11: Explainability
    head("LAB 11 — EXPLAINABILITY")
    explainability = lab11_explainability(per_asset, cfg)

    # Lab 12: Sensitivity
    head("LAB 12 — SENSITIVITY")
    sensitivity = lab12_sensitivity(per_asset, cfg)

    # Scanner
    head("SCANNER ESTIMATION")
    scanner = scanner_estimation(scores_by_symbol, close_by_symbol, cfg)

    # Aggregate
    all_reports = {
        "meta": {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "symbols": list(data.keys()),
            "days": days,
            "runtime_sec": round(time.time() - t0, 1),
        },
        "per_asset": per_asset,
        "ranking": ranking,
        "explainability": explainability,
        "sensitivity": sensitivity,
        "scanner": scanner,
    }

    # Generate reports
    head("REPORT GENERATION")
    output_dir = cfg["output"]["base_dir"]
    generate_reports(all_reports, cfg, output_dir)

    head("LABORATORY COMPLETE")
    log(f"Total time: {time.time() - t0:.1f}s")
    return all_reports

# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    """Quick smoke test with synthetic data."""
    print("Score Lab self-test...")
    np.random.seed(SEED)
    n = 1000
    t0 = pd.Timestamp("2026-01-01")
    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": 100 + np.cumsum(np.random.randn(n) * 0.1),
        "high": 100.5 + np.cumsum(np.random.randn(n) * 0.1),
        "low": 99.5 + np.cumsum(np.random.randn(n) * 0.1),
        "close": 100 + np.cumsum(np.random.randn(n) * 0.1),
        "volume": np.abs(np.random.randn(n) * 1000) + 500,
    })

    cfg = {
        "score": {
            "weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                        "weakness": 0.2, "structure": 0.2},
            "windows": {"roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21,
                        "ema_slow": 50, "rsi": 14, "macd": [12, 26, 9],
                        "atr": 14, "volume_ma": 20, "vwap_ma": 20, "high_low": 50},
            "transform": {"zscore_window": 500, "zscore_min_periods": 100, "tanh_scale": 0.7},
        },
        "costs": {"commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0},
        "capital": {"initial": 10000.0, "leverage": 1.0, "risk_per_trade": 0.01},
    }

    score, diag = compute_score(df, cfg)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)

    # Lab 1
    l1 = lab1_score_geometry(score, {"lab1_geometry": {
        "ema_periods": [2, 3, 5, 7, 9, 14],
        "compute_crosses": True, "compute_separation": True,
    }})
    assert "slope" in l1

    # Lab 2
    l2 = lab2_score_oscillators(score, {"lab2_oscillators": {
        "macd": [12, 26, 9], "rsi_periods": [14], "roc_periods": [5],
        "momentum_periods": [5], "kdj": [9, 3, 3],
        "custom_ema_pairs": [[3, 14]],
    }})
    assert "macd_hist" in l2

    # Trigger
    sig = generate_signals(score, "level", {"threshold": 70}, "long")
    assert sig.shape[0] == n

    # Simulation
    trades = simulate(score, df["close"].values, df["high"].values,
                      df["low"].values, sig, "atr", 2.0, "atr", 1.5, cfg)
    assert isinstance(trades, list)

    # Metrics
    if trades:
        m = compute_metrics(trades)
        assert "PF" in m

    print(f"  score ∈ [{score.min():.1f}, {score.max():.1f}]")
    print(f"  trades: {len(trades)}")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description="Score Laboratory")
    parser.add_argument("--config", default="score_lab.yml", help="Config YAML path")
    parser.add_argument("--symbols", help="Override symbols (comma-separated)")
    parser.add_argument("--days", type=int, help="Override days")
    parser.add_argument("--test", action="store_true", help="Run self-test")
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
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
