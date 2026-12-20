#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WagnerShanktoys.py — Research Backtester for XRP & DOGE
========================================================

Laboratorio de investigación que:
  1. Caracteriza matemáticamente XRP y DOGE (huella estadística).
  2. Optimiza la gestión de la operación (BE, TP, SL, Trailing).
  3. Construye una matriz exhaustiva de configuraciones.
  4. Genera un modelo de similitud reutilizable.

Reutiliza EXACTAMENTE del proyecto original daps_golden_doge_scanner.py:
  - Descarga de velas (multi-exchange con fallback).
  - DOG Indicator (coeficientes congelados, z-score w=500, min_periods=100).

Uso:
  python WagnerShanktoys.py --config WagnerShanktoys.yml
  python WagnerShanktoys.py --config WagnerShanktoys.yml --symbols XRP
  python WagnerShanktoys.py --test
  python WagnerShanktoys.py --config WagnerShanktoys.yml --scan-candidates BTC,ETH,SOL

Salida: archivos .txt en ./results/ (sin CSV, sin gráficos, sin HTML).
Consola: tablas ASCII.

Autor: WagnerShanktoys Research Lab
"""

import os, sys, json, time, math, argparse, shutil, traceback
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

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
    from multiprocessing import Pool
    _HAVE_MP = True
except ImportError:
    _HAVE_MP = False

# ══════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR    = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR   = os.path.join(BASE_DIR, "cache")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

SEED = 42
np.random.seed(SEED)

RESET="\033[0m"; BOLD="\033[1m"; GREEN="\033[92m"; RED="\033[91m"
YELLOW="\033[93m"; CYAN="\033[96m"; GRAY="\033[90m"; MAGENTA="\033[95m"

# ══════════════════════════════════════════════════════════════════════════
# LOGGING
# ══════════════════════════════════════════════════════════════════════════
def log(msg, color=None):
    if color: print(f"  {color}{msg}{RESET}", flush=True)
    else:     print(f"  {msg}", flush=True)

def head(title, w=78):
    print(); print("═"*w); print(title.center(w)); print("═"*w)

def sub(title, w=78):
    print(f"  ── {title} " + "─"*max(1, w-len(title)-5))

# ══════════════════════════════════════════════════════════════════════════
# SAFE MATH
# ══════════════════════════════════════════════════════════════════════════
def _safe_div(a, b, default=0.0):
    try:
        if b == 0 or not np.isfinite(b): return default
        return float(a) / float(b)
    except Exception:
        return default

def _safe_tanh(x, clip=10.0):
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0,
                      posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_series else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    """DOG z-score → 0..100. EXACT from original."""
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    s = raw.astype(float)
    mu = s.rolling(w, min_periods=min_periods).mean()
    sd = s.rolling(w, min_periods=min_periods).std().where(
        lambda x: x > sd_floor, sd_floor)
    z = (s - mu) / sd
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

def _ts_int(series):
    if not pd.api.types.is_datetime64_any_dtype(series):
        series = pd.to_datetime(series, errors="coerce", utc=True)
    return series.astype("int64").values

# ══════════════════════════════════════════════════════════════════════════
# ASCII TABLE
# ══════════════════════════════════════════════════════════════════════════
def render_table(headers, rows, align=None, max_width=132):
    if not rows:
        return ["  (no data)"]
    if align is None:
        align = ['<']*len(headers)
    str_rows    = [[str(c) if c is not None else '' for c in r] for r in rows]
    str_headers = [str(h) for h in headers]

    widths = [len(h) for h in str_headers]
    for r in str_rows:
        for i, c in enumerate(r):
            if i < len(widths):
                widths[i] = max(widths[i], len(c))

    # Cap
    max_iter = 500
    while sum(widths) + 3*(len(widths)-1) > max_width and max_iter > 0:
        i_max = widths.index(max(widths))
        if widths[i_max] <= 4: break
        widths[i_max] -= 1
        max_iter -= 1

    def fmt(cells):
        parts = []
        for i, c in enumerate(cells):
            if i >= len(widths): break
            w = widths[i]
            if len(c) > w:
                c = c[:max(1, w-1)] + "…" if w > 1 else c[:w]
            parts.append(f"{c:{align[i]}{w}}")
        return "  " + " | ".join(parts)

    lines = [fmt(str_headers)]
    lines.append("  " + "─+" .join("─"*w for w in widths) + "─")
    for r in str_rows:
        lines.append(fmt(r))
    return lines

def print_table(headers, rows, align=None):
    for line in render_table(headers, rows, align=align):
        print("  " + line)

# ══════════════════════════════════════════════════════════════════════════
# YAML CONFIG
# ══════════════════════════════════════════════════════════════════════════
def load_yaml(path):
    if not _HAVE_YAML:
        raise RuntimeError("PyYAML no instalado. pip install pyyaml")
    with open(path, "r", encoding="utf-8") as f:
        return _yaml.safe_load(f)

def deep_merge(base, override):
    result = dict(base)
    for k, v in (override or {}).items():
        if k in result and isinstance(result[k], dict) and isinstance(v, dict):
            result[k] = deep_merge(result[k], v)
        else:
            result[k] = v
    return result

DEFAULTS = {
    "symbols": ["XRP/USDT", "DOGE/USDT"],
    "timeframe": "1m",
    "days": 60,
    "warmup_bars": 300,
    "score_threshold": 20.0,
    "session": "ALL",
    "costs": {
        "commission_bps": 4.0,
        "slippage_bps": 2.0,
        "spread_bps": 1.0,
    },
    "optimization": {
        "break_even": {
            "trigger_min_pct": 0.0,
            "trigger_max_pct": 1.0,
            "trigger_step_pct": 0.1,
            "offset_min_pct": 0.0,
            "offset_max_pct": 0.2,
            "offset_step_pct": 0.1,
        },
        "take_profit": {
            "rr_min": 1.0, "rr_max": 3.0, "rr_step": 0.5,
        },
        "stop_loss": {
            "methods": ["atr"],
            "atr_min": 1.5, "atr_max": 3.0, "atr_step": 0.5,
        },
        "trailing": {
            "modes": ["none", "immediate", "activation"],
            "activation_pct_values": [0.3, 0.6],
            "distance_atr_values": [1.0],
        },
        "matrix": {"enabled": True, "coarse_only": False},
    },
    "robustness": {
        "wfo_folds": 4,
        "mc_iterations": 500,
        "bootstrap_iterations": 500,
        "sensitivity_range": 0.2,
    },
    "similarity": {
        "reference_symbols": ["XRP", "DOGE"],
        "weights": {
            "volatility": 0.20,
            "atr_pct": 0.20,
            "signal_freq": 0.20,
            "score_std": 0.15,
            "score_slope_std": 0.15,
            "return_kurtosis": 0.10,
        },
        "candidate_lookback_days": 7,
    },
    "output": {
        "dir": "results",
        "save_trades": True,
        "save_grid": True,
        "save_report": True,
    },
}

# ══════════════════════════════════════════════════════════════════════════
# DATA FETCH — REUTILIZADO DE daps_golden_doge_scanner.py
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 ** attempt); continue
                r.raise_for_status()
                return r.json()
            else:
                qs = urllib.parse.urlencode(params or {})
                req = urllib.request.Request(
                    f"{url}?{qs}" if qs else url,
                    headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
        except Exception:
            if attempt < retries - 1:
                time.sleep(2 ** attempt)
    return None

def _normalize(df):
    if df is None or df.empty: return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns: return None
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp")
              .sort_values("timestamp")
              .reset_index(drop=True))

def _rows_to_df(rows):
    if not rows: return None
    return _normalize(pd.DataFrame(rows).drop_duplicates("timestamp"))

def _fetch_binance(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.binance.com/api/v3/klines",
                       {"symbol": f"{symbol}USDT", "interval": "1m",
                        "startTime": cur, "endTime": end, "limit": 1000})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(j[-1][0]) + 60000
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_bybit(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.bybit.com/v5/market/kline",
                       {"category": "spot", "symbol": f"{symbol}USDT",
                        "interval": "1", "start": cur, "end": end, "limit": 1000})
        batch = (j or {}).get("result", {}).get("list", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                         "high": float(k[2]), "low": float(k[3]),
                         "close": float(k[4]), "volume": float(k[5])})
        cur = int(batch[-1][0]) + 60000
        time.sleep(0.15)
    return _rows_to_df(rows)

def _fetch_kucoin(symbol, days):
    end = int(time.time() * 1000); start = end - days * 86400 * 1000
    rows, cur = [], end
    while cur > start:
        j = _http_json("https://api.kucoin.com/api/v1/market/candles",
                       {"symbol": f"{symbol}-USDT", "type": "1min",
                        "startAt": (cur - 1500 * 60000) // 1000,
                        "endAt": cur // 1000})
        batch = (j or {}).get("data", [])
        if not batch: break
        for k in batch:
            if len(k) < 6: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[1]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[5])})
        oldest = min(int(k[0]) * 1000 for k in batch)
        if oldest >= cur: break
        cur = oldest - 60000
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_gateio(symbol, days):
    end = int(time.time()); start = end - days * 86400
    rows, cur = [], start
    while cur < end:
        j = _http_json("https://api.gateio.ws/api/v4/spot/candlesticks",
                       {"currency_pair": f"{symbol}_USDT", "interval": "1m",
                        "from": cur, "to": min(cur + 1000 * 60, end)})
        if not j or not isinstance(j, list): break
        for k in j:
            if len(k) < 7: continue
            rows.append({"timestamp": int(k[0]) * 1000, "open": float(k[5]),
                         "high": float(k[3]), "low": float(k[4]),
                         "close": float(k[2]), "volume": float(k[6])})
        cur = int(j[-1][0]) + 60
        time.sleep(0.05)
    return _rows_to_df(rows)

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"; need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 100) + 20):
        params = {"instId": inst, "bar": "1m", "limit": "100"}
        if after: params["after"] = str(after)
        j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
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
        time.sleep(0.12)
    return _rows_to_df(rows)

EXCHAIN = ["binance", "bybit", "kucoin", "gateio", "okx"]
FETCHERS = {"binance": _fetch_binance, "bybit": _fetch_bybit,
            "kucoin": _fetch_kucoin, "gateio": _fetch_gateio, "okx": _fetch_okx}

def fetch_recent(symbol, days, offline=False):
    """Descarga N días de velas 1m. Fallback multi-exchange."""
    sym_clean = symbol.split("/")[0].upper() if "/" in symbol else symbol.upper()
    cache_f = os.path.join(CACHE_DIR, f"{sym_clean}_1m_{days}d.csv")

    if offline and os.path.exists(cache_f):
        try:
            df = _normalize(pd.read_csv(cache_f))
            return df if df is not None and len(df) > 100 else None
        except Exception:
            return None

    # Try cache first (valid if recent enough)
    if os.path.exists(cache_f):
        try:
            mtime = os.path.getmtime(cache_f)
            if time.time() - mtime < 3600:  # cache < 1h old
                df = _normalize(pd.read_csv(cache_f))
                if df is not None and len(df) >= days * 1440 * 0.5:
                    log(f"[{sym_clean}] cache hit: {len(df)} barras", GRAY)
                    return df
        except Exception:
            pass

    for name in EXCHAIN:
        try:
            df = FETCHERS[name](sym_clean, days)
            if df is not None and len(df) >= 500:
                try: df.to_csv(cache_f, index=False)
                except Exception: pass
                log(f"[{sym_clean}] {name}: {len(df)} velas", GREEN)
                return df
            log(f"[{sym_clean}] {name}: sin datos suficientes", YELLOW)
        except Exception as e:
            log(f"[{sym_clean}] {name}: {type(e).__name__}", YELLOW)

    log(f"[{sym_clean}] todos los fallbacks fallaron", RED)
    return None

# ══════════════════════════════════════════════════════════════════════════
# DOG INDICATOR — REUTILIZADO EXACTAMENTE
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float); o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2: return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0); ls = np.where(d < 0, -d, 0.0)
    ag, al = rma(g, p).values, rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def compute_dog_score(df):
    """
    DOG Indicator scoring — EXACT reuse from original.
    Returns (score_array, atr_array, components_dict).
    """
    n = len(df)
    if n < 100:
        z = np.full(n, 50.0, dtype=np.float32)
        return z, np.full(n, np.nan, dtype=np.float32), {
            "momentum": z.copy(), "trend": z.copy(), "volume": z.copy(),
            "weakness": z.copy(), "structure": z.copy()}

    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values

    atr_series = atr(d, 14)
    rsi_series = rsi(d["close"], 14).values
    e9 = d["close"].ewm(span=9, adjust=False).mean().values
    e21 = d["close"].ewm(span=21, adjust=False).mean().values
    e50 = d["close"].ewm(span=50, adjust=False).mean().values
    mh = macd_hist(d["close"]).values

    atr_safe = np.where(np.isfinite(atr_series) & (atr_series > 0),
                        atr_series, np.nan)

    roc5 = np.roll(close, 5)
    roc15 = np.roll(close, 15)
    roc30 = np.roll(close, 30)
    r5 = (close - roc5) / np.where(roc5 > 0, roc5, 1.0)
    r15 = (close - roc15) / np.where(roc15 > 0, roc15, 1.0)
    r30 = (close - roc30) / np.where(roc30 > 0, roc30, 1.0)

    momentum = (-30 * r5 - 15 * r15 - 5 * r30
                - 20 * (mh / atr_safe)
                + 0.5 * (50 - rsi_series) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    trend = (-(e9 - e21) / atr_safe
             - 0.5 * (close - e50) / atr_safe)
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bull_ma = pd.Series(bull).rolling(20, min_periods=10).mean().values
    bear_ma = pd.Series(bear).rolling(20, min_periods=10).mean().values
    volume_comp = (bull_ma - bear_ma) / np.where(vol_ma > 0, vol_ma, 1e-9)
    volume_comp = np.nan_to_num(volume_comp, nan=0.0, posinf=0.0, neginf=0.0)

    rh = pd.Series(high).rolling(50, min_periods=25).max().values
    weakness = np.nan_to_num(20 * (close - rh) / np.where(rh > 0, rh, 1e-9),
                             nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float); broke_low[0] = 0.0
    vwap_n = pd.Series(close * vol).rolling(20, min_periods=10).sum().values
    vwap_d = pd.Series(vol).rolling(20, min_periods=10).sum().values
    vwap = vwap_n / np.where(vwap_d > 0, vwap_d, np.nan)
    below_vwap = (close < vwap).astype(float)
    below_e21 = (close < e21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_e21) / 3.0,
                              nan=0.0, posinf=0.0, neginf=0.0)

    sc_m = _to_score(momentum).values.astype(np.float32)
    sc_t = _to_score(trend).values.astype(np.float32)
    sc_v = _to_score(volume_comp).values.astype(np.float32)
    sc_w = _to_score(weakness).values.astype(np.float32)
    sc_s = _to_score(structure).values.astype(np.float32)

    score = (0.2 * sc_m + 0.2 * sc_t + 0.2 * sc_v + 0.2 * sc_w + 0.2 * sc_s
             ).astype(np.float32)
    comps = {"momentum": sc_m, "trend": sc_t, "volume": sc_v,
             "weakness": sc_w, "structure": sc_s}
    return score, atr_series, comps

# ══════════════════════════════════════════════════════════════════════════
# SIGNAL GENERATION
# ══════════════════════════════════════════════════════════════════════════
def generate_signals_short(score, threshold):
    """
    SHORT signal: score < threshold (level-based, faithful to original).
    Returns boolean array.
    """
    return np.asarray(score, dtype=float) < float(threshold)

# ══════════════════════════════════════════════════════════════════════════
# BACKTEST SIMULATOR — SHORT
# ══════════════════════════════════════════════════════════════════════════
def simulate_short(high, low, close, atr_arr, signals,
                   sl_atr_mult, tp_rr,
                   be_trigger_pct, be_offset_pct,
                   trail_mode, trail_activation_pct, trail_dist_atr,
                   commission_frac):
    """
    Fast SHORT simulator. One position at a time.

    Entry: close[i] where signals[i] is True.
    SL: entry + sl_atr_mult * ATR (above entry for SHORT)
    TP: entry - tp_rr * risk   (below entry for SHORT)
    BE: when profit_pct >= be_trigger, move SL to entry*(1+be_offset/100)
    Trailing:
      - 'none': no trailing
      - 'immediate': SL = min(SL, low + dist*ATR) every bar
      - 'activation': starts trailing when profit_pct >= activation_pct

    Returns list of trade dicts.
    """
    n = len(close)
    high_l  = high.tolist()    if isinstance(high, np.ndarray)    else list(high)
    low_l   = low.tolist()     if isinstance(low, np.ndarray)     else list(low)
    close_l = close.tolist()   if isinstance(close, np.ndarray)   else list(close)
    atr_l   = atr_arr.tolist() if isinstance(atr_arr, np.ndarray) else list(atr_arr)
    sig_l   = signals.tolist() if isinstance(signals, np.ndarray) else list(signals)

    trades = []
    i = 0
    while i < n:
        if not sig_l[i]:
            i += 1
            continue

        entry = close_l[i]
        a = atr_l[i]
        if not (a > 0) or not np.isfinite(a):
            i += 1
            continue

        sl_price = entry + sl_atr_mult * a
        risk = sl_price - entry
        if not (risk > 0):
            i += 1
            continue
        tp_price = entry - tp_rr * risk

        be_active = False
        trail_active = False
        be_price = entry * (1.0 + be_offset_pct / 100.0)
        mfe = 0.0
        mae = 0.0

        exit_bar = -1
        exit_price = 0.0
        exit_reason = ''

        j = i + 1
        while j < n:
            hj = high_l[j]
            lj = low_l[j]

            # SL hit? (conservative: SL first)
            if hj >= sl_price:
                exit_bar, exit_price, exit_reason = j, sl_price, 'SL'
                break

            # TP hit?
            if lj <= tp_price:
                exit_bar, exit_price, exit_reason = j, tp_price, 'TP'
                break

            # Update MFE / MAE
            gain = entry - lj  # >0 when price drops (good for SHORT)
            if gain > mfe: mfe = gain
            loss = hj - entry  # >0 when price rises (bad)
            if loss > mae: mae = loss

            # BE update (for next bar)
            if not be_active and be_trigger_pct > 0:
                profit_pct = gain / entry * 100.0
                if profit_pct >= be_trigger_pct:
                    be_active = True
                    if be_price < sl_price:
                        sl_price = be_price

            # Trailing update (for next bar)
            if trail_mode == 'immediate':
                new_sl = lj + trail_dist_atr * atr_l[j]
                if new_sl < sl_price:
                    sl_price = new_sl
            elif trail_mode == 'activation':
                if not trail_active:
                    profit_pct = gain / entry * 100.0
                    if profit_pct >= trail_activation_pct:
                        trail_active = True
                if trail_active:
                    new_sl = lj + trail_dist_atr * atr_l[j]
                    if new_sl < sl_price:
                        sl_price = new_sl

            j += 1

        if exit_bar == -1:
            exit_bar = n - 1
            exit_price = close_l[n - 1]
            exit_reason = 'END'

        bars = exit_bar - i
        gross = (entry - exit_price) / entry  # SHORT
        net = gross - commission_frac

        trades.append({
            'entry_bar': i, 'exit_bar': exit_bar, 'bars': bars,
            'entry': entry, 'exit': exit_price,
            'gross': gross, 'net': net, 'reason': exit_reason,
            'mfe': mfe, 'mae': mae,
            'win': net > 0,
        })

        i = exit_bar + 1

    return trades

# ══════════════════════════════════════════════════════════════════════════
# METRICS
# ══════════════════════════════════════════════════════════════════════════
def compute_metrics(trades):
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
                "AvgBars": 0.0, "MaxBars": 0,
                "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0,
                "MAE_pct": 0.0, "MFE_pct": 0.0,
                "Recovery": 0.0, "Calmar": 0.0,
                "Profit_net_pct": 0.0, "Ulcer": 0.0,
                "Longs": 0, "Shorts": 0}

    nets = np.array([t['net'] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    n = len(nets)
    if n == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0,
                "AvgBars": 0.0, "MaxBars": 0,
                "AvgWin_bps": 0.0, "AvgLoss_bps": 0.0,
                "MAE_pct": 0.0, "MFE_pct": 0.0,
                "Recovery": 0.0, "Calmar": 0.0,
                "Profit_net_pct": 0.0, "Ulcer": 0.0,
                "Longs": 0, "Shorts": 0}

    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = _safe_div(gp, gl, default=0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
    exp_bps = float(nets.mean() * 10000)

    # Equity curve
    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd_series = eq / peak - 1
    dd = float(dd_series.min() * 100) if len(eq) else 0.0

    # Sharpe / Sortino (per-trade-based, scaled to ~annual)
    if n >= 2:
        rets = nets
        sharpe = _safe_div(rets.mean(), rets.std(), 0.0) * np.sqrt(252 * 6)
        downside = rets[rets < 0]
        dstd = float(np.std(downside)) if len(downside) > 1 else 0.0
        sortino = _safe_div(rets.mean(), dstd, 0.0) * np.sqrt(252 * 6)
    else:
        sharpe = sortino = 0.0

    # MAE / MFE as %
    maes = np.array([t.get('mae', 0) for t in trades], dtype=float)
    mfes = np.array([t.get('mfe', 0) for t in trades], dtype=float)
    entry_prices = np.array([max(t['entry'], 1e-9) for t in trades], dtype=float)
    mae_pct = float(np.mean(maes / entry_prices) * 100) if n else 0.0
    mfe_pct = float(np.mean(mfes / entry_prices) * 100) if n else 0.0

    # Recovery & Calmar
    profit_net_pct = float((eq[-1] - 1) * 100) if len(eq) else 0.0
    recovery = _safe_div(profit_net_pct, abs(dd), 0.0)
    calmar = _safe_div(profit_net_pct, abs(dd), 0.0)

    # Ulcer index
    if len(eq):
        dd_pct = np.abs(dd_series) * 100
        ulcer = float(np.sqrt(np.mean(dd_pct ** 2)))
    else:
        ulcer = 0.0

    # Durations
    bars_arr = np.array([t['bars'] for t in trades], dtype=float)
    avg_bars = float(bars_arr.mean()) if n else 0.0
    max_bars = int(bars_arr.max()) if n else 0

    # Avg win / avg loss (bps)
    avg_win_bps = float(wins.mean() * 10000) if len(wins) else 0.0
    avg_loss_bps = float(losses.mean() * 10000) if len(losses) else 0.0

    # Long / Short count (SHORT only here)
    longs = 0
    shorts = n

    return {
        "N": n, "WR": round(wr, 2),
        "PF": round(pf, 3),
        "Exp_bps": round(exp_bps, 3),
        "Sharpe": round(sharpe, 3),
        "Sortino": round(sortino, 3),
        "DD": round(dd, 2),
        "AvgBars": round(avg_bars, 1),
        "MaxBars": max_bars,
        "AvgWin_bps": round(avg_win_bps, 2),
        "AvgLoss_bps": round(avg_loss_bps, 2),
        "MAE_pct": round(mae_pct, 3),
        "MFE_pct": round(mfe_pct, 3),
        "Recovery": round(recovery, 3),
        "Calmar": round(calmar, 3),
        "Profit_net_pct": round(profit_net_pct, 3),
        "Ulcer": round(ulcer, 3),
        "Longs": longs, "Shorts": shorts,
    }

# ══════════════════════════════════════════════════════════════════════════
# GRID SEARCH
# ══════════════════════════════════════════════════════════════════════════
def _arange_step(min_v, max_v, step):
    if step <= 0: return [min_v]
    vals = []
    v = min_v
    while v <= max_v + step * 0.001:
        vals.append(round(v, 8))
        v += step
    return vals

def _build_trail_configs(opt_cfg):
    """Build list of (mode, activation, dist) tuples."""
    tc = opt_cfg['trailing']
    out = []
    for mode in tc.get('modes', ['none']):
        if mode == 'none':
            out.append(('none', 0.0, 0.0))
        elif mode == 'immediate':
            for dist in tc.get('distance_atr_values', [1.0]):
                out.append(('immediate', 0.0, dist))
        elif mode == 'activation':
            for act in tc.get('activation_pct_values', [0.3]):
                for dist in tc.get('distance_atr_values', [1.0]):
                    out.append(('activation', act, dist))
    return out

def build_grid(opt_cfg, coarse=False):
    """Build full grid of configs to test."""
    be = opt_cfg['break_even']
    tp = opt_cfg['take_profit']
    sl = opt_cfg['stop_loss']

    if coarse:
        # Coarser grid for fast sweeps
        be_triggers = _arange_step(be['trigger_min_pct'],
                                    be['trigger_max_pct'],
                                    max(be['trigger_step_pct'] * 5, 0.25))
        be_offsets = _arange_step(be['offset_min_pct'],
                                   be['offset_max_pct'],
                                   max(be['offset_step_pct'] * 5, 0.1))
        tp_rrs = _arange_step(tp['rr_min'], tp['rr_max'],
                               max(tp['rr_step'] * 2, 0.5))
        sl_atrs = _arange_step(sl['atr_min'], sl['atr_max'],
                                max(sl['atr_step'] * 2, 0.5))
    else:
        be_triggers = _arange_step(be['trigger_min_pct'],
                                    be['trigger_max_pct'],
                                    be['trigger_step_pct'])
        be_offsets = _arange_step(be['offset_min_pct'],
                                   be['offset_max_pct'],
                                   be['offset_step_pct'])
        tp_rrs = _arange_step(tp['rr_min'], tp['rr_max'], tp['rr_step'])
        sl_atrs = _arange_step(sl['atr_min'], sl['atr_max'], sl['atr_step'])

    trail_configs = _build_trail_configs(opt_cfg)

    grid = []
    for sl_v in sl_atrs:
        for tp_v in tp_rrs:
            for be_t in be_triggers:
                for be_o in be_offsets:
                    for tm, ta, td in trail_configs:
                        grid.append({
                            'sl_atr_mult': sl_v,
                            'tp_rr': tp_v,
                            'be_trigger_pct': be_t,
                            'be_offset_pct': be_o,
                            'trail_mode': tm,
                            'trail_activation_pct': ta,
                            'trail_dist_atr': td,
                        })
    return grid

# Global para workers
_GLOBAL = {}

def _init_worker(high, low, close, atr_arr, signals, commission_frac):
    _GLOBAL['high'] = high
    _GLOBAL['low'] = low
    _GLOBAL['close'] = close
    _GLOBAL['atr'] = atr_arr
    _GLOBAL['signals'] = signals
    _GLOBAL['commission_frac'] = commission_frac

def _worker_eval(cfg):
    trades = simulate_short(
        _GLOBAL['high'], _GLOBAL['low'], _GLOBAL['close'],
        _GLOBAL['atr'], _GLOBAL['signals'],
        cfg['sl_atr_mult'], cfg['tp_rr'],
        cfg['be_trigger_pct'], cfg['be_offset_pct'],
        cfg['trail_mode'], cfg['trail_activation_pct'],
        cfg['trail_dist_atr'],
        _GLOBAL['commission_frac'],
    )
    m = compute_metrics(trades)
    return {**cfg, **m}

def run_grid_search(high, low, close, atr_arr, signals, grid, commission_frac,
                    use_mp=True, n_workers=4):
    """Run exhaustive grid search. Returns list of result dicts sorted by composite score."""
    total = len(grid)
    log(f"Grid Search: {total} combinaciones", CYAN)

    # Estimate cost
    est_iters = total * len(close) * 20  # ~20 ops per bar
    if est_iters > 2e9:
        log(f"⚠️  ADVERTENCIA: ~{est_iters/1e9:.1f}B iteraciones estimadas. "
            f"Considera reducir grid o usar coarse.", YELLOW)

    t0 = time.time()
    results = []

    if use_mp and _HAVE_MP and total > 20:
        try:
            log(f"Multiprocessing: {n_workers} workers", GRAY)
            with Pool(n_workers, initializer=_init_worker,
                      initargs=(high, low, close, atr_arr, signals, commission_frac)) as pool:
                results = pool.map(_worker_eval, grid, chunksize=max(1, total // (n_workers * 4)))
        except Exception as e:
            log(f"Multiprocessing falló: {e}. Fallback a secuencial.", YELLOW)
            results = []
            for idx, cfg in enumerate(grid):
                r = _worker_eval_single(cfg, high, low, close, atr_arr, signals, commission_frac)
                results.append(r)
                if (idx + 1) % max(1, total // 10) == 0:
                    pct = 100 * (idx + 1) / total
                    log(f"  {pct:5.1f}% ({idx+1}/{total}) · "
                        f"elapsed={time.time()-t0:.1f}s", GRAY)
    else:
        for idx, cfg in enumerate(grid):
            r = _worker_eval_single(cfg, high, low, close, atr_arr, signals, commission_frac)
            results.append(r)
            if (idx + 1) % max(1, total // 10) == 0:
                pct = 100 * (idx + 1) / total
                log(f"  {pct:5.1f}% ({idx+1}/{total}) · "
                    f"elapsed={time.time()-t0:.1f}s", GRAY)

    elapsed = time.time() - t0
    log(f"Grid completado en {elapsed:.1f}s ({total/elapsed:.0f} cfg/s)", GREEN)

    # Score & sort
    for r in results:
        r['_score'] = _composite_score(r)
    results.sort(key=lambda x: -x.get('_score', 0))
    return results

def _worker_eval_single(cfg, high, low, close, atr_arr, signals, commission_frac):
    trades = simulate_short(
        high, low, close, atr_arr, signals,
        cfg['sl_atr_mult'], cfg['tp_rr'],
        cfg['be_trigger_pct'], cfg['be_offset_pct'],
        cfg['trail_mode'], cfg['trail_activation_pct'],
        cfg['trail_dist_atr'],
        commission_frac,
    )
    m = compute_metrics(trades)
    return {**cfg, **m}

def _composite_score(m):
    """
    Composite robustness score:
    prioritize expectancy, penalize DD, weight PF, require N.
    """
    n = m.get('N', 0)
    if n < 5: return -1e9
    exp = m.get('Exp_bps', 0)
    pf = m.get('PF', 0)
    dd = abs(m.get('DD', 0))
    wr = m.get('WR', 0)

    # Robustness weighting
    exp_term = max(0, exp) / 100.0
    pf_term  = min(pf, 5.0) if pf < 999 else 5.0
    dd_pen   = max(0, 50 - dd) / 50.0  # 1.0 at DD=0, 0.0 at DD=50
    n_term   = min(1.0, np.log10(n + 1) / 2.0)

    return exp_term * pf_term * (0.3 + 0.7 * dd_pen) * n_term

# ══════════════════════════════════════════════════════════════════════════
# SENSITIVITY ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
def sensitivity_analysis(best_cfg, high, low, close, atr_arr, signals,
                         commission_frac, sensitivity_range=0.2):
    """Vary one parameter at a time ± range around best. Return dict of results."""
    params = ['sl_atr_mult', 'tp_rr', 'be_trigger_pct', 'be_offset_pct']
    out = {}

    for p in params:
        v0 = best_cfg[p]
        if v0 == 0:
            continue
        variations = [
            ('-20%', v0 * (1 - sensitivity_range)),
            ('-10%', v0 * (1 - sensitivity_range / 2)),
            ('0',    v0),
            ('+10%', v0 * (1 + sensitivity_range / 2)),
            ('+20%', v0 * (1 + sensitivity_range)),
        ]
        rows = []
        for label, v in variations:
            cfg = dict(best_cfg)
            cfg[p] = v
            if p == 'be_trigger_pct' and v < 0: v = 0
            if p == 'be_offset_pct' and v < 0: v = 0
            cfg[p] = v
            trades = simulate_short(
                high, low, close, atr_arr, signals,
                cfg['sl_atr_mult'], cfg['tp_rr'],
                cfg['be_trigger_pct'], cfg['be_offset_pct'],
                cfg['trail_mode'], cfg['trail_activation_pct'],
                cfg['trail_dist_atr'],
                commission_frac,
            )
            m = compute_metrics(trades)
            rows.append({'label': label, 'value': v,
                         'PF': m['PF'], 'Exp': m['Exp_bps'],
                         'DD': m['DD'], 'N': m['N']})
        out[p] = rows
    return out

# ══════════════════════════════════════════════════════════════════════════
# ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════════
def wfo_stability(best_cfg, high, low, close, atr_arr, signals, commission_frac,
                  n_folds=4):
    """Apply best config to each fold independently. Measure consistency."""
    n = len(close)
    if n < n_folds * 100:
        return {"folds": [], "note": "insufficient_bars"}

    fold_size = n // n_folds
    folds = []
    for i in range(n_folds):
        start = i * fold_size
        end = start + fold_size if i < n_folds - 1 else n
        trades = simulate_short(
            high[start:end], low[start:end], close[start:end],
            atr_arr[start:end], signals[start:end],
            best_cfg['sl_atr_mult'], best_cfg['tp_rr'],
            best_cfg['be_trigger_pct'], best_cfg['be_offset_pct'],
            best_cfg['trail_mode'], best_cfg['trail_activation_pct'],
            best_cfg['trail_dist_atr'],
            commission_frac,
        )
        m = compute_metrics(trades)
        folds.append({'fold': i + 1, 'start_bar': start, 'end_bar': end, **m})

    pfs = [f['PF'] for f in folds if f['PF'] > 0 and f['PF'] < 999]
    exps = [f['Exp_bps'] for f in folds if f['N'] > 0]

    return {
        'folds': folds,
        'PF_std': round(float(np.std(pfs)), 3) if len(pfs) > 1 else 0.0,
        'PF_mean': round(float(np.mean(pfs)), 3) if pfs else 0.0,
        'Exp_std': round(float(np.std(exps)), 3) if len(exps) > 1 else 0.0,
        'Exp_mean': round(float(np.mean(exps)), 3) if exps else 0.0,
        'consistency': 'HIGH' if (len(pfs) > 1 and np.std(pfs) < 0.5) else 'MEDIUM' if (len(pfs) > 1 and np.std(pfs) < 1.5) else 'LOW',
    }

def monte_carlo(trades, n_iter=500, seed=SEED):
    """Shuffle trade order, compute metric distribution."""
    if not trades or len(trades) < 10:
        return {"note": "insufficient_trades"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed)

    pfs = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=True)
        wins = sample[sample > 0]
        losses = sample[sample < 0]
        gp = float(wins.sum()) if len(wins) else 0.0
        gl = float(-losses.sum()) if len(losses) else 0.0
        pf = _safe_div(gp, gl, 0.0) if gl > 0 else (999.0 if gp > 0 else 0.0)
        pfs.append(pf)

    pfs = np.array(pfs)
    pfs_clean = pfs[pfs < 999]

    return {
        'N_iter': n_iter,
        'PF_mean': round(float(pfs.mean()), 3),
        'PF_std': round(float(pfs.std()), 3),
        'PF_p05': round(float(np.percentile(pfs_clean, 5)) if len(pfs_clean) else 0, 3),
        'PF_p50': round(float(np.percentile(pfs_clean, 50)) if len(pfs_clean) else 0, 3),
        'PF_p95': round(float(np.percentile(pfs_clean, 95)) if len(pfs_clean) else 0, 3),
    }

def bootstrap(trades, n_iter=500, seed=SEED):
    """Resample trades with replacement, compute expectancy distribution."""
    if not trades or len(trades) < 10:
        return {"note": "insufficient_trades"}
    nets = np.array([t['net'] for t in trades], dtype=float)
    rng = np.random.default_rng(seed)

    exps = []
    for _ in range(n_iter):
        sample = rng.choice(nets, size=len(nets), replace=True)
        exps.append(float(sample.mean() * 10000))

    exps = np.array(exps)
    return {
        'N_iter': n_iter,
        'Exp_mean': round(float(exps.mean()), 3),
        'Exp_std': round(float(exps.std()), 3),
        'Exp_p05': round(float(np.percentile(exps, 5)), 3),
        'Exp_p95': round(float(np.percentile(exps, 95)), 3),
    }

# ══════════════════════════════════════════════════════════════════════════
# ASSET PROFILE
# ══════════════════════════════════════════════════════════════════════════
def compute_asset_profile(df, score, atr_arr, signals, threshold):
    """Build 'mathematical fingerprint' of an asset."""
    close = df['close'].astype(float).values
    high = df['high'].astype(float).values
    low = df['low'].astype(float).values
    n = len(close)

    if n < 100:
        return {"note": "insufficient_bars", "n_bars": n}

    returns = np.diff(close) / np.where(close[:-1] > 0, close[:-1], 1.0)
    returns = returns[np.isfinite(returns)]

    # Volatility
    vol = float(np.std(returns)) if len(returns) else 0.0

    # ATR %
    atr_pct = float(np.nanmean(atr_arr / np.where(close > 0, close, 1.0) * 100))

    # Signal frequency
    n_signals = int(signals.sum())
    signal_freq = 1000.0 * n_signals / n if n > 0 else 0.0

    # Score stats
    score_arr = np.asarray(score, dtype=float)
    score_finite = score_arr[np.isfinite(score_arr)]
    score_mean = float(score_finite.mean()) if len(score_finite) else 50.0
    score_std = float(score_finite.std()) if len(score_finite) else 0.0
    score_p05 = float(np.percentile(score_finite, 5)) if len(score_finite) else 0
    score_p95 = float(np.percentile(score_finite, 95)) if len(score_finite) else 100

    # Slope stats
    slope = np.diff(score_arr, prepend=score_arr[0])
    slope_std = float(np.nanstd(slope))

    # Return distribution
    ret_skew = float(pd.Series(returns).skew()) if len(returns) > 10 else 0.0
    ret_kurt = float(pd.Series(returns).kurt()) if len(returns) > 10 else 0.0

    # Amplitude
    amplitude_pct = float(np.mean((high - low) / np.where(close > 0, close, 1.0) * 100))

    # Autocorrelation lag-1
    if len(returns) > 2:
        autocorr_1 = float(np.corrcoef(returns[:-1], returns[1:])[0, 1])
        if not np.isfinite(autocorr_1): autocorr_1 = 0.0
    else:
        autocorr_1 = 0.0

    # Trend / consolidation duration
    trend_thr = 0.0005  # 5 bps
    signs = np.sign(returns)
    durations = []
    cur = 1
    for i in range(1, len(signs)):
        if abs(returns[i]) > trend_thr and signs[i] == signs[i-1]:
            cur += 1
        else:
            durations.append(cur)
            cur = 1
    avg_trend_dur = float(np.mean(durations)) if durations else 0.0

    small_rets = returns[np.abs(returns) < trend_thr]
    consolidation_ratio = float(len(small_rets) / len(returns)) if len(returns) else 0.0

    # Time between signals
    if n_signals > 1:
        sig_idx = np.where(signals)[0]
        gaps = np.diff(sig_idx)
        avg_gap_bars = float(np.mean(gaps))
    else:
        avg_gap_bars = float(n)

    return {
        "n_bars": n,
        "volatility": round(vol, 8),
        "atr_pct": round(atr_pct, 4),
        "amplitude_pct": round(amplitude_pct, 4),
        "signal_freq": round(signal_freq, 3),
        "n_signals": n_signals,
        "avg_gap_bars": round(avg_gap_bars, 2),
        "score_mean": round(score_mean, 3),
        "score_std": round(score_std, 3),
        "score_p05": round(score_p05, 2),
        "score_p95": round(score_p95, 2),
        "score_slope_std": round(slope_std, 4),
        "return_skew": round(ret_skew, 3),
        "return_kurtosis": round(ret_kurt, 3),
        "autocorr_1": round(autocorr_1, 4),
        "avg_trend_dur": round(avg_trend_dur, 2),
        "consolidation_ratio": round(consolidation_ratio, 4),
    }

# ══════════════════════════════════════════════════════════════════════════
# SIMILARITY MODEL
# ══════════════════════════════════════════════════════════════════════════
def similarity_score(profile, reference, weights):
    """Compute similarity 0-100. 100 = identical features."""
    score = 0.0
    details = {}
    for feat, w in weights.items():
        va = float(profile.get(feat, 0))
        vr = float(reference.get(feat, 0))
        if not np.isfinite(va): va = 0.0
        if not np.isfinite(vr): vr = 0.0
        denom = max(abs(va), abs(vr), 1e-9)
        dist = abs(va - vr) / denom
        sim = max(0.0, 1.0 - dist)
        score += w * sim
        details[feat] = {'profile': va, 'reference': vr,
                         'distance': round(dist, 4), 'similarity': round(sim, 4)}
    return round(100.0 * score, 2), details

def rank_by_similarity(profiles, references, weights):
    """Rank candidate profiles against reference profiles."""
    results = []
    for sym, prof in profiles.items():
        best_sim = 0.0
        per_ref = {}
        for ref_sym, ref_prof in references.items():
            s, _ = similarity_score(prof, ref_prof, weights)
            per_ref[ref_sym] = s
            if s > best_sim:
                best_sim = s
        results.append({
            'symbol': sym,
            'similarity': best_sim,
            'per_reference': per_ref,
        })
    results.sort(key=lambda x: -x['similarity'])
    return results

# ══════════════════════════════════════════════════════════════════════════
# REPORT WRITERS (.txt)
# ══════════════════════════════════════════════════════════════════════════
def _ensure_dir(path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

def _fmt_val(v):
    if isinstance(v, float):
        if not np.isfinite(v): return "inf"
        if abs(v) < 1e-4 and v != 0: return f"{v:.2e}"
        return f"{v:.4f}"
    return str(v)

def _write_table(f, headers, rows, align=None):
    for line in render_table(headers, rows, align=align):
        f.write(line + "\n")

def write_summary_txt(symbol, data_info, best_cfg, metrics, robustness,
                      path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Summary: {symbol}\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        f.write("## Data\n")
        for k, v in data_info.items():
            f.write(f"- {k}: {_fmt_val(v)}\n")

        f.write("\n## Best Configuration\n")
        for k in ['sl_atr_mult', 'tp_rr', 'be_trigger_pct', 'be_offset_pct',
                  'trail_mode', 'trail_activation_pct', 'trail_dist_atr']:
            f.write(f"- {k}: {_fmt_val(best_cfg.get(k))}\n")

        f.write("\n## Metrics\n")
        for k, v in metrics.items():
            f.write(f"- {k}: {_fmt_val(v)}\n")

        f.write("\n## Robustness\n")
        for k, v in robustness.items():
            if k == 'folds':
                f.write("- folds:\n")
                for fold in v:
                    f.write(f"    fold {fold['fold']}: "
                            f"PF={fold['PF']} WR={fold['WR']} "
                            f"Exp={fold['Exp_bps']} N={fold['N']} "
                            f"DD={fold['DD']}\n")
            else:
                f.write(f"- {k}: {_fmt_val(v)}\n")

def write_grid_txt(symbol, results, path, top_n=200):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Grid Results: {symbol}\n")
        f.write(f"Total configs: {len(results)}\n\n")

        headers = ['SL_ATR', 'TP_RR', 'BE_TRIG', 'BE_OFF',
                   'TRAIL', 'TRAIL_ACT', 'TRAIL_DIST',
                   'N', 'PF', 'WR', 'Exp_bps', 'DD',
                   'Sharpe', 'Sortino', 'AvgBars']
        rows = []
        for r in results[:top_n]:
            rows.append([
                r.get('sl_atr_mult', 0),
                r.get('tp_rr', 0),
                r.get('be_trigger_pct', 0),
                r.get('be_offset_pct', 0),
                r.get('trail_mode', 'none'),
                r.get('trail_activation_pct', 0),
                r.get('trail_dist_atr', 0),
                r.get('N', 0),
                r.get('PF', 0),
                r.get('WR', 0),
                r.get('Exp_bps', 0),
                r.get('DD', 0),
                r.get('Sharpe', 0),
                r.get('Sortino', 0),
                r.get('AvgBars', 0),
            ])
        _write_table(f, headers, rows)

def write_ranking_txt(symbol, ranking_type, results, path, top_n=50):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Ranking: {ranking_type} — {symbol}\n")
        f.write(f"Total entries: {len(results)}\n\n")

        headers = ['Rank', ranking_type] + [k for k in results[0].keys() if k != ranking_type][:8] if results else []
        rows = []
        for i, r in enumerate(results[:top_n]):
            row = [i + 1, r.get(ranking_type, 0)]
            for k in headers[2:]:
                row.append(r.get(k, 0))
            rows.append(row)
        _write_table(f, headers, rows)

def write_ranking_grouped_txt(symbol, param_key, grid_results, path, top_n=30):
    """Group by a single parameter and find best result per value."""
    _ensure_dir(path)
    by_val = defaultdict(list)
    for r in grid_results:
        v = r.get(param_key, 0)
        by_val[v].append(r)

    headers = [param_key, 'Best_PF', 'Best_WR', 'Best_Exp', 'Best_DD',
               'Best_N', 'Best_Trail']
    rows = []
    for v in sorted(by_val.keys()):
        group = by_val[v]
        best = max(group, key=lambda x: x.get('_score', 0))
        rows.append([v, best['PF'], best['WR'], best['Exp_bps'],
                     best['DD'], best['N'], best.get('trail_mode', 'none')])

    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Ranking by {param_key}: {symbol}\n")
        f.write(f"Unique values: {len(rows)}\n\n")
        _write_table(f, headers, rows[:top_n] if len(rows) > top_n else rows)

def write_trade_log_txt(symbol, trades, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Trade Log: {symbol}\n")
        f.write(f"Total trades: {len(trades)}\n\n")

        headers = ['#', 'EntryBar', 'ExitBar', 'Bars', 'Entry', 'Exit',
                   'Gross%', 'Net%', 'MFE', 'MAE', 'Reason', 'Win']
        rows = []
        for i, t in enumerate(trades[:2000]):
            rows.append([
                i + 1, t['entry_bar'], t['exit_bar'], t['bars'],
                f"{t['entry']:.6f}", f"{t['exit']:.6f}",
                f"{t['gross']*100:.3f}", f"{t['net']*100:.3f}",
                f"{t['mfe']:.6f}", f"{t['mae']:.6f}",
                t['reason'], 'Y' if t['win'] else 'N',
            ])
        _write_table(f, headers, rows)

def write_equity_txt(symbol, trades, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Equity Curve: {symbol}\n\n")
        if not trades:
            f.write("(no trades)\n")
            return

        headers = ['#', 'CumRet%', 'Peak%', 'DD%']
        rows = []
        cum = 1.0
        peak = 1.0
        for i, t in enumerate(trades):
            cum *= (1 + t['net'])
            peak = max(peak, cum)
            dd = (cum / peak - 1) * 100
            rows.append([i + 1, f"{(cum-1)*100:.3f}",
                         f"{(peak-1)*100:.3f}", f"{dd:.3f}"])
        _write_table(f, headers, rows)

def write_distribution_txt(symbol, trades, close, timestamps, path):
    """Monthly, hourly, dow distributions."""
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Distributions: {symbol}\n\n")

        if not trades or len(timestamps) < len(close):
            f.write("(insufficient data)\n")
            return

        # Monthly
        f.write("## Monthly\n")
        monthly = defaultdict(lambda: {'n': 0, 'sum': 0.0, 'wins': 0})
        for t in trades:
            idx = t['entry_bar']
            if idx < len(timestamps):
                ts = pd.Timestamp(timestamps[idx])
                key = f"{ts.year}-{ts.month:02d}"
                monthly[key]['n'] += 1
                monthly[key]['sum'] += t['net']
                if t['win']: monthly[key]['wins'] += 1
        rows = []
        for k in sorted(monthly.keys()):
            m = monthly[k]
            rows.append([k, m['n'], m['wins'],
                         f"{100*m['wins']/m['n']:.1f}%" if m['n'] else "-",
                         f"{m['sum']*100:.3f}%"])
        _write_table(f, ['Month', 'Trades', 'Wins', 'WR', 'Net%'], rows)

        # Hourly
        f.write("\n## Hourly (UTC)\n")
        hourly = defaultdict(lambda: {'n': 0, 'sum': 0.0, 'wins': 0})
        for t in trades:
            idx = t['entry_bar']
            if idx < len(timestamps):
                ts = pd.Timestamp(timestamps[idx])
                h = ts.hour
                hourly[h]['n'] += 1
                hourly[h]['sum'] += t['net']
                if t['win']: hourly[h]['wins'] += 1
        rows = []
        for h in sorted(hourly.keys()):
            m = hourly[h]
            rows.append([f"{h:02d}h", m['n'], m['wins'],
                         f"{100*m['wins']/m['n']:.1f}%" if m['n'] else "-",
                         f"{m['sum']*100:.3f}%"])
        _write_table(f, ['Hour', 'Trades', 'Wins', 'WR', 'Net%'], rows)

        # DOW
        f.write("\n## Day of Week\n")
        dow = defaultdict(lambda: {'n': 0, 'sum': 0.0, 'wins': 0})
        names = ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun']
        for t in trades:
            idx = t['entry_bar']
            if idx < len(timestamps):
                ts = pd.Timestamp(timestamps[idx])
                d = ts.weekday()
                dow[d]['n'] += 1
                dow[d]['sum'] += t['net']
                if t['win']: dow[d]['wins'] += 1
        rows = []
        for d in sorted(dow.keys()):
            m = dow[d]
            rows.append([names[d], m['n'], m['wins'],
                         f"{100*m['wins']/m['n']:.1f}%" if m['n'] else "-",
                         f"{m['sum']*100:.3f}%"])
        _write_table(f, ['DOW', 'Trades', 'Wins', 'WR', 'Net%'], rows)

def write_profile_txt(symbol, profile, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Asset Profile: {symbol}\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")
        f.write("## Mathematical Fingerprint\n")
        for k, v in profile.items():
            f.write(f"- {k}: {_fmt_val(v)}\n")

def write_best_params_txt(symbol, best_cfg, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Best Parameters: {symbol}\n\n")
        for k, v in best_cfg.items():
            if k.startswith('_'): continue
            if k in ('N','WR','PF','Exp_bps','Sharpe','Sortino','DD',
                     'AvgBars','MaxBars','AvgWin_bps','AvgLoss_bps',
                     'MAE_pct','MFE_pct','Recovery','Calmar',
                     'Profit_net_pct','Ulcer','Longs','Shorts'):
                f.write(f"- metric.{k}: {_fmt_val(v)}\n")
            else:
                f.write(f"- param.{k}: {_fmt_val(v)}\n")

def write_sensitivity_txt(symbol, sens, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(f"# Sensitivity Analysis: {symbol}\n\n")
        for param, rows in sens.items():
            f.write(f"## {param}\n")
            headers = ['Variation', 'Value', 'PF', 'Exp_bps', 'DD', 'N']
            table = [[r['label'], f"{r['value']:.4f}",
                      r['PF'], r['Exp'], r['DD'], r['N']] for r in rows]
            _write_table(f, headers, table)
            f.write("\n")

def write_similarity_model_txt(ref_profiles, weights, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# Similarity Model\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        f.write("## Weights\n")
        for k, v in weights.items():
            f.write(f"- {k}: {v}\n")

        f.write("\n## Reference Profiles\n")
        for sym, prof in ref_profiles.items():
            f.write(f"\n### {sym}\n")
            for k, v in prof.items():
                f.write(f"- {k}: {_fmt_val(v)}\n")

        f.write("\n## Scoring Formula\n")
        f.write("""
For each feature f with weight w_f:
  dist_f = |value_candidate - value_reference| / max(|value_candidate|, |value_reference|, 1e-9)
  sim_f  = max(0, 1 - dist_f)      # 1 = identical, 0 = very different
Score = 100 * sum(w_f * sim_f)
Final = max(score_vs_XRP, score_vs_DOGE)

Interpretation:
  Score > 75  → priority candidate (highly similar)
  Score 50-75 → moderate similarity (worth investigating)
  Score < 50  → dissimilar (not a priority)
""")

def write_similarity_candidates_txt(ranking, path):
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# Similarity Candidates\n\n")
        if not ranking:
            f.write("(no candidates)\n")
            return
        headers = ['Rank', 'Symbol', 'Similarity'] + list(ranking[0].get('per_reference', {}).keys())
        rows = []
        for i, r in enumerate(ranking):
            row = [i + 1, r['symbol'], r['similarity']]
            for ref_sym in r.get('per_reference', {}).keys():
                row.append(r['per_reference'][ref_sym])
            rows.append(row)
        _write_table(f, headers, rows)

def write_master_report_txt(all_results, path):
    """Master report tying everything together."""
    _ensure_dir(path)
    with open(path, 'w', encoding='utf-8') as f:
        f.write("# MASTER REPORT — WagnerShanktoys Research Lab\n")
        f.write(f"Generated: {datetime.now(timezone.utc).isoformat()}\n\n")

        f.write("## Executive Summary\n\n")
        for sym, data in all_results.items():
            best = data.get('best_config', {})
            metrics = data.get('metrics', {})
            f.write(f"### {sym}\n")
            f.write(f"- Best PF: {metrics.get('PF', 0)}\n")
            f.write(f"- Best WR: {metrics.get('WR', 0)}%\n")
            f.write(f"- Best Expectancy: {metrics.get('Exp_bps', 0)} bps\n")
            f.write(f"- Max DD: {metrics.get('DD', 0)}%\n")
            f.write(f"- Trades: {metrics.get('N', 0)}\n")
            f.write(f"- SL ATR: {best.get('sl_atr_mult', 0)}\n")
            f.write(f"- TP RR: {best.get('tp_rr', 0)}\n")
            f.write(f"- BE trigger: {best.get('be_trigger_pct', 0)}%\n")
            f.write(f"- BE offset: {best.get('be_offset_pct', 0)}%\n")
            f.write(f"- Trailing: {best.get('trail_mode', 'none')}\n\n")

        f.write("## Similarity Model Summary\n")
        f.write("See similarity_model.txt for weights and reference profiles.\n")
        f.write("See similarity_candidates.txt for candidate rankings.\n\n")

        f.write("## Files Generated\n")
        f.write("""
Per-symbol files:
  - trade_log_<SYM>.txt
  - summary_<SYM>.txt
  - best_params_<SYM>.txt
  - grid_results_<SYM>.txt
  - ranking_be_<SYM>.txt
  - ranking_tp_<SYM>.txt
  - ranking_sl_<SYM>.txt
  - ranking_trail_<SYM>.txt
  - sensitivity_<SYM>.txt
  - profile_<SYM>.txt
  - equity_<SYM>.txt
  - distributions_<SYM>.txt

Global files:
  - similarity_model.txt
  - similarity_candidates.txt
  - MASTER_REPORT.txt
""")

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    log("Self-test (sin red)...", CYAN)
    np.random.seed(SEED)

    t0 = pd.Timestamp("2026-12-01 00:00:00")
    dfs = {}
    for sym, seed in [("XRP", 1), ("DOGE", 2)]:
        rng = np.random.default_rng(seed)
        n = 3000
        base = 1.0 + np.cumsum(rng.standard_normal(n) * 0.001)
        high = base * (1 + np.abs(rng.standard_normal(n)) * 0.0005)
        low = base * (1 - np.abs(rng.standard_normal(n)) * 0.0005)
        dfs[sym] = pd.DataFrame({
            "timestamp": pd.date_range(start=t0, periods=n, freq="1min"),
            "open": base, "high": high, "low": low, "close": base,
            "volume": np.abs(rng.standard_normal(n)) * 1000 + 500,
        })

    # Test DOG score
    score, atr_arr, comps = compute_dog_score(dfs["XRP"])
    assert len(score) == 3000
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))
    log(f"DOG score range: [{score.min():.1f}, {score.max():.1f}]", GREEN)

    # Test signal
    sigs = generate_signals_short(score, 20.0)
    log(f"Signals (score<20): {sigs.sum()}", GREEN)

    # Test simulator
    trades = simulate_short(
        dfs["XRP"]["high"].values, dfs["XRP"]["low"].values,
        dfs["XRP"]["close"].values, atr_arr, sigs,
        sl_atr_mult=2.0, tp_rr=2.0,
        be_trigger_pct=0.5, be_offset_pct=0.1,
        trail_mode='none', trail_activation_pct=0.0, trail_dist_atr=0.0,
        commission_frac=0.0007,
    )
    log(f"Simulated trades: {len(trades)}", GREEN)
    if trades:
        m = compute_metrics(trades)
        log(f"Metrics: PF={m['PF']} WR={m['WR']}% Exp={m['Exp_bps']}bps "
            f"DD={m['DD']}% N={m['N']}", GREEN)

    # Test grid builder
    grid = build_grid(DEFAULTS['optimization'], coarse=True)
    log(f"Coarse grid size: {len(grid)}", GREEN)
    assert len(grid) > 0

    # Test profile
    prof = compute_asset_profile(
        dfs["XRP"], score, atr_arr, sigs, 20.0)
    log(f"Profile volatility: {prof['volatility']} "
        f"atr_pct: {prof['atr_pct']} "
        f"signal_freq: {prof['signal_freq']}", GREEN)

    # Test similarity
    prof2 = dict(prof)
    prof2['volatility'] = prof['volatility'] * 1.05
    sim, _ = similarity_score(prof, prof2, DEFAULTS['similarity']['weights'])
    log(f"Self-similarity (5% diff): {sim}", GREEN)
    assert sim > 80

    # Test empty trades metrics
    m0 = compute_metrics([])
    assert m0['N'] == 0
    log("Empty trades metrics OK", GREEN)

    # Test MC
    if trades:
        mc = monte_carlo(trades, n_iter=100)
        log(f"MC PF mean: {mc.get('PF_mean')} std: {mc.get('PF_std')}", GREEN)

    # Test WFO
    wfo = wfo_stability(
        {'sl_atr_mult': 2.0, 'tp_rr': 2.0, 'be_trigger_pct': 0.5,
         'be_offset_pct': 0.1, 'trail_mode': 'none',
         'trail_activation_pct': 0.0, 'trail_dist_atr': 0.0},
        dfs["XRP"]["high"].values, dfs["XRP"]["low"].values,
        dfs["XRP"]["close"].values, atr_arr, sigs,
        commission_frac=0.0007, n_folds=4)
    log(f"WFO consistency: {wfo['consistency']} "
        f"PF_std: {wfo['PF_std']}", GREEN)

    # Test report writer
    test_path = os.path.join(RESULTS_DIR, "_test_summary.txt")
    write_summary_txt("XRP", {"n_bars": 3000}, 
                      {'sl_atr_mult': 2.0, 'tp_rr': 2.0,
                       'be_trigger_pct': 0.5, 'be_offset_pct': 0.1,
                       'trail_mode': 'none', 'trail_activation_pct': 0.0,
                       'trail_dist_atr': 0.0},
                      m, wfo, test_path)
    assert os.path.exists(test_path)
    os.remove(test_path)

    log("✅ ALL SELF-TESTS PASSED", GREEN + BOLD)

# ══════════════════════════════════════════════════════════════════════════
# CORE PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def analyze_symbol(symbol, df, cfg, reference_profiles=None):
    """Full analysis pipeline for one symbol."""
    head(f"ANALYZING {symbol}", 78)

    if df is None or len(df) < cfg['warmup_bars'] + 100:
        log(f"Datos insuficientes para {symbol}", RED)
        return None

    n = len(df)
    log(f"Barras: {n} | "
        f"Periodo: {df['timestamp'].iloc[0]} → {df['timestamp'].iloc[-1]}")

    # Score + signals
    log("Computando DOG score...")
    score, atr_arr, comps = compute_dog_score(df)
    threshold = cfg['score_threshold']
    signals = generate_signals_short(score, threshold)

    log(f"Score: [{score.min():.1f}, {score.max():.1f}] | "
        f"Señales (SHORT, thr={threshold}): {signals.sum()}")

    # Warmup crop for backtest
    warmup = cfg['warmup_bars']
    if n > warmup + 500:
        ohlc_slice = slice(warmup, n)
        high = df['high'].values[ohlc_slice].astype(float)
        low = df['low'].values[ohlc_slice].astype(float)
        close = df['close'].values[ohlc_slice].astype(float)
        atr_bt = atr_arr[ohlc_slice].astype(float)
        sig_bt = signals[ohlc_slice]
        ts_bt = df['timestamp'].values[ohlc_slice]
        score_bt = score[ohlc_slice]
    else:
        high = df['high'].values.astype(float)
        low = df['low'].values.astype(float)
        close = df['close'].values.astype(float)
        atr_bt = atr_arr.astype(float)
        sig_bt = signals
        ts_bt = df['timestamp'].values
        score_bt = score

    commission_frac = (cfg['costs']['commission_bps'] +
                       cfg['costs']['slippage_bps'] +
                       cfg['costs']['spread_bps']) / 10000.0

    # ============ GRID SEARCH ============
    head(f"GRID SEARCH — {symbol}", 78)
    grid = build_grid(cfg['optimization'], coarse=False)
    log(f"Grid size: {len(grid)}", CYAN)

    results = run_grid_search(high, low, close, atr_bt, sig_bt,
                              grid, commission_frac, use_mp=True, n_workers=4)

    if not results:
        log("Grid search sin resultados.", RED)
        return None

    best = results[0]
    log(f"Best: PF={best['PF']} WR={best['WR']}% "
        f"Exp={best['Exp_bps']}bps DD={best['DD']}% N={best['N']}")

    # ============ BEST CONFIG RE-EVAL ============
    best_trades = simulate_short(
        high, low, close, atr_bt, sig_bt,
        best['sl_atr_mult'], best['tp_rr'],
        best['be_trigger_pct'], best['be_offset_pct'],
        best['trail_mode'], best['trail_activation_pct'],
        best['trail_dist_atr'],
        commission_frac,
    )
    best_metrics = compute_metrics(best_trades)

    # ============ SENSITIVITY ============
    head(f"SENSITIVITY — {symbol}", 78)
    sens = sensitivity_analysis(
        best, high, low, close, atr_bt, sig_bt,
        commission_frac, cfg['robustness']['sensitivity_range'])

    for p, rows in sens.items():
        log(f"Sensitivity: {p}", CYAN)
        print_table(
            ['Var', 'Val', 'PF', 'Exp', 'DD', 'N'],
            [[r['label'], f"{r['value']:.3f}", r['PF'], r['Exp'], r['DD'], r['N']]
             for r in rows])

    # ============ ROBUSTNESS ============
    head(f"ROBUSTNESS — {symbol}", 78)
    wfo = wfo_stability(best, high, low, close, atr_bt, sig_bt,
                        commission_frac, cfg['robustness']['wfo_folds'])
    mc = monte_carlo(best_trades, cfg['robustness']['mc_iterations'])
    bs = bootstrap(best_trades, cfg['robustness']['bootstrap_iterations'])

    log(f"WFO consistency: {wfo['consistency']} "
        f"(PF_std={wfo['PF_std']}, PF_mean={wfo['PF_mean']})")
    log(f"MC PF: mean={mc.get('PF_mean', 0)} "
        f"std={mc.get('PF_std', 0)} "
        f"p05={mc.get('PF_p05', 0)} p95={mc.get('PF_p95', 0)}")
    log(f"Bootstrap Exp: mean={bs.get('Exp_mean', 0)} "
        f"p05={bs.get('Exp_p05', 0)} p95={bs.get('Exp_p95', 0)}")

    # ============ ASSET PROFILE ============
    head(f"ASSET PROFILE — {symbol}", 78)
    profile = compute_asset_profile(df, score, atr_arr, signals, threshold)

    headers = ['Feature', 'Value']
    rows = [[k, _fmt_val(v)] for k, v in profile.items()]
    print_table(headers, rows)

    # ============ WRITE OUTPUTS ============
    out_dir = cfg['output']['dir']
    base = os.path.join(BASE_DIR, out_dir)

    log(f"Escribiendo resultados en {base}/...")

    data_info = {
        'symbol': symbol,
        'n_bars': n,
        'period_start': str(df['timestamp'].iloc[0]),
        'period_end': str(df['timestamp'].iloc[-1]),
        'n_signals': int(signals.sum()),
    }

    write_summary_txt(symbol, data_info, best, best_metrics, wfo,
                      os.path.join(base, f"summary_{symbol}.txt"))
    write_best_params_txt(symbol, best,
                           os.path.join(base, f"best_params_{symbol}.txt"))
    write_grid_txt(symbol, results,
                    os.path.join(base, f"grid_results_{symbol}.txt"))
    write_ranking_grouped_txt(symbol, 'be_trigger_pct', results,
                               os.path.join(base, f"ranking_be_{symbol}.txt"))
    write_ranking_grouped_txt(symbol, 'tp_rr', results,
                               os.path.join(base, f"ranking_tp_{symbol}.txt"))
    write_ranking_grouped_txt(symbol, 'sl_atr_mult', results,
                               os.path.join(base, f"ranking_sl_{symbol}.txt"))
    write_ranking_grouped_txt(symbol, 'trail_mode', results,
                               os.path.join(base, f"ranking_trail_{symbol}.txt"))
    write_sensitivity_txt(symbol, sens,
                           os.path.join(base, f"sensitivity_{symbol}.txt"))
    write_profile_txt(symbol, profile,
                       os.path.join(base, f"profile_{symbol}.txt"))
    write_trade_log_txt(symbol, best_trades,
                         os.path.join(base, f"trade_log_{symbol}.txt"))
    write_equity_txt(symbol, best_trades,
                      os.path.join(base, f"equity_{symbol}.txt"))
    write_distribution_txt(symbol, best_trades, close, ts_bt,
                            os.path.join(base, f"distributions_{symbol}.txt"))

    return {
        'symbol': symbol,
        'best_config': best,
        'metrics': best_metrics,
        'robustness': {'wfo': wfo, 'mc': mc, 'bootstrap': bs},
        'profile': profile,
        'n_signals': int(signals.sum()),
        'n_bars': n,
    }

# ══════════════════════════════════════════════════════════════════════════
# CANDIDATE SCAN
# ══════════════════════════════════════════════════════════════════════════
def scan_candidates(candidates, cfg, references):
    """Fast similarity scan on new candidates (7 days of data)."""
    head("SIMILARITY SCAN — Candidates", 78)
    lookback = cfg['similarity']['candidate_lookback_days']
    log(f"Lookback: {lookback} days")

    profiles = {}
    for sym in candidates:
        log(f"Fetching {sym}...")
        df = fetch_recent(sym, lookback)
        if df is None or len(df) < 500:
            log(f"  {sym}: skip (insufficient data)", YELLOW)
            continue

        score, atr_arr, _ = compute_dog_score(df)
        signals = generate_signals_short(score, cfg['score_threshold'])
        prof = compute_asset_profile(df, score, atr_arr, signals,
                                      cfg['score_threshold'])
        profiles[sym] = prof
        log(f"  {sym}: n={len(df)}, freq={prof.get('signal_freq')}, "
            f"vol={prof.get('volatility'):.6f}", GREEN)

    if not profiles:
        log("No candidate profiles.", YELLOW)
        return []

    ranking = rank_by_similarity(profiles, references,
                                   cfg['similarity']['weights'])

    headers = ['Rank', 'Symbol', 'Similarity'] + list(references.keys())
    rows = []
    for i, r in enumerate(ranking):
        row = [i + 1, r['symbol'], r['similarity']]
        for ref_sym in references.keys():
            row.append(r['per_reference'].get(ref_sym, 0))
        rows.append(row)
    print_table(headers, rows)

    out_path = os.path.join(BASE_DIR, cfg['output']['dir'],
                             "similarity_candidates.txt")
    write_similarity_candidates_txt(ranking, out_path)

    return ranking

# ══════════════════════════════════════════════════════════════════════════
# BANNER
# ══════════════════════════════════════════════════════════════════════════
def print_banner():
    print()
    print("  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║   WAGNER SHANKTOYS — Research Backtester v1.0            ║")
    print("  ║   XRP · DOGE · DOG Indicator · Exhaustive Grid Search    ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(
        description="WagnerShanktoys — Research Backtester for XRP & DOGE")
    ap.add_argument("--config", type=str, default="WagnerShanktoys.yml",
                    help="Path to YAML config")
    ap.add_argument("--symbols", type=str, default=None,
                    help="Comma-separated override (e.g. XRP,DOGE)")
    ap.add_argument("--test", action="store_true", help="Run self-test")
    ap.add_argument("--offline", action="store_true",
                    help="Use cache only (no network)")
    ap.add_argument("--scan-candidates", type=str, default=None,
                    help="Comma-separated candidates for similarity scan")
    ap.add_argument("--coarse", action="store_true",
                    help="Use coarse grid (faster)")
    args = ap.parse_args()

    if args.test:
        _self_test()
        return

    # Load config
    if os.path.exists(args.config):
        user_cfg = load_yaml(args.config)
        cfg = deep_merge(DEFAULTS, user_cfg)
        log(f"Config loaded: {args.config}", GREEN)
    else:
        cfg = DEFAULTS
        log(f"Config not found: {args.config}. Using defaults.", YELLOW)

    print_banner()

    # Symbols
    if args.symbols:
        syms = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    else:
        syms = [s.split("/")[0].upper() for s in cfg['symbols']]
    log(f"Symbols: {syms}")

    # Scan-candidates mode
    if args.scan_candidates:
        candidates = [s.strip().upper()
                      for s in args.scan_candidates.split(",") if s.strip()]
        # Need reference profiles — load from disk or re-compute
        log("Reference profiles not in memory. Run full analysis first.")
        return

    # ============ FULL ANALYSIS ============
    all_results = {}
    for sym in syms:
        df = fetch_recent(sym, cfg['days'], offline=args.offline)
        if df is None:
            log(f"SKIP {sym}: no data", RED)
            continue
        result = analyze_symbol(sym, df, cfg)
        if result:
            all_results[sym] = result

    # ============ SIMILARITY MODEL ============
    if len(all_results) >= 2:
        head("SIMILARITY MODEL", 78)
        ref_symbols = cfg['similarity']['reference_symbols']
        ref_profiles = {}
        for sym in ref_symbols:
            if sym in all_results:
                ref_profiles[sym] = all_results[sym]['profile']

        weights = cfg['similarity']['weights']

        out_dir = os.path.join(BASE_DIR, cfg['output']['dir'])
        write_similarity_model_txt(ref_profiles, weights,
                                    os.path.join(out_dir, "similarity_model.txt"))

        # Self-check: similarity of references to each other
        if len(ref_profiles) >= 2:
            log("Reference cross-similarity:")
            ref_syms = list(ref_profiles.keys())
            for i in range(len(ref_syms)):
                for j in range(i + 1, len(ref_syms)):
                    s, _ = similarity_score(
                        ref_profiles[ref_syms[i]],
                        ref_profiles[ref_syms[j]],
                        weights)
                    log(f"  {ref_syms[i]} ↔ {ref_syms[j]}: {s}")

    # ============ MASTER REPORT ============
    out_dir = os.path.join(BASE_DIR, cfg['output']['dir'])
    write_master_report_txt(all_results,
                             os.path.join(out_dir, "MASTER_REPORT.txt"))

    head("DONE", 78)
    log(f"Results en: {out_dir}/", GREEN + BOLD)
    log(f"Total symbols analyzed: {len(all_results)}")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nInterrumpido.")
    except Exception:
        traceback.print_exc()
        sys.exit(1)
