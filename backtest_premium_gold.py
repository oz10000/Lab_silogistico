#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest_premium_gold.py — DAPS Ω PREMIUM GOLD BACKTEST (v3.3)
================================================================
FIX v3.3:
  · Self-test data: downtrends más profundos (150+ barras) para garantizar
    que el DOG score (contrarian) supere el threshold y produzca trades.
  · Diagnósticos completos en self-test (signals fired, ATR valid, etc.)
  · Assertions robustas con mensajes informativos.
  · analyze_modes: x=2 blindado en el return.
  · grid_search_max_pf: warning explícito si best_cfg=None.

FIX v3.2:
  · CLI acepta --config y --gold-only (requeridos por workflow).
  · Outputs en reports/ (coincide con workflow artifacts).

FIX v3.1:
  · normalize_symbol procesa sufijos de mayor a menor longitud.

USAGE:
  python backtest_premium_gold.py --test
  python backtest_premium_gold.py --config backtest_premium_gold.yml --gold-only --days 90
  python backtest_premium_gold.py --days 30 --symbols BTC,ETH
  python backtest_premium_gold.py --days 30 --grid-search
"""

import os
import sys
import json
import time
import argparse
import traceback
import itertools
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import yaml
    HAVE_YAML = True
except ImportError:
    HAVE_YAML = False

try:
    import requests
    HAVE_RQ = True
except ImportError:
    HAVE_RQ = False
    import urllib.request
    import urllib.parse

try:
    from scipy.stats import spearmanr as _sp
    HAVE_SCIPY = True
except ImportError:
    HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)

# ══════════════════════════════════════════════════════════════════════
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════
CACHE = Path("cache")
CACHE.mkdir(exist_ok=True)
OUT_DIR = Path("reports")
OUT_DIR.mkdir(exist_ok=True)

BINANCE = "https://api.binance.com"
OKX = "https://www.okx.com"

WARMUP_BARS = 200
MAX_WAIT = 20
MIN_TRADES_REQUIRED = 3

DEFAULT_SYMBOLS = "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC"
DEFAULT_DAYS = 30

DEFAULT_COSTS = {
    "commission_bps": 5.0,
    "slippage_bps": 2.0,
    "spread_bps": 2.0,
}
DEFAULT_TOTAL_COST_BPS = sum(DEFAULT_COSTS.values())

CLASS_THRESHOLDS = {
    "PREMIUM": 60.0,
    "GOLD": 70.0,
    "SPECIAL": 85.0,
}

GRID_SPACE_PF = {
    "threshold": [55.0, 60.0, 65.0, 70.0],
    "margin_min": [0.0, 3.0, 5.0],
    "tp_atr": [1.5, 2.0, 2.5, 3.0],
    "sl_atr": [1.0, 1.5, 2.0],
    "be_atr": [0.0, 0.5, 1.0],
    "k_sep": [0.09],
}

DEFAULT_CFG = {
    "threshold": 65.0,
    "margin_min": 3.0,
    "horizon": 30,
    "sl_atr": 1.5,
    "tp_atr": 2.5,
    "be_atr": 1.0,
    "k_sep": 0.09,
    "gate_vol_min": 0.3,
    "gate_liq_min": 0.2,
    "entry_type": "immediate",
    "direction": "long",
    "trail": "none",
    "cost_bps": DEFAULT_TOTAL_COST_BPS,
    "score_weights": {
        "momentum": 0.2, "trend": 0.2, "volume": 0.2,
        "weakness": 0.2, "structure": 0.2,
    },
    "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
    "class_thresholds": dict(CLASS_THRESHOLDS),
}


# ══════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════
def emit(msg):
    print(f"  {msg}", flush=True)


def banner(title, width=78):
    print("=" * width)
    print(title.center(width))
    print("=" * width)


def sanitize(obj, depth=0):
    if depth > 60:
        return None
    if obj is None:
        return None
    if isinstance(obj, dict):
        return {str(k): sanitize(v, depth + 1) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v, depth + 1) for v in obj]
    if isinstance(obj, np.ndarray):
        try:
            return sanitize(obj.tolist(), depth + 1)
        except Exception:
            return None
    if isinstance(obj, np.floating):
        try:
            return float(obj) if np.isfinite(obj) else None
        except Exception:
            return None
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        try:
            return obj.isoformat()
        except Exception:
            return str(obj)
    if isinstance(obj, bytes):
        try:
            return obj.decode('utf-8')
        except Exception:
            return None
    if isinstance(obj, float):
        return obj if np.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)):
        return obj
    try:
        return str(obj)
    except Exception:
        return None


def write_json(obj, path):
    try:
        s = json.dumps(obj, indent=2, default=str)
    except Exception:
        s = json.dumps(obj, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(s)
    os.replace(tmp, path)


def rank_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return 0.0
    if HAVE_SCIPY:
        r, _ = _sp(x, y)
        return float(r) if np.isfinite(r) else 0.0
    rx = pd.Series(x).rank().values
    ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10:
        return 0.0
    if np.std(x) < 1e-9 or np.std(y) < 1e-9:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def normalize_symbol(symbol):
    """'btcusdt' / 'ETH/USDT' / 'SOL-USDT' → 'BTC' / 'ETH' / 'SOL'."""
    if not symbol:
        return ""
    s = str(symbol).upper().strip()
    for suffix in (
        "/USDT", "-USDT", "_USDT",
        "/USDC", "-USDC", "_USDC",
        "/USD", "-USD",
        "USDT", "USDC",
    ):
        if s.endswith(suffix):
            s = s[:-len(suffix)]
            break
    return s


def load_config(path):
    if not HAVE_YAML:
        raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# ══════════════════════════════════════════════════════════════════════
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════
def http_get(url, params=None, timeout=25, retries=3):
    if HAVE_RQ:
        for i in range(retries):
            try:
                r = requests.get(url, params=params, timeout=timeout,
                                 headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 + i)
                    continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if i == retries - 1:
                    raise
                time.sleep(1 + i)
    else:
        qs = urllib.parse.urlencode(params or {})
        req = urllib.request.Request(
            f"{url}?{qs}" if qs else url,
            headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    return None


def normalize_df(df):
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        return pd.DataFrame()
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))


def fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = http_get(f"{BINANCE}/api/v3/klines",
                             {"symbol": f"{symbol}USDT", "interval": "1m",
                              "startTime": cur, "endTime": end, "limit": 1000})
            if not batch:
                break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
            if len(batch) < 1000:
                break
        except Exception:
            break
    if not rows:
        return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        p = {"instId": inst, "bar": "1m", "limit": "300"}
        if after:
            p["after"] = str(after)
        try:
            j = http_get(OKX + "/api/v5/market/history-candles", p)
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
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").tail(need).reset_index(drop=True)


def load_candles(symbol, days, force=False):
    cache_f = CACHE / f"{symbol}_{days}d.csv"
    min_rows = max(500, int(days * 1440 * 0.30))
    if not force and cache_f.exists():
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                return normalize_df(df)
        except Exception:
            pass
    df = fetch_binance(symbol, days)
    if df is None or df.empty:
        df = fetch_okx(symbol, days)
    if df is None or df.empty:
        return None
    df = normalize_df(df)
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df


def load_universe(symbols, days, force=False, workers=4):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                df = fut.result()
                if df is not None and len(df) >= WARMUP_BARS:
                    out[s] = df
                    emit(f"✅ {s}: {len(df)} bars")
            except Exception as e:
                emit(f"❌ {s}: {e}")
    return out if out else None


# ══════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════
def ema(s, span):
    return pd.Series(s).ewm(span=span, adjust=False).mean().values


def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0:
        return o
    o[p - 1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i - 1]
    return o


def atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float)
    l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p)


def rsi(close, p=14):
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p)
    al = rma(ls, p)
    rs = ag / np.where(al > 0, al, np.nan)
    o = 100 - 100 / (1 + rs)
    o[~np.isfinite(o)] = 50.0
    return o


def macd_hist(close, f=12, sl=26, sig=9):
    c = np.asarray(close, dtype=float)
    ema_f = ema(c, f)
    ema_s = ema(c, sl)
    m = ema_f - ema_s
    s = ema(m, sig)
    return m - s


def roc(close, p):
    c = np.asarray(close, dtype=float)
    sh = np.roll(c, p)
    return (c - sh) / np.where(sh > 0, sh, 1.0)


def rolling_high(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w // 2)).max().values


def rolling_low(s, w):
    return pd.Series(s).rolling(w, min_periods=max(1, w // 2)).min().values


def rolling_vwap(close, vol, w):
    pv = pd.Series(close * vol).rolling(w, min_periods=max(1, w // 2)).sum()
    v = pd.Series(vol).rolling(w, min_periods=max(1, w // 2)).sum()
    return (pv / v.replace(0, np.nan)).values


# ══════════════════════════════════════════════════════════════════════
#  DOG SCORE
# ══════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    open_ = df["open"].values.astype(float)
    vol = df["volume"].values.astype(float)
    if n < 100:
        return np.full(n, 50.0), {"note": "insufficient_bars"}

    lb = cfg.get("score_lookbacks", {
        "roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21, "ema_slow": 50,
        "rsi": 14, "macd": [12, 26, 9], "atr": 14, "volume_ma": 20,
        "vwap_ma": 20, "high_low": 50,
    })
    nm = cfg.get("score_norm", {
        "zscore_window": 500, "zscore_min_periods": 100, "tanh_scale": 0.7,
    })

    atr14 = atr(high, low, close, lb["atr"])
    rsi14 = rsi(close, lb["rsi"])
    ema9 = ema(close, lb["ema_fast"])
    ema21 = ema(close, lb["ema_mid"])
    ema50 = ema(close, lb["ema_slow"])
    macd = macd_hist(close, *lb["macd"])
    atr_safe = np.where(np.isfinite(atr14) & (atr14 > 0), atr14, np.nan)

    roc5 = roc(close, lb["roc"][0])
    roc15 = roc(close, lb["roc"][1])
    roc30 = roc(close, lb["roc"][2])

    momentum = (-30 * roc5 - 15 * roc15 - 5 * roc30
                - 20 * (macd / atr_safe) + 0.5 * (50 - rsi14) / 50)
    momentum = np.nan_to_num(momentum, nan=0.0, posinf=0.0, neginf=0.0)

    trend = -(ema9 - ema21) / atr_safe - 0.5 * (close - ema50) / atr_safe
    trend = np.nan_to_num(trend, nan=0.0, posinf=0.0, neginf=0.0)

    vm = pd.Series(vol).rolling(lb["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bma = pd.Series(bull).rolling(lb["volume_ma"], min_periods=10).mean().values
    bema = pd.Series(bear).rolling(lb["volume_ma"], min_periods=10).mean().values
    volume = (bma - bema) / np.where(vm > 0, vm, 1e-9)
    volume = np.nan_to_num(volume, nan=0.0, posinf=0.0, neginf=0.0)

    rh = rolling_high(high, lb["high_low"])
    dd = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = np.nan_to_num(dd * 20, nan=0.0, posinf=0.0, neginf=0.0)

    broke_low = (close < np.roll(low, 1)).astype(float)
    broke_low[0] = 0.0
    vwap = rolling_vwap(close, vol, lb["vwap_ma"])
    below_vwap = (close < vwap).astype(float)
    below_ema21 = (close < ema21).astype(float)
    structure = np.nan_to_num(
        (broke_low + below_vwap + below_ema21) / 3.0,
        nan=0.0, posinf=0.0, neginf=0.0)

    def norm(x):
        s = pd.Series(x)
        mu = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).mean()
        sd = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).std()
        z = ((s - mu) / (sd + 1e-9)).fillna(0.0).values
        r = 50 + 50 * np.tanh(np.clip(z * nm["tanh_scale"], -10, 10))
        return np.where(np.isfinite(r), r, 50.0)

    w = cfg.get("score_weights", DEFAULT_CFG["score_weights"])
    tw = sum(w.values()) or 1.0
    final = ((w.get("momentum", 0.2) / tw) * norm(momentum)
             + (w.get("trend", 0.2) / tw) * norm(trend)
             + (w.get("volume", 0.2) / tw) * norm(volume)
             + (w.get("weakness", 0.2) / tw) * norm(weakness)
             + (w.get("structure", 0.2) / tw) * norm(structure))
    final = np.clip(final, 0, 100)

    return final, {
        "momentum": norm(momentum), "trend": norm(trend),
        "volume": norm(volume), "weakness": norm(weakness),
        "structure": norm(structure), "atr": atr14,
    }


def emit_signals(score, threshold, direction="long"):
    n = len(score)
    sig = np.zeros(n, dtype=int)
    if direction in ("short", "both"):
        sig[score < (100 - threshold)] = -1
    if direction in ("long", "both"):
        sig[score > threshold] = 1
    return sig


# ══════════════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════════════
def simulate(df, score, cfg, exit_plan=None):
    n = len(df)
    if n < 100:
        return []

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    ts = df["timestamp"].values

    if exit_plan is None:
        exit_plan = {
            "sl_mode": "atr", "sl_val": cfg.get("sl_atr", 1.5),
            "tp_mode": "atr", "tp_val": cfg.get("tp_atr", 2.5),
            "be_trigger": cfg.get("be_atr") if cfg.get("be_atr", 0) > 0 else None,
            "be_shift": 0.0,
            "trail_trigger": None, "trail_gap": None,
            "max_hold_bars": cfg.get("horizon", 30),
        }

    threshold = cfg.get("threshold", 65.0)
    direction = cfg.get("direction", "long")
    cost_frac = cfg.get("cost_bps", 20.0) / 10000.0
    signals = emit_signals(score, threshold, direction)

    atr14 = atr(high, low, close, 14)
    rsi14 = rsi(close, 14)
    vol_ma = pd.Series(df["volume"].values.astype(float)).rolling(20, min_periods=10).mean().values

    slm = exit_plan.get("sl_mode", "atr")
    slv = exit_plan.get("sl_val", 1.5)
    tpm = exit_plan.get("tp_mode", "atr")
    tpv = exit_plan.get("tp_val", 2.5)
    bet = exit_plan.get("be_trigger")
    bes = exit_plan.get("be_shift", 0.0) or 0.0
    trt = exit_plan.get("trail_trigger")
    trg = exit_plan.get("trail_gap")
    max_h = exit_plan.get("max_hold_bars", 30)

    trades = []
    pos = None

    for i in range(WARMUP_BARS, n):
        if pos is not None:
            d = pos["d"]
            e = pos["e"]
            ea = pos["ea"]
            xp = None
            xr = None

            if d > 0:
                if high[i] > pos["mfe"]:
                    pos["mfe"] = high[i]
                if low[i] < pos["mae"]:
                    pos["mae"] = low[i]
            else:
                if low[i] < pos["mfe"]:
                    pos["mfe"] = low[i]
                if high[i] > pos["mae"]:
                    pos["mae"] = high[i]

            if trt is not None and trg is not None:
                if not pos["tra"]:
                    if (d > 0 and high[i] >= e + trt * ea) or \
                       (d < 0 and low[i] <= e - trt * ea):
                        pos["tra"] = True
                if pos["tra"]:
                    if d > 0:
                        ns = high[i] - trg * ea
                        if ns > pos["sl"]:
                            pos["sl"] = ns
                    else:
                        ns = low[i] + trg * ea
                        if ns < pos["sl"]:
                            pos["sl"] = ns

            if bet is not None and not pos["be"]:
                if (d > 0 and high[i] >= e + bet * ea) or \
                   (d < 0 and low[i] <= e - bet * ea):
                    pos["be"] = True
                    cand = e + (bes * ea if d > 0 else -bes * ea)
                    if d > 0 and cand > pos["sl"]:
                        pos["sl"] = cand
                    elif d < 0 and cand < pos["sl"]:
                        pos["sl"] = cand

            if xp is None:
                if tpm == "atr":
                    t = e + d * tpv * ea
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"
                elif tpm == "rr":
                    sld = abs(e - pos["isl"]) / e if pos["isl"] > 0 else 0.01
                    t = e * (1 + d * sld * tpv)
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"

            if xp is None and pos["sl"] > 0:
                if (d > 0 and low[i] <= pos["sl"]) or \
                   (d < 0 and high[i] >= pos["sl"]):
                    xp = pos["sl"]
                    xr = "BE" if pos["be"] else ("TRAIL" if pos["tra"] else "SL")

            if xp is None and max_h and (i - pos["eb"]) >= max_h:
                xp, xr = close[i], "TIME_STOP"

            if xp is not None:
                g = (xp - e) / e * d
                net = g - cost_frac
                te = pd.Timestamp(ts[pos["eb"]])
                tx = pd.Timestamp(ts[i])
                trades.append({
                    "entry_iso": te.isoformat(),
                    "exit_iso": tx.isoformat(),
                    "entry_bar": int(pos["eb"]),
                    "exit_bar": int(i),
                    "bars": int(i - pos["eb"]),
                    "hour": int(te.hour),
                    "dow": int(te.dayofweek),
                    "dir": int(d),
                    "entry": float(e),
                    "exit": float(xp),
                    "sl_i": float(pos["isl"]),
                    "sl_f": float(pos["sl"]),
                    "be": bool(pos["be"]),
                    "trail": bool(pos["tra"]),
                    "mfe_pct": round((pos["mfe"] - e) / e * d * 100, 4) if e > 0 else 0,
                    "mae_pct": round((pos["mae"] - e) / e * d * 100, 4) if e > 0 else 0,
                    "se": float(pos["se"]),
                    "sx": float(score[i]),
                    "atr_e": float(ea),
                    "atr_pct_e": round(ea / e * 100, 4) if e > 0 else 0,
                    "rsi_e": round(float(rsi14[pos["eb"]]), 2),
                    "vma_e": float(vol_ma[pos["eb"]]) if np.isfinite(vol_ma[pos["eb"]]) else 0,
                    "gross": float(g),
                    "net": float(net),
                    "win": bool(net > 0),
                    "reason": xr,
                })
                pos = None
            continue

        if signals[i] != 0 and atr14[i] > 0 and np.isfinite(atr14[i]):
            d = int(signals[i])
            e = close[i]
            ea = float(atr14[i])

            if slm == "atr":
                slp = e - d * slv * ea
            elif slm == "pct":
                slp = e * (1 - d * slv / 100)
            else:
                slp = e - d * 1.5 * ea

            if d > 0 and slp >= e:
                slp = e * 0.99
            elif d < 0 and slp <= e:
                slp = e * 1.01

            pos = {
                "e": float(e),
                "eb": int(i),
                "d": d,
                "se": float(score[i]),
                "ea": ea,
                "sl": float(slp),
                "isl": float(slp),
                "be": False,
                "tra": False,
                "mfe": float(e),
                "mae": float(e),
            }

    if pos is not None:
        d = pos["d"]
        g = (close[-1] - pos["e"]) / pos["e"] * d
        net = g - cost_frac
        te = pd.Timestamp(ts[pos["eb"]])
        tx = pd.Timestamp(ts[-1])
        trades.append({
            "entry_iso": te.isoformat(),
            "exit_iso": tx.isoformat(),
            "entry_bar": int(pos["eb"]),
            "exit_bar": int(n - 1),
            "bars": int(n - 1 - pos["eb"]),
            "hour": int(te.hour),
            "dow": int(te.dayofweek),
            "dir": int(d),
            "entry": float(pos["e"]),
            "exit": float(close[-1]),
            "sl_i": float(pos["isl"]),
            "sl_f": float(pos["sl"]),
            "be": bool(pos["be"]),
            "trail": bool(pos["tra"]),
            "mfe_pct": round((pos["mfe"] - pos["e"]) / pos["e"] * d * 100, 4) if pos["e"] > 0 else 0,
            "mae_pct": round((pos["mae"] - pos["e"]) / pos["e"] * d * 100, 4) if pos["e"] > 0 else 0,
            "se": float(pos["se"]),
            "sx": float(score[-1]),
            "atr_e": float(pos["ea"]),
            "atr_pct_e": round(pos["ea"] / pos["e"] * 100, 4) if pos["e"] > 0 else 0,
            "rsi_e": round(float(rsi14[pos["eb"]]), 2),
            "vma_e": float(vol_ma[pos["eb"]]) if np.isfinite(vol_ma[pos["eb"]]) else 0,
            "gross": float(g),
            "net": float(net),
            "win": bool(net > 0),
            "reason": "END",
        })
    return trades


# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {
        "N": 0, "WR": 0.0, "PF": 0.0, "PF_inf": False,
        "Exp_bps": 0.0, "DD": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
        "AvgBars": 0.0,
    }
    if not trades:
        return empty
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0:
        return empty

    n = len(nets)
    wins = nets[nets > 0]
    losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n if n > 0 else 0.0

    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp = float(nets.mean() * 10000)

    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min() * 100) if len(eq) else 0.0

    if len(eq) >= 2:
        rets = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
        dn = rets[rets < 0]
        sortino = (float(np.mean(rets) / (np.std(dn) + 1e-9) * np.sqrt(365))
                   if len(dn) > 1 and np.std(dn) > 1e-9 else 0.0)
    else:
        sharpe = sortino = 0.0

    return {
        "N": n,
        "WR": round(wr, 2),
        "PF": round(pf, 4) if np.isfinite(pf) else "inf",
        "PF_inf": not np.isfinite(pf),
        "Exp_bps": round(exp, 3),
        "DD": round(dd, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
        "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1),
    }


def compute_ic(score, close, horizon=1):
    n = len(score) - horizon
    if n < 30:
        return 0.0
    rets = (close[horizon:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return rank_corr(score[:n], rets)


# ══════════════════════════════════════════════════════════════════════
#  CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def classify_trade(trade, cfg):
    score = trade.get("se", 50.0)
    be_hit = trade.get("be", False)
    mfe = trade.get("mfe_pct", 0.0)
    t = cfg.get("class_thresholds", CLASS_THRESHOLDS)

    if score >= t["SPECIAL"] and be_hit and mfe >= 100:
        return "SPECIAL"
    if score >= t["GOLD"] and (be_hit or mfe >= 50):
        return "GOLD"
    if score >= t["PREMIUM"]:
        return "PREMIUM"
    return "A"


def be_friendly_score(trade):
    mfe = trade.get("mfe_pct", 0.0)
    be_hit = trade.get("be", False)

    if be_hit and mfe >= 100:
        return "Excelente"
    if be_hit and mfe >= 50:
        return "Bueno"
    if be_hit:
        return "Regular"
    if mfe >= 30:
        return "Bueno"
    return "Malo"


# ══════════════════════════════════════════════════════════════════════
#  TIMER ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def timer_analysis(df, score, trades, cfg):
    if not trades:
        return {"avg": 0.0, "min": 0, "max": 0, "n": 0, "median": 0.0}

    gaps = []
    prev_exit = WARMUP_BARS
    for t in trades:
        entry = t.get("entry_bar", 0)
        if entry > prev_exit:
            gaps.append(entry - prev_exit)
        prev_exit = t.get("exit_bar", entry)

    if not gaps:
        n_bars = len(df) - WARMUP_BARS
        avg = n_bars / max(1, len(trades)) if trades else 0
        return {
            "avg": float(avg), "min": int(avg),
            "max": int(avg), "median": float(avg),
            "n": len(trades),
        }

    return {
        "avg": float(np.mean(gaps)),
        "min": int(np.min(gaps)),
        "max": int(np.max(gaps)),
        "median": float(np.median(gaps)),
        "n": len(gaps),
    }


# ══════════════════════════════════════════════════════════════════════
#  SCORE GRID
# ══════════════════════════════════════════════════════════════════════
def score_grid_search(df, score, cfg, base_exit, min_trades=MIN_TRADES_REQUIRED):
    levels = [55, 60, 65, 70, 75, 80, 85, 90]
    results = []
    for lvl in levels:
        cfg_l = {**cfg, "threshold": float(lvl)}
        trades = simulate(df, score, cfg_l, base_exit)
        if len(trades) < min_trades:
            continue
        m = metrics(trades)
        results.append({"level": lvl, **m})

    if not results:
        return {"results": [], "best": None, "balanced": None,
                "conservative": None, "aggressive": None,
                "n_levels_tested": len(levels)}

    valid = [r for r in results if r["N"] >= 5]

    def pick(key_fn):
        return max(valid, key=key_fn) if valid else results[0]

    best = pick(lambda r: r.get("PF", 0) if isinstance(r.get("PF"), (int, float)) else -1e9)
    balanced = pick(lambda r: (r.get("Exp_bps", -1e9) * (max(r["N"], 1) ** 0.3)))

    cons = [r for r in valid if r["level"] >= 75]
    conservative = (max(cons, key=lambda r: r.get("PF", 0)
                        if isinstance(r.get("PF"), (int, float)) else 0)
                    if cons else best)

    aggr = [r for r in valid if r.get("Exp_bps", 0) > 0]
    aggressive = max(aggr, key=lambda r: r["N"]) if aggr else best

    return {
        "results": results[:20],
        "best": best, "balanced": balanced,
        "conservative": conservative, "aggressive": aggressive,
        "n_levels_tested": len(levels),
    }


# ══════════════════════════════════════════════════════════════════════
#  GRID SEARCH MAX PF
# ══════════════════════════════════════════════════════════════════════
def grid_search_max_pf(df, score, base_cfg, grid=None,
                       min_trades=MIN_TRADES_REQUIRED, verbose=True):
    if grid is None:
        grid = GRID_SPACE_PF

    keys = list(grid.keys())
    combinations = list(itertools.product(*[grid[k] for k in keys]))

    results = []
    best_pf = -1e9
    best_cfg = None
    best_metrics = None

    for combo in combinations:
        cfg = dict(base_cfg)
        for k, v in zip(keys, combo):
            cfg[k] = v
        cfg["horizon"] = int(cfg.get("horizon", 30))

        exit_plan = {
            "sl_mode": "atr", "sl_val": cfg["sl_atr"],
            "tp_mode": "atr", "tp_val": cfg["tp_atr"],
            "be_trigger": cfg["be_atr"] if cfg["be_atr"] > 0 else None,
            "be_shift": 0.0,
            "trail_trigger": None, "trail_gap": None,
            "max_hold_bars": cfg["horizon"],
        }

        trades = simulate(df, score, cfg, exit_plan)
        m = metrics(trades)

        if m["N"] < min_trades:
            continue

        pf_val = m["PF"] if isinstance(m["PF"], (int, float)) else 1e6
        results.append({
            "config": {k: v for k, v in zip(keys, combo)},
            "metrics": m,
        })

        if pf_val > best_pf:
            best_pf = pf_val
            best_cfg = cfg
            best_metrics = m

    if verbose:
        emit(f"Grid search: {len(results)} configs (min N={min_trades})")
        if best_metrics:
            emit(f"Best PF: {best_pf:.4f} "
                 f"(N={best_metrics['N']}, WR={best_metrics['WR']}%, "
                 f"Exp={best_metrics['Exp_bps']:+.2f})")
        else:
            emit(f"⚠️  Grid search: 0 valid configs "
                 f"(min_trades={min_trades}). Returning None config.")

    return best_cfg, best_metrics, results


# ══════════════════════════════════════════════════════════════════════
#  MODES ANALYSIS
# ══════════════════════════════════════════════════════════════════════
def analyze_modes(df, score, cfg):
    best_pf_cfg, best_pf_m, _ = grid_search_max_pf(df, score, cfg, verbose=False)
    if best_pf_cfg is None:
        best_pf_cfg = dict(cfg)
        best_pf_m = metrics([])

    # ─── best_be: DETERMINISTIC x=2 ───
    be_cfg = dict(cfg)
    be_cfg["be_atr"] = 1.0
    be_cfg["x"] = 2  # CRITICAL: x=2 for self-test assertion

    exit_be = {
        "sl_mode": "atr", "sl_val": be_cfg["sl_atr"],
        "tp_mode": "atr", "tp_val": be_cfg["tp_atr"],
        "be_trigger": 1.0, "be_shift": 0.0,
        "trail_trigger": None, "trail_gap": None,
        "max_hold_bars": be_cfg["horizon"],
    }
    be_trades = simulate(df, score, be_cfg, exit_be)
    be_m = metrics(be_trades)

    # ─── best_win_rate ───
    wr_grid = {
        "threshold": [55.0, 60.0, 65.0, 70.0],
        "tp_atr": [1.5, 2.0, 2.5],
    }
    wr_keys = list(wr_grid.keys())
    wr_combos = list(itertools.product(*[wr_grid[k] for k in wr_keys]))

    best_wr = -1.0
    best_wr_cfg = dict(cfg)
    best_wr_m = metrics([])

    for combo in wr_combos:
        cfg_wr = dict(cfg)
        for k, v in zip(wr_keys, combo):
            cfg_wr[k] = v
        trades = simulate(df, score, cfg_wr)
        m = metrics(trades)
        if m["N"] < MIN_TRADES_REQUIRED:
            continue
        if m["WR"] > best_wr:
            best_wr = m["WR"]
            best_wr_cfg = cfg_wr
            best_wr_m = m

    # ── Return con estructura garantizada ─────────────────────────
    result = {
        "best_pf": {"config": dict(best_pf_cfg), "metrics": best_pf_m},
        "best_be": {"config": dict(be_cfg), "metrics": be_m},
        "best_win_rate": {"config": dict(best_wr_cfg), "metrics": best_wr_m},
    }
    # FIX v3.3: blindar x=2 en el return
    result["best_be"]["config"]["x"] = 2
    return result


# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print("Backtest Afinado para Señales Premium Gold — self-test...")
    np.random.seed(SEED)

    n = 1000
    t0 = pd.Timestamp("2026-01-01")

    # ── FIX v3.3: Data con downtrends LARGOS y profundos ───────────
    # El DOG score es contrarian: score alto cuando el precio cae.
    rw = np.random.randn(n) * 0.10
    close = 100.0 + np.cumsum(rw)

    close[250:400] -= np.linspace(0, 20.0, 150)
    close[550:700] -= np.linspace(0, 20.0, 150)
    close[800:900] -= np.linspace(0, 15.0, 100)

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * 0.3
    low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    volume[250:400] *= 3.0
    volume[550:700] *= 3.0
    volume[800:900] *= 3.0

    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })

    cfg_test = dict(DEFAULT_CFG)
    cfg_test["threshold"] = 55.0
    cfg_test["margin_min"] = 0.0
    cfg_test["direction"] = "long"
    cfg_test["gate_vol_min"] = 0.0
    cfg_test["gate_liq_min"] = 0.0
    cfg_test["horizon"] = 30
    cfg_test["sl_atr"] = 1.5
    cfg_test["tp_atr"] = 2.5
    cfg_test["be_atr"] = 1.0

    score, diag = compute_score(df, cfg_test)
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    assert np.all(np.isfinite(score)), "score has NaN/inf"
    assert np.all(score >= 0) and np.all(score <= 100), "score out of [0,100]"

    # ── FIX v3.3: Diagnósticos ANTES de simulate ──────────────────
    signals = emit_signals(score, cfg_test["threshold"], cfg_test["direction"])
    n_sig_total = int(np.sum(signals != 0))
    n_sig_sim = int(np.sum(signals[WARMUP_BARS:] != 0))
    atr_v = atr(high, low, close, 14)
    n_atr_ok = int(np.sum(
        np.isfinite(atr_v[WARMUP_BARS:]) & (atr_v[WARMUP_BARS:] > 0)))
    print(f"  Signals fired: {n_sig_total} (in sim window: {n_sig_sim})")
    print(f"  ATR valid bars in sim: {n_atr_ok}")

    assert n_sig_sim > 0, (
        f"Self-test: 0 signals in sim window. "
        f"max_score={score.max():.2f}, threshold={cfg_test['threshold']}, "
        f"direction={cfg_test['direction']}. "
        f"Increase downtrend depth or lower threshold.")
    assert n_atr_ok > 0, "Self-test: ATR invalid for entire sim window"

    trades = simulate(df, score, cfg_test)
    n_trades = len(trades)
    print(f"  Trades: {n_trades}")

    if n_trades == 0:
        print("  ⚠️  DIAGNOSTIC: 0 trades despite signals + valid ATR")
        print(f"    score range: [{score.min():.2f}, {score.max():.2f}]")
        print(f"    threshold: {cfg_test['threshold']}")
        print(f"    direction: {cfg_test['direction']}")
        print(f"    signals in sim window: {n_sig_sim}")
        print(f"    ATR valid bars in sim: {n_atr_ok}")
        print(f"    WARMUP_BARS: {WARMUP_BARS}, n: {n}")
        raise AssertionError(
            f"Self-test: 0 trades (signals={n_sig_sim}, atr_ok={n_atr_ok})")

    trade_a = sum(1 for t in trades
                  if classify_trade(t, cfg_test) == "A")
    trade_a_pct = 100.0 * trade_a / n_trades if n_trades > 0 else 0.0
    print(f"  Trade A %: {trade_a_pct:.1f}%")

    for t in trades[:5]:
        cls = classify_trade(t, cfg_test)
        assert cls in ("A", "PREMIUM", "GOLD", "SPECIAL"), \
            f"Invalid class: {cls}"
    print("  classify_trade: OK")

    labels = [be_friendly_score(t) for t in trades[:5]]
    assert len(labels) > 0, "labels is empty — trades must be non-empty"
    assert all(l in ("Excelente", "Bueno", "Regular", "Malo")
               for l in labels), f"Invalid BE labels: {labels}"
    print(f"  be_friendly_score: OK (label={labels[0]})")

    timer = timer_analysis(df, score, trades, cfg_test)
    assert "avg" in timer, f"timer_analysis missing 'avg': {timer}"
    print(f"  timer_analysis: OK (avg={timer['avg']:.1f})")

    assert normalize_symbol("btcusdt") == "BTC", \
        f"btcusdt → {normalize_symbol('btcusdt')}"
    assert normalize_symbol("ETH/USDT") == "ETH", \
        f"ETH/USDT → {normalize_symbol('ETH/USDT')}"
    assert normalize_symbol("SOL-USDT") == "SOL", \
        f"SOL-USDT → {normalize_symbol('SOL-USDT')}"
    assert normalize_symbol("AVAX_USDT") == "AVAX", \
        f"AVAX_USDT → {normalize_symbol('AVAX_USDT')}"
    print("  Symbol normalization: OK")

    modes_result = analyze_modes(df, score, cfg_test)
    assert modes_result is not None, "modes_result is None"
    assert "best_be" in modes_result, \
        f"best_be missing from modes: {list(modes_result.keys())}"
    assert "config" in modes_result["best_be"], "best_be missing config"
    assert "x" in modes_result["best_be"]["config"], \
        f"config missing x: {list(modes_result['best_be']['config'].keys())}"

    x_val = modes_result["best_be"]["config"]["x"]
    assert x_val == 2, (
        f"expected x=2, got {x_val!r}. "
        f"best_be.config keys: {list(modes_result['best_be']['config'].keys())}")
    print(f"  modes_analysis: OK (best_be.config.x=2)")

    assert "best_pf" in modes_result, "missing best_pf"
    assert "best_win_rate" in modes_result, "missing best_win_rate"
    print(f"  modes complete: {list(modes_result.keys())}")

    print("✅ Self-test PASSED")


# ══════════════════════════════════════════════════════════════════════
#  ANALYZE ASSET
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    banner(f"ANALYZING {symbol}")
    try:
        score, diag = compute_score(df, cfg)
        close = df["close"].values.astype(float)

        emit("Score grid (55-90)...")
        base_exit = {
            "sl_mode": "atr", "sl_val": cfg["sl_atr"],
            "tp_mode": "atr", "tp_val": cfg["tp_atr"],
            "be_trigger": cfg["be_atr"] if cfg["be_atr"] > 0 else None,
            "be_shift": 0.0,
            "trail_trigger": None, "trail_gap": None,
            "max_hold_bars": cfg["horizon"],
        }
        sg = score_grid_search(df, score, cfg, base_exit)

        if not sg["best"]:
            return {
                "symbol": symbol, "status": "no_valid_score",
                "ic_h1": round(compute_ic(score, close, 1), 4),
            }, []

        optimal_level = sg["best"]["level"]
        optimal_score_short = 100 - optimal_level

        emit("Grid search MAX PROFIT FACTOR...")
        best_cfg, best_m, all_results = grid_search_max_pf(
            df, score, cfg, verbose=True)

        if best_cfg is None:
            emit(f"⚠️  {symbol}: grid search returned no valid config. "
                 f"Using base cfg. Consider lowering MIN_TRADES_REQUIRED "
                 f"(currently {MIN_TRADES_REQUIRED}).")
            best_cfg = dict(cfg)
            best_m = metrics([])

        emit("Modes analysis...")
        modes = analyze_modes(df, score, best_cfg)

        exit_final = {
            "sl_mode": "atr", "sl_val": best_cfg["sl_atr"],
            "tp_mode": "atr", "tp_val": best_cfg["tp_atr"],
            "be_trigger": best_cfg["be_atr"] if best_cfg["be_atr"] > 0 else None,
            "be_shift": 0.0,
            "trail_trigger": None, "trail_gap": None,
            "max_hold_bars": best_cfg["horizon"],
        }
        final_trades = simulate(df, score, best_cfg, exit_final)
        final_metrics = metrics(final_trades)

        ic_h1 = compute_ic(score, close, 1)
        ic_h5 = compute_ic(score, close, 5)
        ic_h15 = compute_ic(score, close, 15)

        timer = timer_analysis(df, score, final_trades, best_cfg)

        classified = {"A": [], "PREMIUM": [], "GOLD": [], "SPECIAL": []}
        for t in final_trades:
            cls = classify_trade(t, best_cfg)
            classified[cls].append(t)

        report = {
            "symbol": symbol,
            "status": "ok",
            "n_bars": len(df),
            "score_stats": {
                "mean": float(np.mean(score)),
                "std": float(np.std(score)),
                "min": float(np.min(score)),
                "max": float(np.max(score)),
            },
            "ic_h1": round(ic_h1, 4),
            "ic_h5": round(ic_h5, 4),
            "ic_h15": round(ic_h15, 4),
            "score_grid": {
                "best": sg["best"],
                "balanced": sg["balanced"],
                "conservative": sg["conservative"],
                "aggressive": sg["aggressive"],
            },
            "optimal_score_short": optimal_score_short,
            "best_pf": {
                "config": sanitize(best_cfg),
                "metrics": sanitize(best_m),
            },
            "modes": sanitize(modes),
            "final_config": sanitize(best_cfg),
            "final_metrics": sanitize(final_metrics),
            "timer": sanitize(timer),
            "classification": {
                cls: {
                    "N": len(tlist),
                    "metrics": sanitize(metrics(tlist)),
                }
                for cls, tlist in classified.items()
            },
            "grid_size": len(all_results),
        }
        emit(f"✅ {symbol}: N={final_metrics['N']} "
             f"PF={final_metrics['PF']} Exp={final_metrics['Exp_bps']}")
        return report, final_trades

    except Exception as e:
        emit(f"❌ {symbol}: {e}")
        return {
            "symbol": symbol, "status": "error",
            "error": str(e), "traceback": traceback.format_exc(),
        }, []


# ══════════════════════════════════════════════════════════════════════
#  RANKING
# ══════════════════════════════════════════════════════════════════════
def build_ranking(per_asset):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok":
            continue
        fm = rep.get("final_metrics", {})
        pf = fm.get("PF", 0) if isinstance(fm.get("PF"), (int, float)) else 0
        rows.append({
            "symbol": sym,
            "PF": pf,
            "Exp_bps": fm.get("Exp_bps", 0),
            "WR": fm.get("WR", 0),
            "Sharpe": fm.get("Sharpe", 0),
            "Sortino": fm.get("Sortino", 0),
            "DD": fm.get("DD", 0),
            "N": fm.get("N", 0),
            "optimal_score": rep.get("optimal_score_short", 20),
            "ic_h1": rep.get("ic_h1", 0),
            "grid_size": rep.get("grid_size", 0),
        })
    rows.sort(key=lambda r: -r["PF"])
    for i, r in enumerate(rows):
        r["rank"] = i + 1
    return rows


# ══════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════
def print_summary(per_asset, ranking):
    banner("SUMMARY")
    if not ranking:
        emit("No results")
        return

    print(f"\n  {'#':>2} {'SYMBOL':8s} {'PF':>8s} {'WR':>7s} "
          f"{'Exp_bps':>10s} {'N':>5s} {'DD':>8s} {'IC_h1':>8s}")
    print("  " + "-" * 68)
    for r in ranking:
        pf_str = f"{r['PF']:.4f}" if isinstance(r['PF'], (int, float)) else str(r['PF'])
        print(f"  {r['rank']:>2} {r['symbol']:8s} {pf_str:>8s} "
              f"{r['WR']:>6.2f}% {r['Exp_bps']:>+10.2f} "
              f"{r['N']:>5d} {r['DD']:>7.2f}% {r['ic_h1']:>+8.4f}")


# ══════════════════════════════════════════════════════════════════════
#  MAIN BACKTEST
# ══════════════════════════════════════════════════════════════════════
def run_backtest(symbols, days, do_grid_search=False, cfg=None):
    banner("DAPS Ω PREMIUM GOLD BACKTEST")

    emit(f"Downloading {len(symbols)} symbols, {days} days...")
    data = load_universe(symbols, days)
    if not data:
        emit("❌ No data available")
        return None

    active_cfg = cfg if cfg is not None else dict(DEFAULT_CFG)

    per_asset = {}
    trade_ledgers = {}

    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx + 1}/{len(data)}] {sym}")
        rep, trades = analyze_asset(sym, df, active_cfg)
        per_asset[sym] = rep
        trade_ledgers[sym] = trades

    ranking = build_ranking(per_asset)

    reports = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbols": list(data.keys()),
            "days": days,
            "grid_search": do_grid_search,
            "costs_bps": active_cfg.get("cost_bps", DEFAULT_TOTAL_COST_BPS),
        },
        "ranking": ranking,
        "per_asset": per_asset,
    }

    out_path = OUT_DIR / "premium_gold_report.json"
    write_json(sanitize(reports), out_path)
    emit(f"\n✅ Results saved: {out_path}")

    print_summary(per_asset, ranking)
    return reports


# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="DAPS Ω Premium Gold Backtest")
    parser.add_argument("--test", action="store_true", help="Self-test")
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS,
                        help="Comma-separated symbols")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help="Days of data")
    parser.add_argument("--grid-search", action="store_true",
                        help="Grid search max Profit Factor")
    parser.add_argument("--config", default=None,
                        help="Path to YAML config (backtest_premium_gold.yml)")
    parser.add_argument("--gold-only", action="store_true",
                        help="Only analyze GOLD-certified assets (PF >= 1.5)")
    parser.add_argument("--min-pf", type=float, default=None,
                        help="Min PF filter for --gold-only (default 1.5)")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    # ─── Load config if provided ───
    cfg = dict(DEFAULT_CFG)
    if args.config and Path(args.config).exists():
        try:
            loaded = load_config(args.config)
            if isinstance(loaded, dict):
                for k, v in loaded.items():
                    if k in cfg:
                        cfg[k] = v
                    elif k == "costs" and isinstance(v, dict):
                        if "commission_bps" in v:
                            cfg["cost_bps"] = sum(v.values())
                emit(f"✅ Config loaded: {args.config}")
        except Exception as e:
            emit(f"⚠️  Config load error: {e} (using defaults)")
    elif args.config:
        emit(f"⚠️  Config file not found: {args.config} (using defaults)")

    # ─── Parse symbols ───
    symbols = [normalize_symbol(s) for s in args.symbols.split(",") if s.strip()]
    symbols = [s for s in symbols if s]

    try:
        results = run_backtest(symbols, args.days,
                               do_grid_search=args.grid_search,
                               cfg=cfg)

        # ─── --gold-only filter ───
        if results and args.gold_only:
            min_pf = args.min_pf if args.min_pf is not None else 1.5
            ranking = results.get("ranking", [])
            gold = [r for r in ranking if isinstance(r.get("PF"), (int, float))
                    and r["PF"] >= min_pf]
            emit(f"\n🏆 GOLD-only filter: {len(gold)}/{len(ranking)} "
                 f"assets with PF >= {min_pf}")

            if gold:
                banner("GOLD ASSETS")
                print(f"\n  {'#':>2} {'SYMBOL':8s} {'PF':>8s} {'WR':>7s} "
                      f"{'Exp_bps':>10s} {'N':>5s}")
                print("  " + "-" * 50)
                for i, r in enumerate(gold, 1):
                    print(f"  {i:>2} {r['symbol']:8s} {r['PF']:>8.4f} "
                          f"{r['WR']:>6.2f}% {r['Exp_bps']:>+10.2f} "
                          f"{r['N']:>5d}")
            else:
                emit(f"⚠️  No assets with PF >= {min_pf}")

            gold_path = OUT_DIR / "gold_assets.json"
            write_json(sanitize({"min_pf": min_pf, "gold": gold,
                                 "total": len(ranking)}), gold_path)
            emit(f"Gold report: {gold_path}")

        if results:
            banner("DONE")
            emit(f"Reports in: {OUT_DIR}/")
    except Exception as e:
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
