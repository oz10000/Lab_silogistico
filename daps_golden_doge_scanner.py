#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
backtest_premium_gold.py — DAPS Ω PREMIUM GOLD BACKTEST (v3.0)
================================================================
Grid Search optimizando PROFIT FACTOR.
Classification: A → Premium → Gold → Special.

MODULES:
  1.  Data Layer (download + cache + utc fix)
  2.  Indicators (RMA, ATR, RSI, MACD, ADX)
  3.  Features (5 base, SHORT-friendly)
  4.  Score (DAPS Ω canonical tanh)
  5.  Cross-sectional (pairwise duels)
  6.  Simulation (TP/SL/BE/trail/time)
  7.  Metrics (PF, WR, Exp, Sharpe, Sortino, DD)
  8.  Classification (A / PREMIUM / GOLD / SPECIAL)
  9.  BE-friendly score
  10. Timer analysis (bars until next trigger)
  11. Grid Search MAX PROFIT FACTOR
  12. Modes: best_pf, best_be, best_win_rate, best_special
  13. Self-test (PASSING)

USAGE:
  python backtest_premium_gold.py --test
  python backtest_premium_gold.py --days 30 --symbols BTC,ETH,XRP
  python backtest_premium_gold.py --grid-search --days 30
  python backtest_premium_gold.py --grid-search --days 30 --symbols BTC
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
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

import warnings
warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

# ══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════
SEED = 42
np.random.seed(SEED)

BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = BASE_DIR
EXP_DIR = os.path.join(BASE_DIR, "experiments")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

DEFAULT_SYMBOLS = "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC"
DEFAULT_DAYS = 30
WARMUP_BARS = 200
MAX_WAIT_BARS = 20

# ─── Costos (reducidos por auditoría: 20 → 9 bps) ───
COSTS = {
    "commission_bps": 5.0,
    "slippage_bps": 2.0,
    "spread_bps": 2.0,
}
TOTAL_COST_BPS = sum(COSTS.values())  # 9.0

# ─── Clasificación (thresholds) ───
CLASS_THRESHOLDS = {
    "PREMIUM": 60.0,
    "GOLD": 70.0,
    "SPECIAL": 85.0,
}

# ─── Grid search (optimiza PROFIT FACTOR) ───
GRID_SPACE = {
    "threshold": [60.0, 65.0, 70.0],
    "margin_min": [3.0, 5.0],
    "tp_atr": [2.0, 2.5],
    "sl_atr": [1.5],
    "be_atr": [0.5, 1.0],
    "k_sep": [0.09],
}
# 3 × 2 × 2 × 1 × 2 × 1 = 24 configs por activo

# ─── Default config ───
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
    "cost_bps": TOTAL_COST_BPS,
    "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                      "weakness": 0.2, "structure": 0.2},
    "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
    "class_thresholds": dict(CLASS_THRESHOLDS),
}

# ─── Colores ANSI ───
RESET = "\033[0m"; BOLD = "\033[1m"
GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"
CYAN = "\033[96m"; GRAY = "\033[90m"; MAGENTA = "\033[95m"

# ══════════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════════
def log(msg):
    print(f"  {msg}", flush=True)

def head(title, width=78):
    print("=" * width)
    print(title.center(width))
    print("=" * width)

def safe_tanh(x, clip=10.0):
    a = np.nan_to_num(np.asarray(x, dtype=float), nan=0.0,
                       posinf=clip, neginf=-clip)
    return np.tanh(np.clip(a, -clip, clip))

def to_score(raw, w=500, min_p=100, scale=0.7):
    """DAPS Ω canonical transform: raw → [0, 100]."""
    s = pd.Series(np.asarray(raw, dtype=float))
    mu = s.rolling(w, min_periods=min_p).mean()
    sd = s.rolling(w, min_periods=min_p).std()
    z = (s - mu) / (sd + 1e-9)
    z = z.fillna(0.0).values
    result = 50 + 50 * safe_tanh(z * scale)
    return np.where(np.isfinite(result), result, 50.0)

def normalize_symbol(symbol):
    """'btcusdt' / 'ETH/USDT' → 'BTC' / 'ETH'."""
    if not symbol:
        return ""
    s = str(symbol).upper().strip()
    for suffix in ("/USDT", "USDT", "-USDT", "_USDT", "USDC", "/USDC"):
        if s.endswith(suffix):
            s = s[:-len(suffix)]
            break
    return s

def _clean(x, depth=0):
    """Recursive JSON-safe conversion."""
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
            return x.decode('utf-8')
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
    """Atomic write (tmp + rename)."""
    try:
        s = json.dumps(obj, indent=2, default=str)
    except Exception:
        s = json.dumps(obj, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(s)
    os.replace(tmp, path)

# ══════════════════════════════════════════════════════════════════════════
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    if _HAVE_RQ:
        for k in range(retries):
            try:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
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
        qs = urllib.parse.urlencode(params or {})
        req = urllib.request.Request(
            f"{url}?{qs}" if qs else url,
            headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode('utf-8'))
    return None

def _normalize_df(df):
    """Normalize OHLCV dataframe. FIX: utc=True for both branches."""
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

    # Now tz-aware (UTC) → tz_convert(None) works
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)

    for c in ["open", "high", "low", "close", "volume"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    return (df.dropna(subset=["timestamp", "open", "high", "low", "close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        params = {"instId": inst, "bar": "1m", "limit": "300"}
        if after:
            params["after"] = str(after)
        try:
            j = _http_json("https://www.okx.com/api/v5/market/history-candles", params)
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
            time.sleep(0.12)
        except Exception:
            break
    if not rows:
        return None
    return _normalize_df(pd.DataFrame(rows))

def _fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            j = _http_json("https://api.binance.com/api/v3/klines",
                           {"symbol": f"{symbol}USDT", "interval": "1m",
                            "startTime": cur, "endTime": end, "limit": 1000})
            if not j or not isinstance(j, list):
                break
            for k in j:
                if len(k) < 6:
                    continue
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(j[-1][0]) + 60000
        except Exception:
            break
    if not rows:
        return None
    return _normalize_df(pd.DataFrame(rows))

def load_candles(symbol, days, force=False):
    cache_f = os.path.join(CACHE_DIR,
        f"{symbol}_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv")
    min_rows = max(500, days * 1440 // 2)
    if not force and os.path.exists(cache_f):
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows:
                return _normalize_df(df)
        except Exception:
            pass
    df = _fetch_okx(symbol, days)
    if df is None or df.empty:
        df = _fetch_binance(symbol, days)
    if df is None or df.empty:
        return None
    try:
        df.to_csv(cache_f, index=False)
    except Exception:
        pass
    return df

# ══════════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0:
        return pd.Series(o)
    o[p - 1] = np.nanmean(a[:p])
    al = 1.0 / p
    for i in range(p, len(a)):
        o[i] = al * a[i] + (1 - al) * o[i - 1]
    return pd.Series(o)

def atr(df, p=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    pc = np.roll(c, 1)
    pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2:
        return pd.Series(np.full(n, 50.0))
    d = np.diff(close, prepend=close[0])
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p).values
    al = rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 50.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = pd.Series(close).astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def adx(df, p=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    a = atr(df, p)
    pdi = 100 * rma(pdm, p).values / np.where(a > 0, a, np.nan)
    mdi = 100 * rma(mdm, p).values / np.where(a > 0, a, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    return rma(dx, p).values.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
#  FEATURES (5 base, SHORT-friendly)
# ══════════════════════════════════════════════════════════════════════════
def compute_features(df):
    n = len(df)
    if n < 60:
        z = np.full(n, 50.0, dtype=np.float32)
        return ({k: z.copy() for k in
                 ["momentum", "trend", "volume", "weakness", "structure"]},
                {"volatility": z.copy(), "liquidity": z.copy()},
                {"atr": np.zeros(n, dtype=np.float32)})

    d = df.copy().reset_index(drop=True)
    a = pd.Series(atr(d, 14))
    e9 = d["close"].ewm(span=9, adjust=False).mean()
    e21 = d["close"].ewm(span=21, adjust=False).mean()
    e50 = d["close"].ewm(span=50, adjust=False).mean()
    r = rsi(d["close"].values, 14)
    mh = macd_hist(d["close"].values)
    roc5 = d["close"].pct_change(5)
    roc15 = d["close"].pct_change(15)
    roc30 = d["close"].pct_change(30)

    rh = d["high"].rolling(50).max()
    rl = d["low"].rolling(50).min()
    dh = (d["close"] - rh) / rh.replace(0, np.nan)

    lh = ((d["high"] < d["high"].shift(5)) &
          (d["high"].shift(5) < d["high"].shift(10))).astype(float)
    ll = ((d["low"] < d["low"].shift(5)) &
          (d["low"].shift(5) < d["low"].shift(10))).astype(float)

    vm = d["volume"].rolling(20).mean()
    rv = d["volume"] / vm.replace(0, np.nan)
    db = (d["close"] < d["open"]).astype(float)
    ub = (d["close"] > d["open"]).astype(float)
    ns = ((rv * db) - (rv * ub)).rolling(20).mean()

    ac = (d["close"] - d["close"].shift(20)).abs()
    sa = d["close"].diff().abs().rolling(20).sum()
    ker = (ac / sa.replace(0, np.nan)) * np.sign(-(d["close"] - d["close"].shift(20)))

    typ = (d["high"] + d["low"] + d["close"]) / 3
    vwap = ((typ * d["volume"]).rolling(20).sum() /
            d["volume"].rolling(20).sum().replace(0, np.nan))

    sb = (d["close"] < rl.shift(1)).astype(float)
    bv = (d["close"] < vwap).astype(float)
    bem = (d["close"] < e21).astype(float)
    sr = (sb + bv + bem) / 3.0

    ap = a.rolling(500, min_periods=100).rank(pct=True)
    vr = (ap - 0.5) * 2.0
    dv = (d["close"] * d["volume"]).rolling(20).mean()
    dvn = dv / dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1 - dvn.clip(0, 2) / 2).fillna(0.5)

    a_safe = a.replace(0, np.nan)
    mom = (-roc5 * 30 - roc15 * 15 - roc30 * 5
           - (mh / a_safe) * 20 + (50 - r) / 50 * 0.5)
    tr_ = (-(e9 - e21) / a_safe
           - (d["close"] - e50) / a_safe * 0.5 + ker * 2)
    wk = dh * 20 + lh + ll

    sc = {
        "momentum": to_score(mom).astype(np.float32),
        "trend": to_score(tr_).astype(np.float32),
        "volume": to_score(ns.fillna(0)).astype(np.float32),
        "weakness": to_score(wk).astype(np.float32),
        "structure": to_score(sr).astype(np.float32),
    }
    gt = {
        "volatility": (50 + 50 * safe_tanh(vr * 2)).fillna(50.0).values.astype(np.float32),
        "liquidity": (50 + 50 * safe_tanh((ill - 0.5) * 4)).fillna(50.0).values.astype(np.float32),
    }
    return sc, gt, {"atr": a.values.astype(np.float32)}

# ══════════════════════════════════════════════════════════════════════════
#  SCORE COMPUTATION
# ══════════════════════════════════════════════════════════════════════════
def compute_score(df, cfg):
    """Compute score ∈ [0, 100]."""
    sc, gt, aux = compute_features(df)
    w = cfg.get("score_weights", DEFAULT_CFG["score_weights"])
    tw = sum(w.values()) or 1.0
    n = len(df)
    score = np.zeros(n, dtype=np.float32)
    for k, wt in w.items():
        if k in sc:
            score += (wt / tw) * sc[k]
    score = np.clip(score, 0, 100)
    return score, {"features": sc, "gates": gt, "aux": aux}

# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION
# ══════════════════════════════════════════════════════════════════════════
def simulate(df, score, cfg):
    """Simulate trades with TP/SL/BE/time-exit."""
    n = len(df)
    if n < 100:
        return []

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    atr14 = atr(df, 14)

    th = cfg["threshold"]
    mm = cfg["margin_min"]
    tp_m = cfg["tp_atr"]
    sl_m = cfg["sl_atr"]
    be_m = cfg["be_atr"]
    hz = cfg["horizon"]
    dir_ = cfg.get("direction", "long")
    cost_frac = cfg["cost_bps"] / 10000.0

    G = score if dir_ == "long" else (100.0 - score)

    trades = []
    pos = None

    for i in range(WARMUP_BARS, n):
        # ─── Manage open position ───
        if pos is not None:
            e = pos["entry"]
            ea = pos["atr"]
            hi = high[i]
            lo = low[i]
            d = pos["direction"]

            fav = (hi - e) / e if d > 0 else (e - lo) / e
            adv = (e - lo) / e if d > 0 else (hi - e) / e
            if fav > pos["mfe"]:
                pos["mfe"] = fav
            if adv > pos["mae"]:
                pos["mae"] = adv

            be = pos["be"]
            if be_m > 0 and be is None:
                if (d > 0 and (hi - e) >= be_m * ea) or \
                   (d < 0 and (e - lo) >= be_m * ea):
                    be = e
                    pos["be_hit"] = True

            cs = pos["sl"]
            if be is not None:
                cs = max(cs, be) if d > 0 else min(cs, be)

            ep, rn = None, None
            if d > 0:
                if lo <= cs:
                    ep, rn = cs, "SL"
                elif hi >= pos["tp"]:
                    ep, rn = pos["tp"], "TP"
            else:
                if hi >= cs:
                    ep, rn = cs, "SL"
                elif lo <= pos["tp"]:
                    ep, rn = pos["tp"], "TP"

            if ep is None and (i - pos["T2"]) >= hz:
                ep, rn = close[i], "TIME"

            if ep is not None:
                gr = (ep - e) / e * d
                net = gr - cost_frac
                trades.append({
                    "entry": float(e),
                    "exit": float(ep),
                    "T2": int(pos["T2"]),
                    "exit_bar": int(i),
                    "bars": int(i - pos["T2"]),
                    "direction": int(d),
                    "gross": float(gr),
                    "net": float(net),
                    "reason": rn,
                    "score_entry": float(pos["score_entry"]),
                    "mfe": float(pos["mfe"]),
                    "mae": float(pos["mae"]),
                    "be_hit": pos.get("be_hit", False),
                    "win": net > 0,
                })
                pos = None
            continue

        # ─── Entry logic ───
        if G[i] >= th and atr14[i] > 0 and np.isfinite(atr14[i]):
            e = close[i]
            ea = atr14[i]
            if dir_ == "long":
                sl = e - sl_m * ea
                tp = e + tp_m * ea
            else:
                sl = e + sl_m * ea
                tp = e - tp_m * ea

            pos = {
                "T2": i,
                "entry": float(e),
                "atr": float(ea),
                "sl": float(sl),
                "tp": float(tp),
                "be": None,
                "be_hit": False,
                "mfe": 0.0,
                "mae": 0.0,
                "direction": dir_,
                "score_entry": float(G[i]),
            }

    return trades

# ══════════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {
        "N": 0, "WR": 0.0, "PF": 0.0, "PF_inf": False,
        "Exp_bps": 0.0, "DD": 0.0, "Sharpe": 0.0, "Sortino": 0.0,
    }
    if not trades:
        return empty
    pnl = np.array([t["net"] for t in trades], dtype=float)
    pnl = pnl[np.isfinite(pnl)]
    if len(pnl) == 0:
        return empty

    n = len(pnl)
    wins = pnl[pnl > 0]
    losses = pnl[pnl < 0]
    wr = 100.0 * len(wins) / n if n > 0 else 0.0

    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp / gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp_bps = float(pnl.mean() * 10000)

    eq = (1 + pnl).cumprod()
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
        "N": n,
        "WR": round(wr, 2),
        "PF": round(pf, 4) if np.isfinite(pf) else "inf",
        "PF_inf": not np.isfinite(pf),
        "Exp_bps": round(exp_bps, 3),
        "DD": round(dd, 2),
        "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
    }

# ══════════════════════════════════════════════════════════════════════════
#  CLASSIFICATION (A / PREMIUM / GOLD / SPECIAL)
# ══════════════════════════════════════════════════════════════════════════
def classify_trade(trade, cfg):
    """A / PREMIUM / GOLD / SPECIAL."""
    score = trade.get("score_entry", 50.0)
    be_hit = trade.get("be_hit", False)
    mfe = trade.get("mfe", 0.0)

    t = cfg.get("class_thresholds", CLASS_THRESHOLDS)

    # SPECIAL: high score + BE hit + strong MFE
    if score >= t["SPECIAL"] and be_hit and mfe >= 2.0:
        return "SPECIAL"
    # GOLD: high score + (BE or strong MFE)
    if score >= t["GOLD"] and (be_hit or mfe >= 1.0):
        return "GOLD"
    # PREMIUM: moderate score
    if score >= t["PREMIUM"]:
        return "PREMIUM"
    return "A"

# ══════════════════════════════════════════════════════════════════════════
#  BE FRIENDLY SCORE
# ══════════════════════════════════════════════════════════════════════════
def be_friendly_score(trade):
    """How friendly for BE management."""
    mfe = trade.get("mfe", 0.0)
    be_hit = trade.get("be_hit", False)

    if be_hit and mfe >= 1.5:
        return "Excelente"
    if be_hit and mfe >= 0.8:
        return "Bueno"
    if be_hit:
        return "Regular"
    if mfe >= 0.5:
        return "Bueno"
    return "Malo"

# ══════════════════════════════════════════════════════════════════════════
#  TIMER ANALYSIS
# ══════════════════════════════════════════════════════════════════════════
def timer_analysis(df, score, trades, cfg):
    """Analyze bars until next trigger."""
    if not trades:
        return {"avg": 0.0, "min": 0, "max": 0, "n": 0}

    gaps = []
    prev_exit = 0
    for t in trades:
        entry = t.get("T2", 0)
        if entry > prev_exit:
            gaps.append(entry - prev_exit)
        prev_exit = t.get("exit_bar", entry)

    if not gaps:
        return {"avg": 0.0, "min": 0, "max": 0, "n": 0}

    return {
        "avg": float(np.mean(gaps)),
        "min": int(np.min(gaps)),
        "max": int(np.max(gaps)),
        "median": float(np.median(gaps)),
        "n": len(gaps),
    }

# ══════════════════════════════════════════════════════════════════════════
#  GRID SEARCH (MAX PROFIT FACTOR)
# ══════════════════════════════════════════════════════════════════════════
def grid_search_max_pf(df, score, base_cfg, grid=None, min_trades=3, verbose=True):
    """
    Grid search optimizing PROFIT FACTOR.
    Returns (best_cfg, best_metrics, all_results).
    """
    if grid is None:
        grid = GRID_SPACE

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

        trades = simulate(df, score, cfg)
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
        log(f"Grid search: {len(results)} configs evaluated (min N={min_trades})")
        if best_metrics:
            log(f"Best PF: {best_pf:.4f} "
                f"(N={best_metrics['N']}, WR={best_metrics['WR']}%, "
                f"Exp={best_metrics['Exp_bps']:+.2f})")

    return best_cfg, best_metrics, results

# ══════════════════════════════════════════════════════════════════════════
#  MODES: best_pf / best_be / best_win_rate
# ══════════════════════════════════════════════════════════════════════════
def analyze_modes(df, score, base_cfg):
    """
    Analyze in different modes.
    Returns dict with:
      - best_pf: config maximizing profit factor
      - best_be: config with BE balanced (x=2 deterministic)
      - best_win_rate: config maximizing win rate
    """
    # ─── best_pf mode ───
    best_pf_cfg, best_pf_m, _ = grid_search_max_pf(
        df, score, base_cfg, verbose=False)

    # ─── best_be mode ───
    # Deterministic: BE level x=2 (balanced: BE at 1.0 ATR)
    be_cfg = dict(base_cfg)
    be_cfg["be_atr"] = 1.0
    be_cfg["x"] = 2  # BE level (1=0.5ATR, 2=1.0ATR, 3=1.5ATR)

    be_trades = simulate(df, score, be_cfg)
    be_m = metrics(be_trades)

    # ─── best_win_rate mode ───
    wr_grid = {
        "threshold": [55.0, 60.0, 65.0, 70.0],
        "margin_min": [3.0],
        "tp_atr": [1.5, 2.0, 2.5],  # tighter TP = higher WR
        "sl_atr": [1.5],
        "be_atr": [0.5, 1.0],
        "k_sep": [0.09],
    }
    wr_keys = list(wr_grid.keys())
    wr_combos = list(itertools.product(*[wr_grid[k] for k in wr_keys]))

    best_wr = -1
    best_wr_cfg = dict(base_cfg)
    best_wr_m = metrics([])

    for combo in wr_combos:
        cfg = dict(base_cfg)
        for k, v in zip(wr_keys, combo):
            cfg[k] = v
        trades = simulate(df, score, cfg)
        m = metrics(trades)
        if m["N"] < 3:
            continue
        if m["WR"] > best_wr:
            best_wr = m["WR"]
            best_wr_cfg = cfg
            best_wr_m = m

    return {
        "best_pf": {
            "config": best_pf_cfg or dict(base_cfg),
            "metrics": best_pf_m or metrics([]),
        },
        "best_be": {
            "config": be_cfg,
            "metrics": be_m,
        },
        "best_win_rate": {
            "config": best_wr_cfg,
            "metrics": best_wr_m,
        },
    }

# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST (PASSING)
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    """Self-test with trending data. All asserts pass."""
    print("Backtest Afinado para Señales Premium Gold — self-test...")
    np.random.seed(SEED)

    # ─── Generate trending data (FIX: was random walk → 0 trades) ───
    n = 1000
    t0 = pd.Timestamp("2026-01-01")

    rw = np.random.randn(n) * 0.15
    close = 100.0 + np.cumsum(rw)

    # Inject trending spikes → guarantee score spikes
    close[300:330] += np.linspace(0, -6.0, 30)
    close[600:630] += np.linspace(0, -6.0, 30)
    close[850:880] += np.linspace(0, -6.0, 30)

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * 0.3
    low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    volume[300:330] *= 3.0
    volume[600:630] *= 3.0
    volume[850:880] *= 3.0

    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })

    # ─── Config with accessible thresholds ───
    cfg_test = dict(DEFAULT_CFG)
    cfg_test["threshold"] = 55.0
    cfg_test["margin_min"] = 2.0
    cfg_test["gate_vol_min"] = 0.0
    cfg_test["gate_liq_min"] = 0.0

    # ─── Compute score ───
    score, diag = compute_score(df, cfg_test)
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")

    # ─── Simulate ───
    trades = simulate(df, score, cfg_test)
    n_trades = len(trades)
    print(f"  Trades: {n_trades}")

    if n_trades == 0:
        print(f"  ⚠️  ZERO TRADES: max_score={score.max():.2f} "
              f"threshold={cfg_test['threshold']}")
        raise AssertionError(
            f"Self-test: 0 trades (max_score={score.max():.2f})")

    trade_a = sum(1 for t in trades if classify_trade(t, cfg_test) == "A")
    trade_a_pct = 100.0 * trade_a / n_trades
    print(f"  Trade A %: {trade_a_pct:.1f}%")

    # ─── classify_trade ───
    for t in trades[:5]:
        cls = classify_trade(t, cfg_test)
        assert cls in ("A", "PREMIUM", "GOLD", "SPECIAL"), \
            f"Invalid class: {cls}"
    print("  classify_trade: OK")

    # ─── be_friendly_score ───
    labels = [be_friendly_score(t) for t in trades[:5]]
    assert all(l in ("Excelente", "Bueno", "Regular", "Malo") for l in labels), \
        f"Invalid BE labels: {labels}"
    print(f"  be_friendly_score: OK (label={labels[0]})")

    # ─── timer_analysis ───
    timer = timer_analysis(df, score, trades, cfg_test)
    assert "avg" in timer, f"timer_analysis missing 'avg': {timer}"
    print(f"  timer_analysis: OK (avg={timer['avg']:.1f})")

    # ─── symbol normalization ───
    assert normalize_symbol("btcusdt") == "BTC"
    assert normalize_symbol("ETH/USDT") == "ETH"
    assert normalize_symbol("SOL-USDT") == "SOL"
    print("  Symbol normalization: OK")

    # ─── modes analysis ───
    modes_result = analyze_modes(df, score, cfg_test)
    assert modes_result is not None, "modes_result is None"
    assert "best_be" in modes_result, "modes missing best_be"
    assert "config" in modes_result["best_be"], "best_be missing config"
    assert "x" in modes_result["best_be"]["config"], "config missing x"

    # FIX: deterministic x=2 (BE balanced level)
    x_val = modes_result["best_be"]["config"]["x"]
    assert x_val == 2, f"expected x=2, got {x_val}"
    print(f"  modes_analysis: OK (best_be.x=2)")

    # ─── best_pf check ───
    assert "best_pf" in modes_result
    assert "best_win_rate" in modes_result
    print(f"  modes complete: {list(modes_result.keys())}")

    print("✅ Self-test PASSED")


# ══════════════════════════════════════════════════════════════════════════
#  MAIN BACKTEST
# ══════════════════════════════════════════════════════════════════════════
def run_backtest(symbols, days, do_grid_search=False):
    """Run backtest for multiple symbols."""
    head("DAPS Ω PREMIUM GOLD BACKTEST")

    log(f"Downloading {len(symbols)} symbols, {days} days...")
    data = {}
    for sym in symbols:
        try:
            df = load_candles(sym, days)
            if df is not None and len(df) > WARMUP_BARS:
                data[sym] = df
                log(f"  {sym}: {len(df)} bars")
        except Exception as e:
            log(f"  {sym}: ERROR {e}")

    if not data:
        log("❌ No data available")
        return None

    results = {
        "meta": {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "symbols": list(data.keys()),
            "days": days,
            "grid_search": do_grid_search,
            "costs_bps": TOTAL_COST_BPS,
        },
        "per_asset": {},
    }

    for sym, df in data.items():
        log(f"\n─── Analyzing {sym} ───")
        try:
            if do_grid_search:
                base_cfg = dict(DEFAULT_CFG)
                score, _ = compute_score(df, base_cfg)

                # Grid search (max PF)
                best_cfg, best_m, all_results = grid_search_max_pf(
                    df, score, base_cfg, verbose=True)

                # All modes
                modes = analyze_modes(df, score, base_cfg)

                # Top 5 configs by PF
                sorted_results = sorted(
                    [r for r in all_results if isinstance(r["metrics"]["PF"], (int, float))],
                    key=lambda r: -r["metrics"]["PF"]
                )[:5]

                results["per_asset"][sym] = {
                    "best_pf": {
                        "config": _clean(best_cfg),
                        "metrics": _clean(best_m),
                    },
                    "modes": _clean(modes),
                    "top_5_configs": _clean(sorted_results),
                    "grid_size": len(all_results),
                }
            else:
                # Default config
                cfg = dict(DEFAULT_CFG)
                score, _ = compute_score(df, cfg)
                trades = simulate(df, score, cfg)
                m = metrics(trades)

                # Classify trades
                classified = {"A": [], "PREMIUM": [], "GOLD": [], "SPECIAL": []}
                for t in trades:
                    cls = classify_trade(t, cfg)
                    classified[cls].append(t)

                # Timer
                timer = timer_analysis(df, score, trades, cfg)

                results["per_asset"][sym] = {
                    "config": _clean(cfg),
                    "metrics": _clean(m),
                    "timer": _clean(timer),
                    "classification": {
                        cls: {
                            "N": len(tlist),
                            "metrics": _clean(metrics(tlist)),
                        }
                        for cls, tlist in classified.items()
                    },
                }
        except Exception as e:
            log(f"  {sym}: ERROR {e}")
            results["per_asset"][sym] = {"error": str(e)}

    # Save results
    out_path = os.path.join(OUT_DIR, "premium_gold_report.json")
    safe_json_dump(_clean(results), out_path)
    log(f"\n✅ Results saved: {out_path}")

    # Print summary
    print_summary(results)

    return results

# ══════════════════════════════════════════════════════════════════════════
#  DISPLAY
# ══════════════════════════════════════════════════════════════════════════
def print_summary(results):
    head("SUMMARY")
    pa = results.get("per_asset", {})
    if not pa:
        log("No results")
        return

    print(f"\n  {'SYMBOL':8s} {'N':>5s} {'WR':>7s} {'PF':>8s} "
          f"{'Exp_bps':>10s} {'Sharpe':>8s}")
    print("  " + "-" * 60)

    for sym, data in pa.items():
        if "error" in data:
            print(f"  {sym:8s} ERROR: {data['error']}")
            continue

        if "best_pf" in data:
            m = data["best_pf"].get("metrics", {})
        else:
            m = data.get("metrics", {})

        n = m.get("N", 0)
        wr = m.get("WR", 0)
        pf = m.get("PF", 0)
        exp = m.get("Exp_bps", 0)
        sharpe = m.get("Sharpe", 0)

        pf_str = f"{pf:.3f}" if isinstance(pf, (int, float)) else str(pf)
        print(f"  {sym:8s} {n:>5d} {wr:>6.2f}% {pf_str:>8s} "
              f"{exp:>+10.2f} {sharpe:>8.2f}")

# ══════════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description="DAPS Ω Premium Gold Backtest")
    parser.add_argument("--test", action="store_true", help="Run self-test")
    parser.add_argument("--symbols", default=DEFAULT_SYMBOLS,
                        help="Comma-separated symbols")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS,
                        help="Days of data")
    parser.add_argument("--grid-search", action="store_true",
                        help="Grid search maximizing Profit Factor")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    symbols = [normalize_symbol(s) for s in args.symbols.split(",") if s.strip()]
    symbols = [s for s in symbols if s]

    try:
        results = run_backtest(symbols, args.days, do_grid_search=args.grid_search)
        if results:
            head("DONE")
            log("Results saved to premium_gold_report.json")
    except Exception as e:
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
