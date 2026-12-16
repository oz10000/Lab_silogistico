#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtester Inteligente Omega — v8.0 (INFINITY Ω)
==================================================
Laboratorio cuantitativo completo para el Scanner Short Hunter.

NUEVO v8.0:
  * Score time-series analysis (SMA/EMA/slope/curvature/ROC/persistence/crosses)
  * Cross-asset ranking dynamics (who is #1..5 at each signal, leader changes)
  * LONG and SHORT labs (separate optimization + comparison)
  * Ranking function optimizer (5 formulas compared)
  * Philosophical/logical framework (formal logic analysis)
  * All output visible in GitHub Actions console
  * ZIP with 16 files (< 20): JSON + 13 CSVs + audit + philosophy.txt

FIXES vs v7.2:
  * Workflow: AQRE_DAYS default = 90 (3 meses)
  * Console: per-asset, sweeps, LONG/SHORT, ranking, philosophy printed
  * Score history captured per signal (with indicators)
  * deflated_sharpe guards (nan/inf/sd=0)
"""

import os, sys, glob, json, math, time, warnings, traceback, hashlib, zipfile, io
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
np.seterr(all="ignore")

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = BASE_DIR
os.makedirs(CACHE_DIR, exist_ok=True)

SEED = 42
QUICK = os.environ.get("AQRE_QUICK", "0") == "1"
FORCE_DL = os.environ.get("AQRE_FORCE_DL", "0") == "1"
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]
DAYS = int(os.environ.get("AQRE_DAYS", "90"))

SIM_CONFIG = {
    "initial_capital": 10000.0, "leverage": 1.0,
    "commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0,
    "risk_per_trade": 0.01, "max_concurrent_positions": 1,
}
OPTIMIZE_MANAGEMENT = True

REGIMES = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")
WARMUP_BARS = 200
MAX_WAIT_BARS = 20

PARAM_RANGES = {
    "threshold": (55.0, 90.0), "margin_min": (0.0, 20.0),
    "horizon": (15, 60),
    "sl_atr": (0.8, 3.0), "tp_atr": (1.5, 5.0), "be_atr": (0.0, 2.5),
    "k_sep": (0.05, 0.15),
    "gate_vol_min": (0.3, 0.7), "gate_liq_min": (0.2, 0.6),
}
CATEG = {
    "entry_type": ["immediate", "confirm", "breakout"],
    "trail": ["none", "after_be", "immediate"],
}

GRID_SEARCH_SPACE = {
    "threshold": [55, 60, 65, 70, 75, 80, 85],
    "margin_min": [0, 5, 10, 15],
    "horizon": [15, 30, 45, 60],
    "sl_atr": [1.0, 1.5, 2.0, 2.5],
    "tp_atr": [1.5, 2.0, 2.5, 3.0, 4.0],
    "be_atr": [0.0, 0.5, 1.0, 1.5, 2.0],
    "k_sep": [0.05, 0.10, 0.15],
    "gate_vol_min": [0.3, 0.5, 0.7],
    "gate_liq_min": [0.2, 0.4, 0.6],
    "entry_type": ["immediate", "confirm", "breakout"],
    "trail": ["none", "after_be", "immediate"],
}

N_WARMUP = 15 if QUICK else 25
N_GRID_ROUNDS = 1 if QUICK else 2
N_LOCAL = 5 if QUICK else 15
N_PERM = 50 if QUICK else 100
N_BOOT = 100 if QUICK else 200
N_FOLDS = 3
N_WFO_SAMPLES = 10 if QUICK else 20
N_TP_SWEEP = 6 if QUICK else 8
N_SL_SWEEP = 6 if QUICK else 8
N_BE_SWEEP = 5 if QUICK else 9

OBJ_W = {"expectancy": 0.35, "pf_bonus": 0.15, "stability": 0.15,
         "dd_penalty": 0.10, "overfit": 0.15, "fewtrades": 0.10}

THRESHOLDS_PCT = [round(x * 0.05, 2) for x in range(2, 21)]
MIN_SUBGROUP_N = 5
MIN_N_VAL = 3
MIN_N_TRAIN = 5

# ══════════════════════════════════════════════════════════════════════════
# UTILIDADES
# ══════════════════════════════════════════════════════════════════════════
def log(m): print(f"  {m}", flush=True)
def head(t): print("=" * 78); print(t.center(78)); print("=" * 78)

def total_cost_bps():
    return (SIM_CONFIG["commission_bps"] + SIM_CONFIG["slippage_bps"]
            + SIM_CONFIG["spread_bps"])

def _safe_tanh(x, clip=10.0):
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0,
                      posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    if is_series:
        return pd.Series(out, index=x.index)
    return out

def _to_score(raw, w=500):
    if isinstance(raw, np.ndarray):
        raw = pd.Series(raw)
    mu = raw.rolling(w, min_periods=100).mean()
    sd = raw.rolling(w, min_periods=100).std()
    z = (raw - mu) / (sd + 1e-9)
    return (50 + 50 * _safe_tanh(z * 0.7)).fillna(50.0)

def fallback_cfg(direction="short"):
    return {
        "threshold": 60.0, "margin_min": 5.0, "horizon": 30,
        "k_sep": 0.09, "gate_vol_min": 0.5, "gate_liq_min": 0.3,
        "entry_type": "immediate", "direction": direction,
        "sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.0, "trail": "none",
        "cooldown": 0,
        "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                          "weakness": 0.2, "structure": 0.2},
        "global_weights": {"own": 0.4, "cross": 0.4, "sep": 0.2},
        "cost_bps": total_cost_bps(),
        "intra_bar": "conservative",
        "max_wait": MAX_WAIT_BARS,
    }

def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.floating):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x

# ══════════════════════════════════════════════════════════════════════════
# DESCARGA (mismo que v7.2)
# ══════════════════════════════════════════════════════════════════════════
OKX_BASE = "https://www.okx.com"
OKX_PATH = "/api/v5/market/history-candles"
BINANCE_BASE = "https://api.binance.com"
TIMEOUT = 20
RETRIES = 3

def _http(url, params, timeout=TIMEOUT):
    if _HAVE_RQ:
        r = _rq.get(url, params=params, timeout=timeout)
        if r.status_code == 429:
            raise RuntimeError("429")
        r.raise_for_status()
        return r.json()
    qs = urllib.parse.urlencode(params)
    req = urllib.request.Request(f"{url}?{qs}", headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))

def _okx_batch(inst, after):
    params = {"instId": inst, "bar": "1m", "limit": "300"}
    if after is not None:
        params["after"] = str(after)
    for k in range(RETRIES):
        try:
            j = _http(OKX_BASE + OKX_PATH, params)
            if j.get("code") != "0":
                return None
            return j.get("data", [])
        except Exception:
            if k < RETRIES - 1:
                time.sleep(1 + k)
    return None

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        batch = _okx_batch(inst, after)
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
    return (pd.DataFrame(rows).drop_duplicates("timestamp")
              .sort_values("timestamp").reset_index(drop=True))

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
    cache_f = os.path.join(CACHE_DIR,
        f"{symbol}_{datetime.now(timezone.utc).strftime('%Y-%m-%d')}.csv")
    min_rows = max(500, days * 1440 // 2)
    if not force and os.path.exists(cache_f):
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

def load_panel(symbols, days, force=False, workers=4):
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for f in as_completed(futs):
            s = futs[f]
            try:
                df = f.result()
                if df is not None and not df.empty:
                    out[s] = df
            except Exception:
                pass
    if len(out) < 3:
        return None
    syms = sorted(out.keys())
    common = None
    for s in syms:
        t = set(out[s]["timestamp"].astype("int64").tolist())
        common = t if common is None else (common & t)
    common = sorted(common)
    if len(common) < 1000:
        return None
    c_arr = np.asarray(common, dtype=np.int64)
    for s in syms:
        mask = np.isin(out[s]["timestamp"].astype("int64").values, c_arr)
        out[s] = out[s][mask].reset_index(drop=True)
    return out

# ══════════════════════════════════════════════════════════════════════════
# INDICADORES (mismo que v7.2)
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
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    return rma(tr, p).values.astype(np.float32)

def rsi(close, p=14):
    n = len(close)
    if n < 2:
        return pd.Series(np.full(n, 50.0))
    d = close.astype(float).diff().values
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p).values
    al = rma(ls, p).values
    rs = ag / np.where(al > 0, al, np.nan)
    out = 100 - 100 / (1 + rs)
    out[~np.isfinite(out)] = 100.0
    return pd.Series(out)

def macd_hist(close, f=12, sl=26, sig=9):
    s = close.astype(float)
    m = s.ewm(span=f, adjust=False).mean() - s.ewm(span=sl, adjust=False).mean()
    return m - m.ewm(span=sig, adjust=False).mean()

def adx(df, p=14):
    n = len(df)
    if n < 2:
        return np.full(n, np.nan, dtype=np.float32)
    h = df["high"].astype(float).values
    l = df["low"].astype(float).values
    c = df["close"].astype(float).values
    up = np.diff(h, prepend=h[0])
    dn = -np.diff(l, prepend=l[0])
    pdm = np.where((up > dn) & (up > 0), up, 0.0)
    mdm = np.where((dn > up) & (dn > 0), dn, 0.0)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h - l, np.abs(h - pc), np.abs(l - pc)])
    tr[0] = h[0] - l[0]
    a = rma(tr, p).values
    pdi = 100 * rma(pdm, p).values / np.where(a > 0, a, np.nan)
    mdi = 100 * rma(mdm, p).values / np.where(a > 0, a, np.nan)
    dx = 100 * np.abs(pdi - mdi) / np.where((pdi + mdi) > 0, pdi + mdi, np.nan)
    return rma(dx, p).values.astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
# MTF (mismo que v7.2)
# ══════════════════════════════════════════════════════════════════════════
def resample_ohlc(df_1m, minutes):
    if minutes <= 1:
        return df_1m.copy()
    d = df_1m.set_index("timestamp").copy()
    agg = d.resample(f"{minutes}min", closed="left", label="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna().reset_index()
    return agg

def compute_mtf_trend(df_1m, tf_minutes, span=20, slope_lookback=3):
    n = len(df_1m)
    try:
        df_tf = resample_ohlc(df_1m, tf_minutes)
        if len(df_tf) < span + slope_lookback + 2:
            return np.zeros(n, dtype=np.int8)
        e = df_tf["close"].ewm(span=span, adjust=False).mean()
        slope = e.diff(slope_lookback) / df_tf["close"].replace(0, np.nan)
        ts_1m = df_1m["timestamp"].values
        ts_tf = df_tf["timestamp"].values
        signal_tf = np.where(slope.values > 0.0001, 1,
                              np.where(slope.values < -0.0001, -1, 0)).astype(np.int8)
        idx = np.searchsorted(ts_tf, ts_1m, side="right") - 1
        idx = np.clip(idx, 0, len(signal_tf) - 1)
        return signal_tf[idx]
    except Exception:
        return np.zeros(n, dtype=np.int8)

# ══════════════════════════════════════════════════════════════════════════
# FEATURES (mismo que v7.2)
# ══════════════════════════════════════════════════════════════════════════
def compute_features(df):
    n = len(df)
    if n < 60:
        z = np.full(n, 50.0, dtype=np.float32)
        return ({k: z.copy() for k in ["momentum", "trend", "volume",
                                        "weakness", "structure"]},
                {"volatility": z.copy(), "liquidity": z.copy()},
                {"atr": np.zeros(n, dtype=np.float32)})
    d = df.copy().reset_index(drop=True)
    a = pd.Series(atr(d, 14))
    e9 = d["close"].ewm(span=9, adjust=False).mean()
    e21 = d["close"].ewm(span=21, adjust=False).mean()
    e50 = d["close"].ewm(span=50, adjust=False).mean()
    r = rsi(d["close"], 14)
    mh = macd_hist(d["close"])
    roc5 = d["close"].pct_change(5)
    roc15 = d["close"].pct_change(15)
    roc30 = d["close"].pct_change(30)
    rh = d["high"].rolling(50).max()
    rl = d["low"].rolling(50).min()
    dh = (d["close"] - rh) / rh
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
    be_mask = (d["close"] < e21).astype(float)
    sr = (sb + bv + be_mask) / 3.0
    ap = a.rolling(500, min_periods=100).rank(pct=True)
    vr = (ap - 0.5) * 2.0
    dv = (d["close"] * d["volume"]).rolling(20).mean()
    dvn = dv / dv.rolling(500, min_periods=100).median().replace(0, np.nan)
    ill = (1 - dvn.clip(0, 2) / 2).fillna(0.5)
    mom = (-roc5 * 30 - roc15 * 15 - roc30 * 5
           - (mh / a.replace(0, np.nan)) * 20 + (50 - r) / 50 * 0.5)
    tr = (-(e9 - e21) / a.replace(0, np.nan)
          - (d["close"] - e50) / a.replace(0, np.nan) * 0.5 + ker * 2)
    wk = dh * 20 + lh + ll
    sc = {"momentum": _to_score(mom).values.astype(np.float32),
          "trend": _to_score(tr).values.astype(np.float32),
          "volume": _to_score(ns.fillna(0)).values.astype(np.float32),
          "weakness": _to_score(wk).values.astype(np.float32),
          "structure": _to_score(sr).values.astype(np.float32)}
    gt = {"volatility": (50 + 50 * _safe_tanh(vr * 2)).fillna(50.0).values.astype(np.float32),
          "liquidity": (50 + 50 * _safe_tanh((ill - 0.5) * 4)).fillna(50.0).values.astype(np.float32)}
    return sc, gt, {"atr": a.values.astype(np.float32)}

def compute_regimes(df):
    n = len(df)
    z = np.zeros(n, dtype=np.int8)
    if n < 2:
        return {rk: z.copy() for rk in REGIMES}
    d = df.copy()
    a = atr(d, 14)
    ax = adx(d, 14)
    apct = pd.Series(a).rolling(500, min_periods=100).rank(pct=True)
    avel = pd.Series(a) / pd.Series(a).rolling(50, min_periods=20).mean() - 1
    return {
        "trend": (ax > 25).astype(np.int8),
        "range": (ax < 20).astype(np.int8),
        "vol_high": (apct > 0.67).fillna(False).astype(np.int8).values,
        "vol_low": (apct < 0.33).fillna(False).astype(np.int8).values,
        "expansion": (avel > 0.15).fillna(False).astype(np.int8).values,
        "compression": (avel < -0.15).fillna(False).astype(np.int8).values,
    }

# ══════════════════════════════════════════════════════════════════════════
# MATRICES (mismo que v7.2)
# ══════════════════════════════════════════════════════════════════════════
def build_own(sc_comps, weights):
    syms = sorted(sc_comps.keys())
    bars = len(sc_comps[syms[0]]["momentum"])
    own = np.zeros((len(syms), bars), dtype=np.float32)
    for k, w in weights.items():
        own += w * np.stack([sc_comps[s][k] for s in syms])
    return syms, own

def build_gates(gt_comps):
    syms = sorted(gt_comps.keys())
    return {"volatility": np.stack([gt_comps[s]["volatility"] for s in syms]),
            "liquidity": np.stack([gt_comps[s]["liquidity"] for s in syms])}

def compute_pairwise(close, own, w60=60, w15=15):
    n, bars = close.shape
    r60 = np.zeros_like(close, dtype=np.float32)
    r15 = np.zeros_like(close, dtype=np.float32)
    if bars > w60:
        r60[:, w60:] = close[:, w60:] / np.where(close[:, :-w60] > 0, close[:, :-w60], 1.0) - 1
    if bars > w15:
        r15[:, w15:] = close[:, w15:] / np.where(close[:, :-w15] > 0, close[:, :-w15], 1.0) - 1
    s1 = -(r60[:, None, :] - r60[None, :, :])
    s2 = -(r15[:, None, :] - r15[None, :, :])
    s3 = (own[:, None, :] - own[None, :, :]) / 100.0
    pw = (100 * _safe_tanh((0.4 * s1 + 0.3 * s2 + 0.3 * s3) * 5)).astype(np.float32)
    idx = np.arange(n); pw[idx, idx, :] = 0.0
    mask = ~np.eye(n, dtype=bool)
    cross = np.zeros((n, bars), dtype=np.float32)
    for a in range(n):
        cross[a] = pw[a, mask[a]].mean(axis=0)
    return pw, ((cross + 100) / 2).astype(np.float32)

def compute_global(own, cross, wo=0.4, wc=0.4, k=0.09):
    n, bars = own.shape
    base = wo * own + wc * cross
    sb = np.sort(base, axis=0)
    t1 = sb[-1]
    t2 = sb[-2] if n >= 2 else t1
    ti = np.argmax(base, axis=0)
    mo = np.tile(t1[None, :], (n, 1))
    mo[ti, np.arange(bars)] = t2
    sep = 50 + 50 * _safe_tanh((base - mo) * k)
    return (0.4 * own + 0.4 * cross + 0.2 * sep).astype(np.float32)

def _glob_for(arr, cfg):
    _, own = build_own(arr["sc_comps"], cfg["score_weights"])
    _, cross = compute_pairwise(arr["close"], own)
    gw = cfg["global_weights"]
    return compute_global(own, cross, gw["own"], gw["cross"], cfg["k_sep"])

# ══════════════════════════════════════════════════════════════════════════
# PREPARACIÓN
# ══════════════════════════════════════════════════════════════════════════
def build_store(data):
    store = {}
    for s in data:
        sc, gt, raw = compute_features(data[s])
        reg = compute_regimes(data[s])
        adx_s = adx(data[s], 14)
        mtf_5 = compute_mtf_trend(data[s], 5)
        mtf_15 = compute_mtf_trend(data[s], 15)
        mtf_60 = compute_mtf_trend(data[s], 60)
        store[s] = {
            "sc": sc, "gt": gt, "raw": raw, "reg": reg,
            "close": data[s]["close"].values.astype(np.float32),
            "high": data[s]["high"].values.astype(np.float32),
            "low": data[s]["low"].values.astype(np.float32),
            "open": data[s]["open"].values.astype(np.float32),
            "ts": (data[s]["timestamp"].astype("int64") // 1_000_000).values,
            "adx": np.asarray(adx_s, dtype=np.float32),
            "mtf_5": mtf_5, "mtf_15": mtf_15, "mtf_60": mtf_60,
        }
    return store

def prepare_from_store(store, syms):
    syms = sorted(syms)
    sc = {s: store[s]["sc"] for s in syms}
    gt = {s: store[s]["gt"] for s in syms}
    close = np.stack([store[s]["close"] for s in syms])
    high = np.stack([store[s]["high"] for s in syms])
    low = np.stack([store[s]["low"] for s in syms])
    open_ = np.stack([store[s]["open"] for s in syms])
    atr_ = np.stack([store[s]["raw"]["atr"] for s in syms]).astype(np.float32)
    ts = store[syms[0]]["ts"]
    arr = {
        "syms": syms, "sc_comps": sc, "gt_comps": gt,
        "close": close, "high": high, "low": low, "open": open_,
        "atr": atr_, "ts": ts, "n_bars": close.shape[1],
        "warmup": WARMUP_BARS, "gates": build_gates(gt),
        "regimes": {rk: np.stack([store[s]["reg"][rk] for s in syms]) for rk in REGIMES},
        "cost_bps": total_cost_bps(), "intra_bar": "conservative",
    }
    if all("adx" in store[s] for s in syms):
        arr["adx"] = np.stack([store[s]["adx"] for s in syms]).astype(np.float32)
    for tf in ["mtf_5", "mtf_15", "mtf_60"]:
        if all(tf in store[s] for s in syms):
            arr[tf] = np.stack([store[s][tf] for s in syms]).astype(np.int8)
    return arr

def auto_split(n_bars):
    warmup = WARMUP_BARS
    usable = n_bars - warmup - 60
    if usable < 1500:
        return None
    return {"warmup": warmup,
            "train_end": warmup + int(usable * 0.60),
            "val_end": warmup + int(usable * 0.80),
            "test_end": n_bars - 60}

# ══════════════════════════════════════════════════════════════════════════
# SCORE TIME SERIES (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def compute_score_time_series(glob):
    """
    Aplica indicadores sobre el score como si fuera una serie temporal.
    glob: (n_syms, n_bars) matriz de score global.
    Devuelve dict: indicators[name] = array (n_syms, n_bars)
    """
    n_syms, n_bars = glob.shape
    ind = {}
    # SMAs
    for k in [2, 4, 6, 8, 10, 12, 14]:
        ind[f"sma{k}"] = pd.DataFrame(glob).T.rolling(k, min_periods=1).mean().T.values.astype(np.float32)
    # EMAs
    for k in [2, 4, 6, 8, 10, 12, 14]:
        ind[f"ema{k}"] = pd.DataFrame(glob).T.ewm(span=k, adjust=False).mean().T.values.astype(np.float32)
    # Slope, curvature, ROC
    ind["slope_3"] = pd.DataFrame(glob).T.diff(3).T.values.astype(np.float32)
    ind["slope_5"] = pd.DataFrame(glob).T.diff(5).T.values.astype(np.float32)
    ind["curvature"] = pd.DataFrame(ind["slope_3"]).T.diff(3).T.values.astype(np.float32)
    ind["roc_5"] = (pd.DataFrame(glob).T.diff(5) / pd.DataFrame(glob).T.shift(5).replace(0, np.nan)).T.values.astype(np.float32)
    # Crosses (last bar cross)
    ind["cross_up_sma2_sma4"] = ((ind["sma2"] > ind["sma4"]) &
                                  (np.roll(ind["sma2"], 1, axis=1) <= np.roll(ind["sma4"], 1, axis=1))).astype(np.float32)
    ind["cross_dn_sma2_sma4"] = ((ind["sma2"] < ind["sma4"]) &
                                  (np.roll(ind["sma2"], 1, axis=1) >= np.roll(ind["sma4"], 1, axis=1))).astype(np.float32)
    ind["cross_up_ema2_ema6"] = ((ind["ema2"] > ind["ema6"]) &
                                  (np.roll(ind["ema2"], 1, axis=1) <= np.roll(ind["ema6"], 1, axis=1))).astype(np.float32)
    ind["cross_dn_ema2_ema6"] = ((ind["ema2"] < ind["ema6"]) &
                                  (np.roll(ind["ema2"], 1, axis=1) >= np.roll(ind["ema6"], 1, axis=1))).astype(np.float32)
    # Persistence = how many consecutive bars score > 60
    above = (glob > 60).astype(int)
    persistence = np.zeros_like(glob)
    for t in range(1, n_bars):
        persistence[:, t] = np.where(above[:, t] == 1, persistence[:, t-1] + 1, 0)
    ind["persistence"] = persistence.astype(np.float32)
    # Volatility of score
    ind["score_std_20"] = pd.DataFrame(glob).T.rolling(20, min_periods=5).std().T.values.astype(np.float32)
    return ind

# ══════════════════════════════════════════════════════════════════════════
# SIMULACIÓN (mismo que v7.2 + captura score indicators)
# ══════════════════════════════════════════════════════════════════════════
def simulate(glob, arr, cfg, gates_cfg, bar_start, bar_end,
             entry_execution="close", entry_rank=1, mtf_filter=None,
             score_ind=None, capture_score_ind=False):
    n_a, n_b = glob.shape
    th = cfg["threshold"]; mm = cfg["margin_min"]; et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]; tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]; trail = cfg.get("trail", "none")
    hz = cfg["horizon"]
    cost = cfg["cost_bps"] / 10000.0
    ib = cfg.get("intra_bar", "conservative")
    mw = cfg.get("max_wait", MAX_WAIT_BARS)

    close = arr["close"]; high = arr["high"]; low = arr["low"]; open_ = arr["open"]
    atr_ = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regimes = arr.get("regimes")
    adx_arr = arr.get("adx")
    G = 100.0 - glob if dir_ == "long" else glob

    rank_idx = max(0, entry_rank - 1)
    trades, signals_log = [], []
    pend = None; pos = None; signal_id = 0

    for i in range(bar_start, bar_end):
        if pos is not None and i < pos["T2"]:
            continue

        if pos is not None:
            si = pos["si"]; e = pos["entry"]; ea = pos["atr"]
            hi = high[si, i]; lo = low[si, i]
            fav = (e - lo) / e if dir_ == "short" else (hi - e) / e
            adv = (hi - e) / e if dir_ == "short" else (e - lo) / e
            if fav > pos["mfe"]:
                pos["mfe"] = fav; pos["mfe_bar"] = i
            if adv > pos["mae"]:
                pos["mae"] = adv; pos["mae_bar"] = i
            for th_pct in THRESHOLDS_PCT:
                if th_pct not in pos["threshold_hits"] and fav * 100 >= th_pct:
                    pos["threshold_hits"][th_pct] = i

            be = pos["be"]
            if be_m > 0 and be is None:
                if dir_ == "short" and (e - lo) >= be_m * ea:
                    be = e; pos["be_bar"] = i
                elif dir_ == "long" and (hi - e) >= be_m * ea:
                    be = e; pos["be_bar"] = i
            cs = pos["sl"]
            if be is not None:
                cs = min(cs, be) if dir_ == "short" else max(cs, be)
            tl = pos["trail"]
            if trail != "none" and (trail == "immediate" or be is not None):
                if dir_ == "short":
                    nt = lo + sl_m * ea
                    tl = nt if tl is None else min(tl, nt)
                else:
                    nt = hi - sl_m * ea
                    tl = nt if tl is None else max(tl, nt)
                if pos["trail_bar"] is None:
                    pos["trail_bar"] = i
            if tl is not None:
                cs = min(cs, tl) if dir_ == "short" else max(cs, tl)
            pos["be"] = be; pos["trail"] = tl

            ep, rn = None, None
            if ib == "conservative":
                if dir_ == "short":
                    if hi >= cs:
                        ep = cs
                        rn = "TRAIL" if (tl is not None and cs < pos["sl"]) else (
                            "BE" if (be is not None and abs(cs - e) < 1e-12) else "SL")
                    elif lo <= pos["tp"]:
                        ep = pos["tp"]; rn = "TP"
                else:
                    if lo <= cs:
                        ep = cs
                        rn = "TRAIL" if (tl is not None and cs > pos["sl"]) else (
                            "BE" if (be is not None and abs(cs - e) < 1e-12) else "SL")
                    elif hi >= pos["tp"]:
                        ep = pos["tp"]; rn = "TP"
            else:
                if dir_ == "short":
                    if lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif hi >= cs: ep = cs; rn = "SL"
                else:
                    if hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
                    elif lo <= cs: ep = cs; rn = "SL"

            if ep is None and (i - pos["T2"]) >= hz:
                ep = close[si, i]; rn = "TIME"

            if ep is not None:
                gr = (e - ep) / e if dir_ == "short" else (ep - e) / e
                net = gr - cost
                cls = "WIN" if net > cost * 0.5 else ("BE" if abs(gr) <= cost else "LOSS")
                mfe = pos["mfe"]
                capture_pct = (max(0.0, gr) / mfe * 100.0) if mfe > 0 else 0.0
                efficiency_pct = (gr / mfe * 100.0) if mfe > 0 else 0.0
                left_escape = mfe - max(0.0, gr)
                trade = {
                    "sym": syms[si], "si": si, "dir": dir_,
                    "rank_used": entry_rank,
                    "T0": int(ts[pos["T0"]]),
                    "T1": int(ts[pos["T1"]]) if pos["T1"] is not None else int(ts[pos["T2"]]),
                    "T2": int(ts[pos["T2"]]), "exit": int(ts[i]),
                    "T0_bar": pos["T0"], "T1_bar": pos["T1"],
                    "T2_bar": pos["T2"], "exit_bar": i,
                    "bars": i - pos["T2"],
                    "bars_signal_to_entry": pos["T2"] - pos["T0"],
                    "entry": float(e), "exit_px": float(ep),
                    "sl": float(pos["sl"]), "tp": float(pos["tp"]),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "regime": pos["regime"],
                    "mfe": float(pos["mfe"]), "mae": float(pos["mae"]),
                    "mfe_pct": float(pos["mfe"] * 100), "mae_pct": float(pos["mae"] * 100),
                    "mfe_before_mae": (pos["mfe_bar"] is not None and pos["mae_bar"] is not None
                                       and pos["mfe_bar"] < pos["mae_bar"]),
                    "time_to_mfe": (pos["mfe_bar"] - pos["T2"]) if pos["mfe_bar"] is not None else None,
                    "time_to_mae": (pos["mae_bar"] - pos["T2"]) if pos["mae_bar"] is not None else None,
                    "be_bar": pos["be_bar"], "trail_bar": pos["trail_bar"],
                    "bars_to_be": (pos["be_bar"] - pos["T2"]) if pos["be_bar"] is not None else None,
                    "bars_to_trail": (pos["trail_bar"] - pos["T2"]) if pos["trail_bar"] is not None else None,
                    "capture_pct": float(capture_pct),
                    "efficiency_pct": float(efficiency_pct),
                    "left_escape": float(left_escape),
                    "threshold_hits": pos["threshold_hits"],
                    "signal_id": pos["signal_id"],
                    "adx_entry": float(adx_arr[si, pos["T2"]])
                                 if adx_arr is not None and np.isfinite(adx_arr[si, pos["T2"]])
                                 else float("nan"),
                }
                # Score indicators at entry
                if capture_score_ind and score_ind is not None:
                    t2 = pos["T2"]
                    for k in ["sma2", "sma4", "sma6", "sma8", "sma10", "sma12", "sma14",
                              "ema2", "ema4", "ema6", "ema8", "ema10", "ema12", "ema14",
                              "slope_3", "slope_5", "curvature", "roc_5",
                              "cross_up_sma2_sma4", "cross_dn_sma2_sma4",
                              "cross_up_ema2_ema6", "cross_dn_ema2_ema6",
                              "persistence", "score_std_20"]:
                        if k in score_ind:
                            try:
                                trade[f"score_{k}"] = float(score_ind[k][si, t2])
                            except Exception:
                                trade[f"score_{k}"] = None
                trades.append(trade)
                pos = None
            continue

        if pend is not None:
            si = pend["si"]; T0 = pend["T0"]
            sc = G[:, i]
            if not np.any(np.isfinite(sc)):
                signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                    "T0_bar": T0, "resolution_bar": i,
                                    "bars_valid": i - T0, "outcome": "no_finite",
                                    "sym": syms[si]})
                pend = None
                continue
            srt = np.argsort(-sc)
            if len(srt) <= rank_idx:
                pend = None; continue
            ti = int(srt[rank_idx]); ts_ = float(sc[ti])
            if i - T0 > mw:
                signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                    "T0_bar": T0, "resolution_bar": i,
                                    "bars_valid": i - T0, "outcome": "timeout",
                                    "sym": syms[si]})
                pend = None
                continue
            if pend["T1"] is None:
                si2 = int(srt[min(rank_idx + 1, len(srt) - 1)])
                mg_ = ts_ - float(sc[si2])
                if ti == si and mg_ >= mm:
                    pend["T1"] = i; pend["margin"] = mg_
            ent = False
            if et == "immediate":
                ent = pend["T1"] is not None
            elif et == "confirm":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th:
                        ent = True
                    else:
                        signals_log.append({"id": pend["id"], "T0": int(ts[T0]),
                                            "T0_bar": T0, "resolution_bar": i,
                                            "bars_valid": i - T0,
                                            "outcome": "lost_confirm", "sym": syms[si]})
                        pend = None
                        continue
            elif et == "breakout":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th - 5:
                        if dir_ == "short":
                            ent = close[si, i] < low[si, T0:i].min()
                        else:
                            ent = close[si, i] > high[si, T0:i].max()
            if ent and mtf_filter is not None:
                tf_arr = arr.get(mtf_filter)
                if tf_arr is not None:
                    tf_sig = tf_arr[si, i]
                    aligned = (dir_ == "short" and tf_sig == -1) or \
                              (dir_ == "long" and tf_sig == 1)
                    if not aligned:
                        pend = None; continue
            if ent:
                if gates is not None:
                    gv = gates["volatility"][si, i]
                    gl = gates["liquidity"][si, i]
                    if gv < gates_cfg["vol_min"] or gl < gates_cfg["liq_min"]:
                        pend = None; continue
                if entry_execution == "next_open":
                    entry_bar = i + 1
                    if entry_bar >= n_b:
                        pend = None; continue
                    e = float(open_[si, entry_bar]); T2 = entry_bar
                else:
                    e = float(close[si, i]); T2 = i
                ea = atr_[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e + sl_m * ea)
                        tp_p = float(e - tp_m * ea)
                    else:
                        sl_p = float(e - sl_m * ea)
                        tp_p = float(e + tp_m * ea)
                    rmask = {}
                    if regimes is not None:
                        for rk in REGIMES:
                            rmask[rk] = int(regimes[rk][si, T2])
                    pos = {
                        "si": si, "T0": T0, "T1": pend["T1"], "T2": T2,
                        "entry": float(e), "atr": float(ea),
                        "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
                        "mfe": 0.0, "mae": 0.0, "mfe_bar": None, "mae_bar": None,
                        "be_bar": None, "trail_bar": None, "threshold_hits": {},
                        "score": float(sc[si]), "margin": float(pend["margin"]),
                        "regime": rmask, "signal_id": pend["id"],
                    }
                    pend = None
            continue

        sc = G[:, i]
        if not np.any(np.isfinite(sc)):
            continue
        srt = np.argsort(-sc)
        if len(srt) <= rank_idx:
            continue
        ti = int(srt[rank_idx]); ts_ = float(sc[ti])
        if ts_ < th:
            continue
        si2 = int(srt[min(rank_idx + 1, len(srt) - 1)])
        mg_now = ts_ - float(sc[si2])
        if mg_now >= mm:
            pend = {"T0": i, "T1": i, "si": ti, "margin": mg_now,
                    "id": signal_id, "T0_ts": int(ts[i])}
        else:
            pend = {"T0": i, "T1": None, "si": ti, "margin": None,
                    "id": signal_id, "T0_ts": int(ts[i])}
        signal_id += 1

    if pend is not None:
        signals_log.append({"id": pend["id"], "T0": int(ts[pend["T0"]]),
                            "T0_bar": pend["T0"], "resolution_bar": bar_end,
                            "bars_valid": bar_end - pend["T0"],
                            "outcome": "open_at_end", "sym": syms[pend["si"]]})
    return trades, signals_log

# ══════════════════════════════════════════════════════════════════════════
# MÉTRICAS (mismo que v7.2)
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {"N": 0, "WR_all": 0.0, "WR_ex_BE": 0.0, "PF": 0.0, "PF_inf": False,
             "Exp_bps": 0.0, "DD": 0.0, "Stab": 0.0, "Bars": 0.0, "GP": 0.0,
             "GL": 0.0, "BE_rate": 0.0, "BE_protect": 0, "BE_winner": 0,
             "BE_loss": 0, "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0,
             "Recovery": 0.0, "avg_win_bps": 0.0, "avg_loss_bps": 0.0,
             "max_win_bps": 0.0, "max_loss_bps": 0.0}
    if not trades:
        return empty
    pnl = np.array([t["net"] for t in trades])
    cls = np.array([t["cls"] for t in trades])
    wins = (cls == "WIN") | (cls == "TRAIL_PROFIT")
    losses = cls == "LOSS"
    be = cls == "BE"
    n = len(pnl)
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr_all = 100.0 * wins.sum() / n
    wr_ex = 100.0 * wins.sum() / max(1, wins.sum() + losses.sum())
    eq = (1 + pnl).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min()) * 100 if len(eq) else 0.0
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
    downside = rets[rets < 0]
    sortino = (float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
               if len(downside) > 1 else 0.0)
    calmar = float((eq[-1] - 1) / abs(dd / 100) + 1e-9) if dd != 0 else 0.0
    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    de = df.groupby("day")["net"].mean()
    stab = float((de > 0).mean()) if len(de) else 0.0
    be_protect = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] > 0))
    be_winner = int(sum(1 for t in trades if t["cls"] == "BE" and
                        -0.0001 < t["gross"] <= 0))
    be_loss = int(sum(1 for t in trades if t["cls"] == "BE" and t["gross"] <= -0.0001))
    wins_pnl = pnl[pnl > 0]; losses_pnl = pnl[pnl < 0]
    return {
        "N": n, "WR_all": round(float(wr_all), 1),
        "WR_ex_BE": round(float(wr_ex), 1),
        "PF": round(float(pf), 4) if np.isfinite(pf) else "inf",
        "PF_inf": (not np.isfinite(pf)) and gp > 0,
        "Exp_bps": round(float(100 * pnl.mean()), 3),
        "DD": round(dd, 2), "Stab": round(stab, 3),
        "Bars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "GP": round(gp, 6), "GL": round(gl, 6),
        "BE_rate": round(float(100 * be.mean()), 1),
        "BE_protect": be_protect, "BE_winner": be_winner, "BE_loss": be_loss,
        "Sharpe": round(sharpe, 2), "Sortino": round(sortino, 2),
        "Calmar": round(calmar, 2), "Recovery": round(calmar, 2),
        "avg_win_bps": round(float(wins_pnl.mean()) * 10000, 2) if len(wins_pnl) else 0.0,
        "avg_loss_bps": round(float(losses_pnl.mean()) * 10000, 2) if len(losses_pnl) else 0.0,
        "max_win_bps": round(float(pnl.max()) * 10000, 2),
        "max_loss_bps": round(float(pnl.min()) * 10000, 2),
    }

def capital_preservation_metrics(trades, near_be_bps=5.0):
    if not trades:
        return {"Capital_Protected": 0, "Neutralized_Ops": 0,
                "Neutral_Win_Rate": 0, "Risk_Neutral_Rate": 0,
                "Capital_Preservation_Ratio": 0, "Survival_Rate": 0,
                "Protected_Leverage_Score": 0, "Break_Even_Success_Rate": 0,
                "Trade_Salvage_Rate": 0, "Safe_Exit_Rate": 0}
    net_bps = np.array([t["net"] for t in trades]) * 10000
    near_be = np.abs(net_bps) <= near_be_bps
    neutral_or_win = net_bps >= 0
    losses = net_bps < 0
    rnr = neutral_or_win.sum() / max(1, losses.sum())
    eq = np.cumsum(net_bps) / 10000.0
    eq_max = float(np.max(eq)) if len(eq) else 0.0
    eq_min = float(np.min(eq)) if len(eq) else 0.0
    cpr = (eq_max - eq_min) if (eq_max - eq_min) > 0 else 0.0
    sl_bps = np.array([abs(t["entry"] - t["sl"]) / t["entry"] * 10000
                       for t in trades if t["entry"] > 0])
    survival = np.mean([n_bps > -0.5 * s_bps
                        for n_bps, s_bps in zip(net_bps[:len(sl_bps)], sl_bps)]) * 100 \
               if len(sl_bps) > 0 else 0.0
    winners = net_bps[net_bps >= 0]
    pls = float(np.mean([1 - abs(x) / 100 for x in winners])) if len(winners) else 0.0
    be_activated = [t for t in trades if t.get("be_bar") is not None]
    be_success = float(len(be_activated) / len(trades) * 100) if trades else 0.0
    salvaged = [t for t in trades if -0.0005 <= t["net"] <= 0.0005]
    salvage_rate = float(len(salvaged) / len(trades) * 100) if trades else 0.0
    safe_exit = float((net_bps >= 0).mean() * 100)
    return {
        "Capital_Protected": round(float(near_be.mean() * 100), 1),
        "Neutralized_Ops": int(near_be.sum()),
        "Neutral_Win_Rate": round(float(neutral_or_win.mean() * 100), 1),
        "Risk_Neutral_Rate": round(float(rnr), 3),
        "Capital_Preservation_Ratio": round(cpr, 4),
        "Survival_Rate": round(float(survival), 1),
        "Protected_Leverage_Score": round(pls, 3),
        "Break_Even_Success_Rate": round(be_success, 1),
        "Trade_Salvage_Rate": round(salvage_rate, 1),
        "Safe_Exit_Rate": round(safe_exit, 1),
    }

def stability_index(trades):
    if not trades:
        return 0.0
    m = metrics(trades)
    pf = 5.0 if m["PF"] == "inf" else float(m["PF"])
    pf_score = float(np.clip((pf - 1) / 2, 0, 1))
    wr_score = m["WR_all"] / 100.0
    exp_score = float(np.clip(m["Exp_bps"] / 10.0, 0, 1)) if m["Exp_bps"] > 0 else 0.0
    dd_score = float(np.clip(1 - abs(m["DD"]) / 50.0, 0, 1))
    df = pd.DataFrame(trades)
    df["day"] = pd.to_datetime(df["T2"], unit="ms").dt.floor("D")
    daily = df.groupby("day")["net"].sum()
    daily_cons = float((daily > 0).mean()) if len(daily) else 0.0
    df["week"] = pd.to_datetime(df["T2"], unit="ms").dt.to_period("W")
    weekly = df.groupby("week")["net"].sum()
    weekly_cons = float((weekly > 0).mean()) if len(weekly) else 0.0
    n_score = float(np.clip(m["N"] / 50.0, 0, 1))
    return float(0.20 * pf_score + 0.15 * wr_score + 0.20 * exp_score +
                 0.15 * dd_score + 0.10 * daily_cons + 0.10 * weekly_cons +
                 0.10 * n_score)

def extended_metrics(trades, config):
    m = metrics(trades)
    if not trades:
        m.update({"SQN": 0, "Kelly": 0, "Profit_bps": 0, "Loss_bps": 0,
                  "CAGR_pct": 0, "std_duration": 0, "Capture_pct": 0,
                  "Efficiency_pct": 0, "Left_escape_bps": 0,
                  "MFE_bps": 0, "MAE_bps": 0, "stability_index": 0})
        return m
    pnl = np.array([t["net"] for t in trades])
    n = len(pnl); mean = pnl.mean()
    std = pnl.std(ddof=1) if n > 1 else 0.0
    sqn = float(np.sqrt(n) * mean / (std + 1e-9)) if std > 0 else 0.0
    wr = m["WR_ex_BE"] / 100.0
    wins = pnl[pnl > 0]; losses = pnl[pnl < 0]
    avg_win = wins.mean() if len(wins) else 0.0
    avg_loss = -losses.mean() if len(losses) else 0.0
    rr = avg_win / avg_loss if avg_loss > 0 else 0.0
    kelly = wr - (1 - wr) / rr if rr > 0 else 0.0
    profit_bps = float(pnl[pnl > 0].sum() * 10000)
    loss_bps = float(pnl[pnl < 0].sum() * 10000)
    dur = [t["bars"] for t in trades]
    std_dur = float(np.std(dur, ddof=1)) if len(dur) > 1 else 0.0
    t0 = min(t["T2"] for t in trades); t1 = max(t["exit"] for t in trades)
    minutes = max(1.0, (t1 - t0) / 60000.0)
    eq = (1 + pnl).cumprod()
    total_ret = eq[-1] - 1
    cagr = ((1 + total_ret) ** (525600.0 / minutes) - 1) * 100 if total_ret > -1 else 0.0
    cap = float(np.mean([t["capture_pct"] for t in trades]))
    eff = float(np.mean([t["efficiency_pct"] for t in trades]))
    left = float(np.mean([t["left_escape"] for t in trades]) * 10000)
    m.update({
        "SQN": round(sqn, 2), "Kelly": round(kelly, 3),
        "Profit_bps": round(profit_bps, 1), "Loss_bps": round(loss_bps, 1),
        "CAGR_pct": round(cagr, 2), "std_duration": round(std_dur, 2),
        "Capture_pct": round(cap, 1), "Efficiency_pct": round(eff, 1),
        "Left_escape_bps": round(left, 1),
        "MFE_bps": round(float(np.mean([t["mfe"] for t in trades]) * 10000), 1),
        "MAE_bps": round(float(np.mean([t["mae"] for t in trades]) * 10000), 1),
        "stability_index": round(stability_index(trades), 3),
    })
    return m

# ══════════════════════════════════════════════════════════════════════════
# OPTIMIZACIÓN (grid search + local)
# ══════════════════════════════════════════════════════════════════════════
def sample_cfg(rng, direction="short"):
    cfg = {}
    for k, (lo, hi) in PARAM_RANGES.items():
        if k == "horizon":
            cfg[k] = int(rng.integers(int(lo), int(hi) + 1))
        else:
            cfg[k] = float(rng.uniform(lo, hi))
    for k, opts in CATEG.items():
        cfg[k] = str(rng.choice(opts))
    cfg["direction"] = direction
    cfg["cooldown"] = 0
    sw = rng.dirichlet(np.ones(5))
    cfg["score_weights"] = dict(zip(
        ["momentum", "trend", "volume", "weakness", "structure"], sw.tolist()))
    gw = rng.dirichlet(np.ones(3))
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]),
                             "sep": float(gw[2])}
    cfg["cost_bps"] = total_cost_bps()
    cfg["intra_bar"] = "conservative"
    cfg["max_wait"] = MAX_WAIT_BARS
    return cfg

def evaluate_train_val(arr, cfg, splits):
    try:
        glob = _glob_for(arr, cfg)
        gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
        tr = simulate(glob, arr, cfg, gates_cfg,
                      splits["warmup"], splits["train_end"])[0]
        va = simulate(glob, arr, cfg, gates_cfg,
                      splits["train_end"], splits["val_end"])[0]
        m_tr = metrics(tr); m_va = metrics(va)
        if m_va["N"] < MIN_N_VAL or m_tr["N"] < MIN_N_TRAIN:
            return {"score": -1e9, "m_train": m_tr, "m_valid": m_va}
        exp_t = float(np.tanh(m_va["Exp_bps"] / 5.0))
        pf_v = 5.0 if m_va["PF"] == "inf" else m_va["PF"]
        pf_t = float(np.clip((pf_v - 1.0) * 2, -1, 1))
        dd_t = -min(1.0, abs(m_va["DD"]) / 50.0)
        overfit = max(0.0, (m_tr["Exp_bps"] - m_va["Exp_bps"]) /
                      max(abs(m_tr["Exp_bps"]), 0.1))
        overfit_t = -min(1.0, overfit)
        few_t = -max(0.0, 1 - m_va["N"] / 30.0)
        score = (OBJ_W["expectancy"] * exp_t + OBJ_W["pf_bonus"] * pf_t +
                 OBJ_W["stability"] * m_va["Stab"] +
                 OBJ_W["dd_penalty"] * dd_t +
                 OBJ_W["overfit"] * overfit_t +
                 OBJ_W["fewtrades"] * few_t)
        return {"score": float(score), "m_train": m_tr, "m_valid": m_va}
    except Exception:
        return {"score": -1e9, "m_train": metrics([]), "m_valid": metrics([])}

def grid_search_optimize(arr, splits, rng, direction="short", verbose=True):
    """Grid search coordinate descent."""
    t0 = time.time()
    best = fallback_cfg(direction)
    best_score = evaluate_train_val(arr, best, splits)["score"]
    evals = 1

    if verbose:
        log(f"[GRID][{direction}] Phase 1: random warmup ({N_WARMUP} samples)...")
    for _ in range(N_WARMUP):
        c = sample_cfg(rng, direction)
        s = evaluate_train_val(arr, c, splits)["score"]
        evals += 1
        if s > best_score:
            best = c; best_score = s
    if verbose:
        log(f"[GRID][{direction}] warmup done: best_score={best_score:.4f} (evals={evals})")

    for round_idx in range(N_GRID_ROUNDS):
        if verbose:
            log(f"[GRID][{direction}] Phase 2 round {round_idx+1}/{N_GRID_ROUNDS}: coordinate descent...")
        improved = False
        for param, values in GRID_SEARCH_SPACE.items():
            if param not in best:
                continue
            param_best_v = best[param]
            param_best_s = best_score
            for v in values:
                if v == best[param]:
                    continue
                cand = dict(best)
                cand[param] = v
                s = evaluate_train_val(arr, cand, splits)["score"]
                evals += 1
                if s > param_best_s:
                    param_best_s = s
                    param_best_v = v
            if param_best_s > best_score + 1e-6:
                best = dict(best)
                best[param] = param_best_v
                best_score = param_best_s
                improved = True
                if verbose:
                    log(f"  [GRID][{direction}] improved {param}={param_best_v} → score={best_score:.4f}")
        if not improved:
            break

    if verbose:
        log(f"[GRID][{direction}] Phase 3: local refine ({N_LOCAL} iterations)...")
    for _ in range(N_LOCAL):
        c = dict(best)
        k = rng.choice(list(PARAM_RANGES.keys()))
        lo, hi = PARAM_RANGES[k]
        st = (hi - lo) * 0.08 * rng.normal()
        if k == "horizon":
            c[k] = int(np.clip(c[k] + st, lo, hi))
        else:
            c[k] = float(np.clip(c[k] + st, lo, hi))
        s = evaluate_train_val(arr, c, splits)["score"]
        evals += 1
        if s > best_score:
            best = c; best_score = s

    runtime = time.time() - t0
    if verbose:
        log(f"[GRID][{direction}] DONE: score={best_score:.4f} evals={evals} time={runtime:.1f}s")
    return best, best_score, evals

def wfo_anchored(arr, splits, base_cfg, rng, direction="short"):
    wf_start = splits["val_end"]; wf_end = splits["test_end"]
    span = wf_end - wf_start
    fold_sz = span // N_FOLDS
    out = []
    for f in range(N_FOLDS):
        fs = wf_start + f * fold_sz
        fe = fs + fold_sz if f < N_FOLDS - 1 else wf_end
        warmup = splits["warmup"]
        tr_end = fs - int((fs - warmup) * 0.20)
        sub = {"warmup": warmup, "train_end": tr_end,
               "val_end": fs, "test_end": fs}
        best_s, best_c = -1e9, base_cfg
        for _ in range(N_WFO_SAMPLES):
            c = sample_cfg(rng, direction)
            s = evaluate_train_val(arr, c, sub)["score"]
            if s > best_s:
                best_s, best_c = s, c
        cfg_f = best_c if best_s > 0 else base_cfg
        glob = _glob_for(arr, cfg_f)
        gates_cfg = {"vol_min": cfg_f["gate_vol_min"],
                     "liq_min": cfg_f["gate_liq_min"]}
        te = simulate(glob, arr, cfg_f, gates_cfg, fs, fe)[0]
        out.append({"fold": f + 1, "test": metrics(te),
                    "score": round(float(best_s), 4)})
    return out

# ══════════════════════════════════════════════════════════════════════════
# VALIDACIÓN
# ══════════════════════════════════════════════════════════════════════════
def bootstrap_block(trades, n_iter=N_BOOT):
    if not trades:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    pnl = np.array([t["net"] for t in trades])
    n = len(pnl)
    bs = max(2, int(np.sqrt(n)))
    pfs = []
    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        nb = (n + bs - 1) // bs
        st = rng.integers(0, n - bs + 1, size=nb)
        s = np.concatenate([pnl[i:i + bs] for i in st])[:n]
        gp = s[s > 0].sum() if (s > 0).any() else 0.0
        gl = -s[s < 0].sum() if (s < 0).any() else 0.0
        pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    pfs = np.array(pfs)
    return {"pf_p5": round(float(np.percentile(pfs, 5)), 3),
            "pf_p50": round(float(np.percentile(pfs, 50)), 3),
            "pf_p95": round(float(np.percentile(pfs, 95)), 3),
            "n_iter": n_iter}

def deflated_sharpe(returns, n_trials):
    if len(returns) < 30:
        return 0.0
    mu = returns.mean(); sd = returns.std(ddof=1)
    if not np.isfinite(mu) or not np.isfinite(sd) or sd < 1e-12:
        return 0.0
    sr = mu / sd
    if not np.isfinite(sr) or abs(sr) > 1e6:
        return 0.0
    skew = float(((returns - mu) ** 3).mean() / (sd ** 3 + 1e-9))
    kurt = float(((returns - mu) ** 4).mean() / (sd ** 4 + 1e-9))
    if not np.isfinite(skew) or not np.isfinite(kurt):
        return 0.0
    gamma = 0.5772156649
    e_max = ((1 - gamma) * (np.log(np.log(n_trials)) if n_trials > 2 else 0)
             + gamma * np.log(np.log(max(2, n_trials))))
    e_max = max(0.0, e_max)
    denom_sq = 1 - skew * sr + (kurt - 1) * sr ** 2 / 4
    if not np.isfinite(denom_sq) or denom_sq <= 1e-12:
        return 0.0
    denom = np.sqrt(denom_sq)
    result = (sr - e_max) * np.sqrt(len(returns) - 1) / (denom + 1e-9)
    return float(result) if np.isfinite(result) else 0.0

def permutation_test(arr, cfg, splits, n_iter=N_PERM):
    rng = np.random.default_rng(42)
    glob = _glob_for(arr, cfg)
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    real = simulate(glob, arr, cfg, gates_cfg,
                    splits["val_end"], splits["test_end"])[0]
    rpf = metrics(real)["PF"]
    rpf_num = 999.0 if rpf == "inf" else rpf
    nb = glob.shape[1]; mn = splits["warmup"]
    mx = nb - cfg["horizon"] - 1 - mn
    if mx <= mn:
        return {"real_pf": rpf_num, "p_value": 1.0, "n_iter": 0}
    spfs = []
    for _ in range(n_iter):
        sh = int(rng.integers(mn, mx))
        gs = np.roll(glob, sh, axis=1); gs[:, :sh] = glob[:, :sh]
        t = simulate(gs, arr, cfg, gates_cfg,
                     splits["val_end"], splits["test_end"])[0]
        pf = metrics(t)["PF"]
        spfs.append(999.0 if pf == "inf" else pf)
    spfs = np.array(spfs)
    return {"real_pf": round(float(rpf_num), 3),
            "p50": round(float(np.median(spfs)), 3),
            "p95": round(float(np.percentile(spfs, 95)), 3),
            "p_value": round(float((spfs >= rpf_num).mean()), 4),
            "n_iter": n_iter}

def lookahead_test(data, sym=None):
    sym = sym or sorted(data.keys())[0]
    df = data[sym]
    n = len(df)
    cut = n // 2
    full_sc, full_gt, full_raw = compute_features(df)
    trunc_sc, trunc_gt, trunc_raw = compute_features(df.iloc[:cut].reset_index(drop=True))
    checks = {}
    for k in full_sc:
        checks[f"score_{k}"] = bool(np.isclose(full_sc[k][cut - 1],
                                               trunc_sc[k][-1], atol=1e-4))
    for k in full_gt:
        checks[f"gate_{k}"] = bool(np.isclose(full_gt[k][cut - 1],
                                              trunc_gt[k][-1], atol=1e-4))
    checks["atr"] = bool(np.isclose(full_raw["atr"][cut - 1],
                                    trunc_raw["atr"][-1], atol=1e-4))
    return checks

def audit_leakage(arr, splits, cfg):
    checks = {
        "split_ordered": (splits["warmup"] < splits["train_end"] <
                          splits["val_end"] < splits["test_end"]),
        "train_val_before_test": splits["val_end"] < splits["test_end"],
        "warmup_ok": splits["warmup"] >= WARMUP_BARS,
        "test_size_ok": (splits["test_end"] - splits["val_end"]) >= 500,
        "cfg_no_test_refs": "test" not in str(cfg).lower(),
        "timestamps_unique": len(set(arr["ts"])) == len(arr["ts"]),
    }
    checks["all_pass"] = all(checks.values())
    return checks

# ══════════════════════════════════════════════════════════════════════════
# STUDIES (per-asset, sweeps, etc)
# ══════════════════════════════════════════════════════════════════════════
def per_asset_stats(trades, config):
    syms = sorted(set(t["sym"] for t in trades))
    out = []
    for s in syms:
        ts = [t for t in trades if t["sym"] == s]
        m = extended_metrics(ts, config)
        m["asset"] = s
        out.append(m)
    out.sort(key=lambda x: x.get("Exp_bps", -999), reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out

def tp_sweep_study(arr, base_cfg, splits, glob, gates_cfg):
    tp_values = np.linspace(1.0, 5.0, N_TP_SWEEP)
    out = []
    for tp in tp_values:
        cfg = {**base_cfg, "tp_atr": float(tp)}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        out.append({"tp_atr": round(float(tp), 2), "N": m["N"],
                    "PF": m["PF"], "WR": m["WR_all"], "Exp_bps": m["Exp_bps"]})
    valid = [r for r in out if r["N"] >= 10]
    if valid:
        best = max(valid, key=lambda r: r["Exp_bps"])
        for r in out:
            r["is_best_exp"] = (r is best)
    return out

def sl_sweep_study(arr, base_cfg, splits, glob, gates_cfg):
    sl_values = np.linspace(0.8, 3.0, N_SL_SWEEP)
    out = []
    for sl in sl_values:
        cfg = {**base_cfg, "sl_atr": float(sl)}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        out.append({"sl_atr": round(float(sl), 2), "N": m["N"],
                    "PF": m["PF"], "WR": m["WR_all"], "Exp_bps": m["Exp_bps"]})
    valid = [r for r in out if r["N"] >= 10]
    if valid:
        best = max(valid, key=lambda r: r["Exp_bps"])
        for r in out:
            r["is_best_exp"] = (r is best)
    return out

def be_sweep_study(arr, base_cfg, splits, glob, gates_cfg):
    be_values = np.linspace(0.0, 2.5, N_BE_SWEEP)
    out = []
    for be in be_values:
        cfg = {**base_cfg, "be_atr": float(be)}
        trades = simulate(glob, arr, cfg, gates_cfg,
                          splits["val_end"], splits["test_end"])[0]
        m = metrics(trades)
        out.append({"be_atr": round(float(be), 2), "N": m["N"],
                    "PF": m["PF"], "WR_all": m["WR_all"], "Exp_bps": m["Exp_bps"]})
    return out

def mfe_mae_study(trades):
    if not trades:
        return {}
    mfe = np.array([t["mfe_pct"] for t in trades])
    mae = np.array([t["mae_pct"] for t in trades])
    def stats(arr):
        if len(arr) == 0:
            return {}
        return {"mean": round(float(np.mean(arr)), 3),
                "median": round(float(np.median(arr)), 3),
                "std": round(float(np.std(arr, ddof=1)), 3) if len(arr) > 1 else 0,
                "p25": round(float(np.percentile(arr, 25)), 3),
                "p75": round(float(np.percentile(arr, 75)), 3),
                "p90": round(float(np.percentile(arr, 90)), 3)}
    th_table = []
    for th in THRESHOLDS_PCT:
        hit = mfe >= th
        th_table.append({"threshold_pct": th, "n_hit": int(hit.sum()),
                         "pct": round(float(100 * hit.mean()), 1)})
    return {"global_mfe": stats(mfe), "global_mae": stats(mae),
            "thresholds": th_table}

# ══════════════════════════════════════════════════════════════════════════
# SCORE ANALYSIS (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def analyze_score_indicators(trades):
    """Qué indicador del score mejor predice el resultado."""
    if not trades:
        return {}
    indicators = ["sma2", "sma4", "sma6", "sma8", "sma10", "sma12", "sma14",
                  "ema2", "ema4", "ema6", "ema8", "ema10", "ema12", "ema14",
                  "slope_3", "slope_5", "curvature", "roc_5",
                  "persistence", "score_std_20"]
    pnl = np.array([t["net"] for t in trades]) * 10000
    wins = pnl > 0
    out = {}
    for ind in indicators:
        key = f"score_{ind}"
        vals = np.array([t.get(key, np.nan) for t in trades])
        valid = np.isfinite(vals)
        if valid.sum() < 10:
            out[ind] = {"note": "insufficient", "n_valid": int(valid.sum())}
            continue
        v = vals[valid]; w = wins[valid]; p = pnl[valid]
        # Correlation with net_bps
        try:
            corr = float(np.corrcoef(v, p)[0, 1]) if len(v) > 2 else 0.0
        except Exception:
            corr = 0.0
        # Win rate in top quartile vs bottom quartile
        q75 = np.percentile(v, 75); q25 = np.percentile(v, 25)
        top = p[v >= q75]; bot = p[v <= q25]
        out[ind] = {
            "corr_with_net": round(corr, 4) if np.isfinite(corr) else None,
            "wr_top_quartile": round(float((top > 0).mean() * 100), 1) if len(top) else None,
            "wr_bottom_quartile": round(float((bot > 0).mean() * 100), 1) if len(bot) else None,
            "exp_top_bps": round(float(top.mean()), 2) if len(top) else None,
            "exp_bottom_bps": round(float(bot.mean()), 2) if len(bot) else None,
            "n_valid": int(valid.sum()),
        }
    # Crosses
    for cross_ind in ["cross_up_sma2_sma4", "cross_dn_sma2_sma4",
                      "cross_up_ema2_ema6", "cross_dn_ema2_ema6"]:
        key = f"score_{cross_ind}"
        vals = np.array([t.get(key, np.nan) for t in trades])
        valid = np.isfinite(vals) & (vals == 1)
        if valid.sum() < 5:
            out[cross_ind] = {"note": "insufficient", "n_events": int(valid.sum())}
            continue
        p = pnl[valid]; w = wins[valid]
        out[cross_ind] = {
            "n_events": int(valid.sum()),
            "wr": round(float(w.mean() * 100), 1),
            "exp_bps": round(float(p.mean()), 2),
        }
    # Find best indicator by |corr|
    best_ind = None; best_corr = 0.0
    for ind, data in out.items():
        c = data.get("corr_with_net")
        if c is not None and abs(c) > abs(best_corr):
            best_corr = c; best_ind = ind
    return {"indicators": out, "best_predictor": best_ind,
            "best_corr": round(best_corr, 4)}

# ══════════════════════════════════════════════════════════════════════════
# CROSS-ASSET ANALYSIS (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def analyze_cross_asset(arr, best_cfg, splits, glob, gates_cfg, test_trades):
    """Análisis de dinámica de ranking, rotación, persistencia."""
    syms = arr["syms"]
    n_syms, n_bars = glob.shape
    # Ranking por barra
    ranks = np.argsort(-glob, axis=0)  # (n_syms, n_bars) — index of sym at rank pos
    # Leader changes
    leaders = ranks[0, :]  # array of leader symbol index per bar
    leader_changes = int(np.sum(leaders[1:] != leaders[:-1]))
    # Persistence: mean duration of leadership
    durations = []
    cur_leader = leaders[0]; cur_dur = 1
    for t in range(1, n_bars):
        if leaders[t] == cur_leader:
            cur_dur += 1
        else:
            durations.append(cur_dur)
            cur_leader = leaders[t]; cur_dur = 1
    durations.append(cur_dur)
    mean_persistence = float(np.mean(durations)) if durations else 0
    # Per-symbol leader frequency
    leader_freq = {}
    for s_idx, s in enumerate(syms):
        freq = float((leaders == s_idx).mean() * 100)
        leader_freq[s] = round(freq, 2)
    # Separation statistics at test period
    test_start = splits["val_end"]
    test_end = splits["test_end"]
    top1_sep = glob[ranks[0, test_start:test_end], np.arange(test_start, test_end)] - \
               glob[ranks[1, test_start:test_end], np.arange(test_start, test_end)]
    # Rotation
    top5_changes = int(np.sum(np.any(ranks[:5, 1:test_end] != ranks[:5, :test_end-1], axis=0)))
    return {
        "leader_changes_total": leader_changes,
        "leader_changes_pct": round(leader_changes / max(1, n_bars-1) * 100, 2),
        "mean_persistence_bars": round(mean_persistence, 1),
        "top5_changes": top5_changes,
        "leader_freq_pct": leader_freq,
        "top1_top2_separation": {
            "mean": round(float(top1_sep.mean()), 2),
            "median": round(float(np.median(top1_sep)), 2),
            "p25": round(float(np.percentile(top1_sep, 25)), 2),
            "p75": round(float(np.percentile(top1_sep, 75)), 2),
        },
    }

# ══════════════════════════════════════════════════════════════════════════
# RANKING OPTIMIZER (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def optimize_ranking_function(arr, best_cfg, splits, glob, gates_cfg):
    """
    Prueba 5 fórmulas de ranking y elige la mejor.
    Fórmulas:
      1. score_only: rank by score
      2. score_margin: 0.7*score + 0.3*margin
      3. score_margin_slope: 0.6*score + 0.2*margin + 0.2*slope
      4. score_margin_slope_persist: 0.5*score + 0.2*margin + 0.15*slope + 0.15*persist
      5. score_only_norm: score/100 (baseline)
    """
    score_ind = compute_score_time_series(glob)
    # Compute margin per bar (top1 - top2)
    sb = np.sort(glob, axis=0)
    margin = sb[-1] - sb[-2] if glob.shape[0] >= 2 else np.zeros(glob.shape[1])
    margin_2d = np.tile(margin[None, :], (glob.shape[0], 1))
    # Slope indicator
    slope = score_ind["slope_3"]
    persist = score_ind["persistence"]
    # Normalize helpers
    def norm(x):
        x = np.asarray(x, dtype=np.float32)
        p99 = np.percentile(np.abs(x[np.isfinite(x)]), 99) if np.any(np.isfinite(x)) else 1.0
        return np.clip(x / max(p99, 1e-6), -1, 1)
    ranking_formulas = {
        "score_only": glob / 100.0,
        "score_margin": 0.7 * (glob / 100.0) + 0.3 * norm(margin_2d),
        "score_margin_slope": 0.6 * (glob / 100.0) + 0.2 * norm(margin_2d) + 0.2 * norm(slope),
        "score_margin_slope_persist": (0.5 * (glob / 100.0) + 0.2 * norm(margin_2d) +
                                        0.15 * norm(slope) + 0.15 * norm(persist)),
    }
    results = {}
    for name, G in ranking_formulas.items():
        # Test: take top-1 per bar, simulate
        trades, _ = simulate(G, arr, best_cfg, gates_cfg,
                             splits["val_end"], splits["test_end"])
        m = metrics(trades)
        results[name] = {
            "N": m["N"], "PF": m["PF"], "WR": m["WR_all"],
            "Exp_bps": m["Exp_bps"], "DD": m["DD"],
        }
    # Best by Exp_bps
    valid = {k: v for k, v in results.items() if v["N"] >= 5}
    if valid:
        best_formula = max(valid.items(), key=lambda kv: kv[1]["Exp_bps"])
        return {"formulas": results, "best_formula": best_formula[0],
                "best_exp_bps": best_formula[1]["Exp_bps"]}
    return {"formulas": results, "best_formula": None, "best_exp_bps": None}

# ══════════════════════════════════════════════════════════════════════════
# LONG / SHORT LABS (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def run_dedicated_lab(arr, splits, direction, rng, verbose=True):
    """Corre optimización + test + estudios para una dirección específica."""
    if verbose:
        head(f"LAB {direction.upper()}")
    best_cfg, best_score, evals = grid_search_optimize(arr, splits, rng,
                                                        direction=direction,
                                                        verbose=verbose)
    glob = _glob_for(arr, best_cfg)
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                 "liq_min": best_cfg["gate_liq_min"]}
    score_ind = compute_score_time_series(glob)
    trades, log_ = simulate(glob, arr, best_cfg, gates_cfg,
                            splits["val_end"], splits["test_end"],
                            score_ind=score_ind, capture_score_ind=True)
    m = extended_metrics(trades, SIM_CONFIG)
    m["stability_index"] = round(stability_index(trades), 3)
    # Score analysis at signals
    score_analysis = analyze_score_indicators(trades)
    # Cross asset
    cross = analyze_cross_asset(arr, best_cfg, splits, glob, gates_cfg, trades)
    # Validación
    wf = wfo_anchored(arr, splits, best_cfg, rng, direction=direction)
    perm = permutation_test(arr, best_cfg, splits)
    boot = bootstrap_block(trades)
    rets = np.array([t["net"] for t in trades]) if trades else np.array([])
    dsr = deflated_sharpe(rets, evals) if len(rets) > 0 else 0.0
    return {
        "direction": direction,
        "best_cfg": best_cfg,
        "best_score": round(float(best_score), 4),
        "evals": evals,
        "metrics": m,
        "trades": trades,
        "trades_count": len(trades),
        "score_analysis": score_analysis,
        "cross_asset": cross,
        "validation": {"wf": wf, "perm": perm, "boot": boot, "dsr": round(dsr, 4)},
        "capital_preservation": capital_preservation_metrics(trades),
    }

def compare_long_short(long_lab, short_lab):
    """Comparación estructural entre LONG y SHORT."""
    lm = long_lab["metrics"]; sm = short_lab["metrics"]
    diff = {}
    for k in ["N", "PF", "WR_all", "WR_ex_BE", "Exp_bps", "DD", "Stab",
              "Sharpe", "Sortino", "Calmar", "SQN", "Kelly"]:
        lv = lm.get(k, 0); sv = sm.get(k, 0)
        # Handle 'inf' PF
        if k == "PF":
            lv_n = 5.0 if lv == "inf" else lv
            sv_n = 5.0 if sv == "inf" else sv
        else:
            lv_n = lv if isinstance(lv, (int, float)) else 0
            sv_n = sv if isinstance(sv, (int, float)) else 0
        diff[k] = round(float(lv_n - sv_n), 2) if isinstance(lv_n, (int, float)) and isinstance(sv_n, (int, float)) else None
    structural = []
    if lm["N"] > sm["N"] * 1.5:
        structural.append(f"LONG generates {lm['N']/max(1,sm['N']):.1f}x more signals")
    elif sm["N"] > lm["N"] * 1.5:
        structural.append(f"SHORT generates {sm['N']/max(1,lm['N']):.1f}x more signals")
    if isinstance(lm["Exp_bps"], (int, float)) and isinstance(sm["Exp_bps"], (int, float)):
        if lm["Exp_bps"] > sm["Exp_bps"]:
            structural.append(f"LONG expectancy ({lm['Exp_bps']:+.2f}) > SHORT ({sm['Exp_bps']:+.2f})")
        elif sm["Exp_bps"] > lm["Exp_bps"]:
            structural.append(f"SHORT expectancy ({sm['Exp_bps']:+.2f}) > LONG ({lm['Exp_bps']:+.2f})")
    return {
        "long_metrics": lm, "short_metrics": sm,
        "differences": diff,
        "structural_findings": structural,
        "long_cfg": long_lab["best_cfg"],
        "short_cfg": short_lab["best_cfg"],
        "long_score_analysis": long_lab["score_analysis"],
        "short_score_analysis": short_lab["score_analysis"],
    }

# ══════════════════════════════════════════════════════════════════════════
# PHILOSOPHICAL ANALYSIS (NUEVO v8)
# ══════════════════════════════════════════════════════════════════════════
def generate_philosophical_analysis(long_lab, short_lab):
    """Análisis filosófico-formal del sistema. Estático + basado en labs."""
    lm = long_lab["metrics"]; sm = short_lab["metrics"]
    # Determine structural asymmetry
    long_n = lm["N"]; short_n = sm["N"]
    long_exp = lm["Exp_bps"] if isinstance(lm["Exp_bps"], (int, float)) else 0
    short_exp = sm["Exp_bps"] if isinstance(sm["Exp_bps"], (int, float)) else 0

    return {
        "introduction": (
            "El Short Hunter NO es un silogismo categórico clásico. "
            "Es un sistema de inferencia probabilística con lógica difusa "
            "y teoría de decisión. La analogía con Barbara, Celarent, etc. "
            "es pedagógica pero formalmente engañosa."
        ),
        "formal_logic_layers": {
            "propositional": {
                "variables": ["P=score>τ", "Q=margin>μ", "R=gate_vol",
                              "S=gate_liq", "T=direction_match"],
                "rule": "(P ∧ Q ∧ R ∧ S ∧ T) → ENTER",
                "type": "Modus Ponens (local)",
            },
            "predicate": {
                "formula": "∀x (Asset(x) ∧ HighScore(x) ∧ HighMargin(x) ∧ ValidGates(x)) → ShouldTrade(x)",
                "instance": "Asset(BTC) ∧ HighScore(BTC) ∧ ... → ShouldTrade(BTC)",
                "type": "Barbara-analog BUT probabilistic premises",
            },
            "bayesian": {
                "formula": "P(move_favorable | features) = P(features | move_favorable) · P(move_favorable) / P(features)",
                "interpretation": "score ≈ posterior probability estimate",
                "type": "Inferencia bayesiana",
            },
            "fuzzy": {
                "formula": "μ_short(score) ∈ [0,1]; signal = defuzzify(μ_score, μ_margin, μ_gates)",
                "interpretation": "score is continuous, not bivalent",
                "type": "Lógica difusa (Zadeh)",
            },
            "modal": {
                "formula": "◇(price_down | features); □(short_gana | high_score, high_margin, valid_gates)",
                "interpretation": "conclusion is about possible futures, not certain facts",
                "type": "Lógica modal epistémica",
            },
            "decision_theory": {
                "formula": "E[U(short)] = P(win|features)·R_win - P(lose|features)·R_lose; argmax E[U]",
                "interpretation": "final structure is expected utility maximization",
                "type": "Teoría de decisión (Savage)",
            },
        },
        "syllogism_comparison": {
            "barbara_AAA_1": "ANALOG ONLY - premises are probabilistic not categorical",
            "celarent_EAE_1": "NO - no categorical universal negation",
            "darii_AII_1": "NO - no pure particular affirmative",
            "ferio_EIO_1": "NO",
            "cesare_EAE_2": "NO",
            "camestres_AEE_2": "NO",
            "modus_ponens": "YES - local level (condition → action)",
            "modus_tollens": "YES - diagnostic (failure → elimination)",
            "hypothetical_syllogism": "YES - chain: features → score → global → signal",
            "disjunctive": "NO - no exclusive disjunction",
            "reductio_ad_absurdum": "NO - system applies, not proves",
        },
        "why_not_classical_syllogism": [
            "Premises are probabilistic, not categorical",
            "Conclusion is about expected value, not certainty",
            "No bivalence - score is continuous [0,100]",
            "Context-dependent: regime, hour, cost_bps",
            "Confidence quantified by empirical N (DSR, permutation, bootstrap)",
            "The 'middle term' (high score) is a gradient, not a class",
            "No ontological 'must' - only epistemic 'probable'",
        ],
        "long_short_logical_asymmetry": {
            "score_inversion": (
                "LONG uses (100 - score) as effective score. "
                "The global score is inverted for LONG direction."
            ),
            "feature_design": (
                "Original features (momentum, trend, weakness) were built "
                "to detect bearish breakdowns. LONG requires inversion."
            ),
            "mathematical_symmetry": (
                "The system is mathematically symmetric: SHORT uses G=glob, "
                "LONG uses G=100-glob. Both are equivalent in form."
            ),
            "data_asymmetry": (
                "Market data is asymmetric: positive drift, gap behavior, "
                "volatility clustering differ between directions."
            ),
            "empirical_findings_v8": {
                "long_signals": long_n,
                "short_signals": short_n,
                "long_exp_bps": round(long_exp, 2),
                "short_exp_bps": round(short_exp, 2),
                "long_stronger": long_exp > short_exp if isinstance(long_exp, (int, float)) and isinstance(short_exp, (int, float)) else None,
            },
            "conclusion": (
                "If LONG and SHORT have statistically different performance, "
                "the system is asymmetrically calibrated. This is EVIDENCE "
                "that features were designed for one direction (SHORT) and "
                "the other direction (LONG) uses inverted signals that may "
                "not preserve the same statistical structure."
            ),
        },
        "economic_interpretation": (
            "The score is an estimator of expected return conditional on "
            "features. Score high = market expects favorable move (in the "
            "direction specified by 'direction' param). Margin is a confidence "
            "measure (top-1 vs top-2 separation). Gates are operational "
            "admissibility conditions (volatility, liquidity). Ranking is "
            "argmax of expected utility over alternatives subject to constraints. "
            "This is a PROBABILISTIC EXPERT SYSTEM over a feature space."
        ),
        "mathematical_interpretation": (
            "F: R^k → [0,100] (score as function of k features) "
            "G: R^(n×T) → R^(n×T) (global score with cross-asset interaction) "
            "Decision: argmax_i G_i,t subject to constraints "
            "Optimization: find params θ maximizing E[U] subject to validation "
            "Validation: WFO (anchored), Bootstrap, Permutation, DSR"
        ),
        "philosophical_conclusion": (
            "The Short Hunter is NOT a classical syllogism. It is a "
            "hybrid inference system combining:\n"
            "  (1) Bayesian inference (probability over futures)\n"
            "  (2) Fuzzy logic (continuous membership functions)\n"
            "  (3) Modal logic (possible futures, epistemic certainty)\n"
            "  (4) Decision theory (argmax expected utility)\n"
            "  (5) Sequential decision (timing + direction + sizing)\n"
            "The classical syllogism (Barbara, Celarent) is a pedagogical "
            "analogy but formally misleading: certainty is replaced by "
            "probability; bivalence by gradience; closed context by dynamic "
            "ensemble. The correct formal framework is: probabilistic "
            "inference under uncertainty with fuzzy set operations and "
            "expected utility maximization."
        ),
        "the_implicit_syllogism": {
            "major_premise": (
                "If an asset presents score S, margin M, and valid gates G, "
                "then its expected probability of favorable movement is "
                "f(S, M, G) [learned empirically]."
            ),
            "minor_premise": (
                "Asset X at time t presents score S, margin M, and valid gates G."
            ),
            "conclusion": (
                "Take position in X if f(S, M, G) > threshold_económico."
            ),
            "formal_type": (
                "Conditional Modus Ponens with continuous premises and "
                "probabilistic conclusion - NOT Barbara."
            ),
        },
    }

# ══════════════════════════════════════════════════════════════════════════
# PRINT FUNCTIONS (NUEVO v8 - TODO VISIBLE EN CONSOLA)
# ══════════════════════════════════════════════════════════════════════════
def print_per_asset_table(per_asset):
    print("\n  ═══════ PER-ASSET STATS ═══════")
    if not per_asset:
        print("    (no trades)")
        return
    print(f"  {'#':>2}  {'ASSET':7s} {'N':>4} {'WR%':>6} {'PF':>8} "
          f"{'Exp_bps':>9} {'DD%':>7} {'MFE':>7} {'MAE':>7}")
    print("  " + "-" * 70)
    for r in per_asset:
        pf_s = "inf" if r.get("PF") == "inf" else f"{r.get('PF', 0):.2f}"
        print(f"  {r.get('rank', 0):>2}  {r.get('asset', '?'):7s} "
              f"{r.get('N', 0):>4} {r.get('WR_all', 0):>6.1f} "
              f"{pf_s:>8} {r.get('Exp_bps', 0):>+9.2f} "
              f"{r.get('DD', 0):>7.2f} {r.get('MFE_bps', 0):>7.1f} "
              f"{r.get('MAE_bps', 0):>7.1f}")

def print_score_analysis(score_analysis, direction):
    print(f"\n  ═══════ SCORE TIME-SERIES ANALYSIS ({direction.upper()}) ═══════")
    if not score_analysis:
        print("    (no data)")
        return
    print(f"  Best predictor: {score_analysis.get('best_predictor', '?')} "
          f"(corr={score_analysis.get('best_corr', 0):+.4f})")
    indicators = score_analysis.get("indicators", {})
    # Sort by |corr|
    rows = [(k, v) for k, v in indicators.items()
            if isinstance(v, dict) and v.get("corr_with_net") is not None]
    rows.sort(key=lambda kv: abs(kv[1].get("corr_with_net", 0)), reverse=True)
    print(f"  {'indicator':22s} {'corr':>8} {'wr_top%':>8} {'wr_bot%':>8} {'exp_top':>9} {'exp_bot':>9}")
    print("  " + "-" * 70)
    for k, v in rows[:10]:
        print(f"  {k:22s} {v['corr_with_net']:>+8.4f} "
              f"{v.get('wr_top_quartile', 0) or 0:>8.1f} "
              f"{v.get('wr_bottom_quartile', 0) or 0:>8.1f} "
              f"{v.get('exp_top_bps', 0) or 0:>+9.2f} "
              f"{v.get('exp_bottom_bps', 0) or 0:>+9.2f}")
    # Crosses
    print("\n  CROSS EVENTS:")
    for k in ["cross_up_sma2_sma4", "cross_dn_sma2_sma4",
              "cross_up_ema2_ema6", "cross_dn_ema2_ema6"]:
        v = indicators.get(k)
        if isinstance(v, dict) and "n_events" in v:
            print(f"    {k:25s} n={v['n_events']:>3} "
                  f"WR={v.get('wr', 0):.1f}% Exp={v.get('exp_bps', 0):+.2f}bps")

def print_cross_asset(cross, direction):
    print(f"\n  ═══════ CROSS-ASSET DYNAMICS ({direction.upper()}) ═══════")
    if not cross:
        print("    (no data)")
        return
    print(f"  Leader changes: {cross.get('leader_changes_total', 0)} "
          f"({cross.get('leader_changes_pct', 0):.2f}% of bars)")
    print(f"  Mean persistence: {cross.get('mean_persistence_bars', 0)} bars")
    print(f"  Top-5 changes: {cross.get('top5_changes', 0)}")
    sep = cross.get("top1_top2_separation", {})
    print(f"  Top1-Top2 separation: mean={sep.get('mean', 0):.2f} "
          f"median={sep.get('median', 0):.2f} "
          f"p25={sep.get('p25', 0):.2f} p75={sep.get('p75', 0):.2f}")
    print("  Leader frequency (% of bars as #1):")
    for s, f in sorted(cross.get("leader_freq_pct", {}).items(),
                       key=lambda kv: -kv[1]):
        print(f"    {s:7s}: {f:>6.2f}%")

def print_ranking_optimizer(opt):
    print("\n  ═══════ RANKING FUNCTION OPTIMIZER ═══════")
    if not opt or not opt.get("formulas"):
        print("    (no data)")
        return
    print(f"  {'formula':35s} {'N':>4} {'PF':>7} {'WR%':>7} {'Exp_bps':>9}")
    print("  " + "-" * 70)
    for name, v in opt["formulas"].items():
        pf_s = "inf" if v.get("PF") == "inf" else f"{v.get('PF', 0):.2f}"
        print(f"  {name:35s} {v.get('N', 0):>4} {pf_s:>7} "
              f"{v.get('WR', 0):>7.1f} {v.get('Exp_bps', 0):>+9.2f}")
    print(f"  BEST: {opt.get('best_formula', '?')} "
          f"(Exp={opt.get('best_exp_bps', 0):+.2f}bps)")

def print_long_short_comparison(cmp):
    print("\n  ═══════ LONG vs SHORT COMPARISON ═══════")
    if not cmp:
        print("    (no data)")
        return
    lm = cmp.get("long_metrics", {})
    sm = cmp.get("short_metrics", {})
    print(f"  {'metric':15s} {'LONG':>12} {'SHORT':>12} {'diff':>12}")
    print("  " + "-" * 55)
    for k in ["N", "WR_all", "PF", "Exp_bps", "DD", "Stab"]:
        lv = lm.get(k); sv = sm.get(k)
        lv_s = "inf" if lv == "inf" else (f"{lv:.2f}" if isinstance(lv, (int, float)) else str(lv))
        sv_s = "inf" if sv == "inf" else (f"{sv:.2f}" if isinstance(sv, (int, float)) else str(sv))
        d = cmp.get("differences", {}).get(k)
        d_s = f"{d:+.2f}" if isinstance(d, (int, float)) else "-"
        print(f"  {k:15s} {lv_s:>12} {sv_s:>12} {d_s:>12}")
    print("\n  STRUCTURAL FINDINGS:")
    for f in cmp.get("structural_findings", []):
        print(f"    • {f}")

def print_philosophy(phil):
    print("\n  ═══════ PHILOSOPHICAL/LOGICAL ANALYSIS ═══════")
    if not phil:
        print("    (no data)")
        return
    print(f"  {phil.get('introduction', '')}")
    print("\n  FORMAL LOGIC LAYERS:")
    for layer, data in phil.get("formal_logic_layers", {}).items():
        print(f"    [{layer}] {data.get('type', '')}")
        if "formula" in data:
            print(f"      {data['formula']}")
    print("\n  SYLLOGISM COMPARISON:")
    for syll, verdict in phil.get("syllogism_comparison", {}).items():
        print(f"    {syll:22s}: {verdict}")
    print("\n  WHY NOT CLASSICAL SYLLOGISM:")
    for r in phil.get("why_not_classical_syllogism", []):
        print(f"    • {r}")
    print("\n  LONG vs SHORT LOGICAL ASYMMETRY:")
    asym = phil.get("long_short_logical_asymmetry", {})
    for k, v in asym.items():
        if k == "empirical_findings_v8":
            print(f"    {k}: long_N={v.get('long_signals')} short_N={v.get('short_signals')} "
                  f"long_exp={v.get('long_exp_bps')} short_exp={v.get('short_exp_bps')}")
        elif isinstance(v, str):
            print(f"    {k}: {v}")
    print(f"\n  IMPLICIT SYLLOGISM:")
    syll = phil.get("the_implicit_syllogism", {})
    print(f"    Major: {syll.get('major_premise', '')}")
    print(f"    Minor: {syll.get('minor_premise', '')}")
    print(f"    Conclusion: {syll.get('conclusion', '')}")
    print(f"    Type: {syll.get('formal_type', '')}")

# ══════════════════════════════════════════════════════════════════════════
# CSV GENERATOR
# ══════════════════════════════════════════════════════════════════════════
def generate_csvs_from_report(R):
    csvs = {}
    if R.get("per_asset"):
        csvs["per_asset.csv"] = pd.DataFrame(R["per_asset"])
    if R.get("feature_importance"):
        csvs["feature_importance.csv"] = pd.DataFrame(R["feature_importance"])
    if R.get("tp_sweep"):
        csvs["tp_sweep.csv"] = pd.DataFrame(R["tp_sweep"])
    if R.get("sl_sweep"):
        csvs["sl_sweep.csv"] = pd.DataFrame(R["sl_sweep"])
    if R.get("be_sweep"):
        csvs["be_sweep.csv"] = pd.DataFrame(R["be_sweep"])
    # LONG/SHORT trades
    for lab in ["long_lab", "short_lab"]:
        data = R.get(lab)
        if data and data.get("trades"):
            trades_df = pd.DataFrame(data["trades"])
            # Keep only important cols
            keep = [c for c in trades_df.columns if c in
                    ["sym", "dir", "T0", "T2", "exit", "entry", "exit_px",
                     "net", "cls", "reason", "score", "margin", "bars",
                     "mfe_pct", "mae_pct", "adx_entry"] or c.startswith("score_")]
            csvs[f"{lab}_trades.csv"] = trades_df[keep[:30]]
    # Score analysis
    if R.get("long_lab", {}).get("score_analysis", {}).get("indicators"):
        rows = [{"indicator": k, **v}
                for k, v in R["long_lab"]["score_analysis"]["indicators"].items()
                if isinstance(v, dict)]
        csvs["score_indicators_long.csv"] = pd.DataFrame(rows)
    if R.get("short_lab", {}).get("score_analysis", {}).get("indicators"):
        rows = [{"indicator": k, **v}
                for k, v in R["short_lab"]["score_analysis"]["indicators"].items()
                if isinstance(v, dict)]
        csvs["score_indicators_short.csv"] = pd.DataFrame(rows)
    # Cross-asset
    if R.get("long_lab", {}).get("cross_asset"):
        c = R["long_lab"]["cross_asset"]
        csvs["cross_asset_long.csv"] = pd.DataFrame(
            [{"symbol": s, "leader_freq_pct": f}
             for s, f in c.get("leader_freq_pct", {}).items()])
    if R.get("short_lab", {}).get("cross_asset"):
        c = R["short_lab"]["cross_asset"]
        csvs["cross_asset_short.csv"] = pd.DataFrame(
            [{"symbol": s, "leader_freq_pct": f}
             for s, f in c.get("leader_freq_pct", {}).items()])
    # Ranking optimizer
    if R.get("ranking_optimizer", {}).get("formulas"):
        rows = [{"formula": k, **v}
                for k, v in R["ranking_optimizer"]["formulas"].items()]
        csvs["ranking_optimizer.csv"] = pd.DataFrame(rows)
    # LONG/SHORT comparison
    if R.get("long_short_comparison"):
        cmp = R["long_short_comparison"]
        rows = []
        for k in ["N", "WR_all", "PF", "Exp_bps", "DD"]:
            rows.append({
                "metric": k,
                "long": cmp.get("long_metrics", {}).get(k),
                "short": cmp.get("short_metrics", {}).get(k),
                "diff": cmp.get("differences", {}).get(k),
            })
        csvs["long_short_comparison.csv"] = pd.DataFrame(rows)
    return csvs

def write_philosophy_txt(phil, path):
    """Escribe el análisis filosófico como TXT."""
    lines = ["=" * 78, "ANALISIS FILOSOFICO-FORMAL DEL SHORT HUNTER", "=" * 78, ""]
    if not phil:
        lines.append("(sin datos)")
    else:
        lines.append(phil.get("introduction", ""))
        lines.append("")
        lines.append("─── FORMAL LOGIC LAYERS ───")
        for layer, data in phil.get("formal_logic_layers", {}).items():
            lines.append(f"\n[{layer.upper()}] - {data.get('type', '')}")
            if "formula" in data:
                lines.append(f"  Formula: {data['formula']}")
            if "rule" in data:
                lines.append(f"  Rule: {data['rule']}")
            if "interpretation" in data:
                lines.append(f"  Interpretation: {data['interpretation']}")
        lines.append("\n─── SYLLOGISM COMPARISON ───")
        for syll, verdict in phil.get("syllogism_comparison", {}).items():
            lines.append(f"  {syll:25s}: {verdict}")
        lines.append("\n─── WHY NOT CLASSICAL SYLLOGISM ───")
        for r in phil.get("why_not_classical_syllogism", []):
            lines.append(f"  • {r}")
        lines.append("\n─── LONG vs SHORT LOGICAL ASYMMETRY ───")
        asym = phil.get("long_short_logical_asymmetry", {})
        for k, v in asym.items():
            if isinstance(v, str):
                lines.append(f"\n  {k.upper()}:")
                lines.append(f"    {v}")
        lines.append("\n─── ECONOMIC INTERPRETATION ───")
        lines.append(f"  {phil.get('economic_interpretation', '')}")
        lines.append("\n─── MATHEMATICAL INTERPRETATION ───")
        lines.append(f"  {phil.get('mathematical_interpretation', '')}")
        lines.append("\n─── PHILOSOPHICAL CONCLUSION ───")
        lines.append(f"  {phil.get('philosophical_conclusion', '')}")
        lines.append("\n─── THE IMPLICIT SYLLOGISM ───")
        syll = phil.get("the_implicit_syllogism", {})
        lines.append(f"  Major premise: {syll.get('major_premise', '')}")
        lines.append(f"  Minor premise: {syll.get('minor_premise', '')}")
        lines.append(f"  Conclusion:    {syll.get('conclusion', '')}")
        lines.append(f"  Formal type:   {syll.get('formal_type', '')}")
    lines.append("")
    lines.append("=" * 78)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ══════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════
def _parameter_sensitivity(arr, best_cfg, splits):
    base = evaluate_train_val(arr, best_cfg, splits)["score"]
    out = []
    for k, (lo, hi) in PARAM_RANGES.items():
        for sign in [1, -1]:
            c = dict(best_cfg)
            delta = (hi - lo) * 0.1 * sign
            if k == "horizon":
                c[k] = int(np.clip(c[k] + delta, lo, hi))
            else:
                c[k] = float(np.clip(c[k] + delta, lo, hi))
            s = evaluate_train_val(arr, c, splits)["score"]
            out.append({"param": k, "delta_pct": 10 * sign,
                        "score": round(s, 4),
                        "score_drop": round(base - s, 4)})
    agg = {}
    for r in out:
        agg.setdefault(r["param"], []).append(r["score_drop"])
    ranking = sorted([{"param": k, "max_drop": max(v)}
                      for k, v in agg.items()],
                     key=lambda x: x["max_drop"], reverse=True)
    return {"details": out, "ranking": ranking}

def _feature_importance(arr, best_cfg, splits):
    base = evaluate_train_val(arr, best_cfg, splits)["score"]
    out = []
    for comp in best_cfg["score_weights"]:
        w = dict(best_cfg["score_weights"]); w[comp] = 0.0
        s = sum(w.values())
        if s > 0:
            w = {k: v / s for k, v in w.items()}
        c = {**best_cfg, "score_weights": w}
        sc = evaluate_train_val(arr, c, splits)["score"]
        out.append({"feature": comp, "drop": round(base - sc, 4)})
    out.sort(key=lambda x: x["drop"], reverse=True)
    for i, r in enumerate(out):
        r["rank"] = i + 1
    return out

def _asset_quality(store, syms_all, best_cfg, splits, ps, pe):
    arr_full = prepare_from_store(store, syms_all)
    glob_full = _glob_for(arr_full, best_cfg)
    gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                 "liq_min": best_cfg["gate_liq_min"]}
    full_trades = simulate(glob_full, arr_full, best_cfg, gates_cfg, ps, pe)[0]
    m_full = metrics(full_trades)
    rows = []
    for s in syms_all:
        subset = [x for x in syms_all if x != s]
        arr_sub = prepare_from_store(store, subset)
        glob_sub = _glob_for(arr_sub, best_cfg)
        trades_sub = simulate(glob_sub, arr_sub, best_cfg, gates_cfg, ps, pe)[0]
        m_sub = metrics(trades_sub)
        rows.append({"removed": s, "full_Exp_bps": m_full["Exp_bps"],
                     "sub_Exp_bps": m_sub["Exp_bps"],
                     "delta_Exp_bps": round(m_sub["Exp_bps"] - m_full["Exp_bps"], 2)})
    for r in rows:
        if r["delta_Exp_bps"] > 0.5: r["class"] = "weakening"
        elif r["delta_Exp_bps"] < -0.5: r["class"] = "strengthening"
        else: r["class"] = "neutral"
    return {"full": m_full, "rows": rows}

def high_leverage_survival(trades, leverages=(5, 10, 20, 30, 40, 50)):
    if not trades:
        return {"leverages": []}
    net = np.array([t["net"] for t in trades])
    sl_frac = np.array([abs(t["entry"] - t["sl"]) / t["entry"]
                        if t["entry"] > 0 else 0 for t in trades])
    results = []
    for lev in leverages:
        capital = SIM_CONFIG["initial_capital"]
        eq = [capital]; ruined = False
        for i, (x, sf) in enumerate(zip(net, sl_frac)):
            if sf <= 0: continue
            size = min(capital * SIM_CONFIG["risk_per_trade"] / sf, capital * lev)
            capital += size * x
            eq.append(capital)
            if capital < SIM_CONFIG["initial_capital"] * 0.05:
                ruined = True; break
        results.append({"leverage": lev,
                        "final_equity": round(capital, 2),
                        "ruined": ruined})
    return {"leverages": results}

def mtf_analysis(arr, base_cfg, splits, glob, gates_cfg):
    base_trades = simulate(glob, arr, base_cfg, gates_cfg,
                           splits["val_end"], splits["test_end"])[0]
    base_m = metrics(base_trades)
    out = {"baseline": {"N": base_m["N"], "PF": base_m["PF"],
                         "Exp_bps": base_m["Exp_bps"]}, "with_mtf": {}}
    for tf in ["mtf_5", "mtf_15", "mtf_60"]:
        if tf not in arr: continue
        trades = simulate(glob, arr, base_cfg, gates_cfg,
                          splits["val_end"], splits["test_end"],
                          mtf_filter=tf)[0]
        m = metrics(trades)
        out["with_mtf"][tf] = {"N": m["N"], "PF": m["PF"],
                                "Exp_bps": m["Exp_bps"]}
    base_exp = base_m["Exp_bps"]
    improvements = [(tf, m["Exp_bps"] - base_exp)
                    for tf, m in out["with_mtf"].items()
                    if m["Exp_bps"] > base_exp * 1.05 and m["N"] >= base_m["N"] * 0.5]
    if improvements:
        best_tf = max(improvements, key=lambda x: x[1])
        out["verdict"] = f"MTF_{best_tf[0]}_mejora ({best_tf[1]:+.2f} bps)"
        out["recommended_tf"] = best_tf[0]
    else:
        out["verdict"] = "MTF_no_mejora"
        out["recommended_tf"] = None
    return out

def multi_asset_test(arr, base_cfg, splits, glob, gates_cfg):
    out = {}
    for rank in [1, 2, 3, 5]:
        trades = simulate(glob, arr, base_cfg, gates_cfg,
                          splits["val_end"], splits["test_end"],
                          entry_rank=rank)[0]
        m = metrics(trades)
        out[f"top_{rank}"] = {"N": m["N"], "PF": m["PF"],
                               "WR": m["WR_all"], "Exp_bps": m["Exp_bps"]}
    e1 = out["top_1"]["Exp_bps"]; e2 = out["top_2"]["Exp_bps"]
    if e1 > e2 * 1.1:
        out["verdict"] = "top1_superior_a_2"
    else:
        out["verdict"] = "ranking_no_efectivo"
    return out

def generate_scanner_recommendations(R):
    rec = {
        "features_keep": [], "features_drop": [],
        "parameters_optimal": {}, "assets_keep": [], "assets_drop": [],
        "diagnostic_suggestion": "unknown",
        "long_short_preference": "unknown",
        "ranking_formula": "unknown",
    }
    for f in (R.get("feature_importance") or []):
        if isinstance(f, dict) and f.get("drop", 0) > 0.01:
            rec["features_keep"].append(f.get("feature", "?"))
        elif isinstance(f, dict):
            rec["features_drop"].append(f.get("feature", "?"))
    # Best config: pick whichever of long/short has better Exp
    long_cfg = R.get("long_lab", {}).get("best_cfg") or {}
    short_cfg = R.get("short_lab", {}).get("best_cfg") or {}
    long_exp = R.get("long_lab", {}).get("metrics", {}).get("Exp_bps", 0)
    short_exp = R.get("short_lab", {}).get("metrics", {}).get("Exp_bps", 0)
    if isinstance(long_exp, (int, float)) and isinstance(short_exp, (int, float)):
        if long_exp > short_exp:
            rec["long_short_preference"] = f"LONG ({long_exp:+.2f}bps > {short_exp:+.2f}bps)"
            rec["parameters_optimal"] = long_cfg
        else:
            rec["long_short_preference"] = f"SHORT ({short_exp:+.2f}bps > {long_exp:+.2f}bps)"
            rec["parameters_optimal"] = short_cfg
    # Ranking formula
    ranking_opt = R.get("ranking_optimizer", {})
    rec["ranking_formula"] = ranking_opt.get("best_formula", "unknown")
    # Diagnostic
    m = R.get("long_lab", {}).get("metrics", {})
    pf = m.get("PF", 0); n = m.get("N", 0); wr = m.get("WR_all", 0)
    if n == 0:
        rec["diagnostic_suggestion"] = "no_trades_generated"
    elif isinstance(pf, (int, float)) and pf < 0.3 and wr < 5:
        rec["diagnostic_suggestion"] = "signal_consistently_wrong_check_direction"
    elif isinstance(pf, (int, float)) and pf < 1.0:
        rec["diagnostic_suggestion"] = "weak_signal_needs_more_data"
    elif isinstance(pf, (int, float)) and pf >= 1.0:
        rec["diagnostic_suggestion"] = "signal_viable"
    else:
        rec["diagnostic_suggestion"] = "unclear"
    return rec

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("Self-test (v8.0)...")
    np.random.seed(42)
    t0 = pd.Timestamp("2026-12-09 20:00:00")
    dfs = {}
    for sym, seed in [("BTC", 1), ("ETH", 2), ("SOL", 3), ("XRP", 4)]:
        rng = np.random.default_rng(seed)
        base = 100 + np.cumsum(rng.standard_normal(600) * 0.3)
        dfs[sym] = pd.DataFrame({
            "timestamp": pd.date_range(t0, periods=600, freq="1min"),
            "open": base + rng.standard_normal(600) * 0.05,
            "high": base + np.abs(rng.standard_normal(600) * 0.5),
            "low": base - np.abs(rng.standard_normal(600) * 0.5),
            "close": base,
            "volume": np.abs(rng.standard_normal(600) * 1000) + 500,
        })
    store = build_store(dfs)
    arr = prepare_from_store(store, dfs.keys())
    assert "adx" in arr and "mtf_5" in arr
    cfg = sample_cfg(np.random.default_rng(42), "short")
    glob = _glob_for(arr, cfg)
    # Score time series
    ind = compute_score_time_series(glob)
    assert "sma2" in ind and "ema14" in ind and "slope_3" in ind
    assert "persistence" in ind
    # Simulate with score indicators
    trades, log_ = simulate(glob, arr, cfg, {"vol_min": 0.5, "liq_min": 0.3},
                            WARMUP_BARS, arr["n_bars"],
                            score_ind=ind, capture_score_ind=True)
    if trades:
        assert "score_sma2" in trades[0]
        _ = analyze_score_indicators(trades)
        _ = capital_preservation_metrics(trades)
    # Cross asset
    splits = auto_split(arr["n_bars"]) or {"warmup": 200, "train_end": 400,
                                            "val_end": 500, "test_end": 600}
    _ = analyze_cross_asset(arr, cfg, splits, glob,
                             {"vol_min": 0.5, "liq_min": 0.3}, trades)
    # Philosophy
    phil = generate_philosophical_analysis(
        {"metrics": {"N": 10, "Exp_bps": 1.5}},
        {"metrics": {"N": 15, "Exp_bps": 2.5}})
    assert "introduction" in phil
    assert "formal_logic_layers" in phil
    assert "syllogism_comparison" in phil
    print(f"  ✓ score_ind: {len(ind)} indicators")
    print(f"  ✓ trades={len(trades)}")
    print(f"  ✓ philosophy: {len(phil)} sections")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    if "--test" in sys.argv:
        self_test()
        return

    # Parse flags
    days_override = None
    if "--days" in sys.argv:
        try:
            days_override = int(sys.argv[sys.argv.index("--days") + 1])
        except Exception:
            pass
    if "--quick" in sys.argv:
        globals()["QUICK"] = True
        globals()["N_WARMUP"] = 10
        globals()["N_GRID_ROUNDS"] = 1
        globals()["N_LOCAL"] = 5
        globals()["N_PERM"] = 30
        globals()["N_BOOT"] = 60
        globals()["N_WFO_SAMPLES"] = 8

    days_use = days_override if days_override else DAYS

    head(f"BACKTESTER INTELIGENTE OMEGA — v8.0 (INFINITY Ω) — days={days_use}")
    print(f"\n  >>> CONFIG:")
    print(f"      days       = {days_use}  (3 meses = 90 días)")
    print(f"      symbols    = {len(SYMBOLS)} ({','.join(SYMBOLS[:5])}...)")
    print(f"      quick      = {QUICK}")
    print(f"      labs       = SHORT + LONG (separados)")
    print(f"      grid_search= coordinate descent ({N_GRID_ROUNDS} rounds, "
          f"{N_WARMUP} warmup, {N_LOCAL} local)")
    if days_use < 90:
        print(f"  ⚠️  WARNING: days={days_use} < 90. Set AQRE_DAYS=90 en YAML.")

    report = {
        "meta": {
            "version": "v8.0_infinity",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "days": days_use, "symbols": SYMBOLS,
            "quick_mode": QUICK, "SIM_CONFIG": dict(SIM_CONFIG),
            "cost_bps_total": total_cost_bps(),
            "status": "running", "error": None,
        },
    }

    try:
        t_start = time.time()
        rng = np.random.default_rng(SEED)

        # [1/11] Descarga
        print("\n[1/11] Descarga...")
        data = load_panel(SYMBOLS, days_use, force=FORCE_DL)
        if data is None:
            report["meta"]["status"] = "no_data"
            log("Datos insuficientes.")
            return
        syms = sorted(data.keys())
        for s in syms:
            log(f"{s:6s}: {len(data[s]):6d} velas")
        n_bars = len(data[syms[0]])
        log(f"-> {len(syms)} activos x {n_bars} velas")

        # [2/11] Features
        print("\n[2/11] Features + regimenes + ADX + MTF...")
        store = build_store(data)
        arr = prepare_from_store(store, syms)

        # [3/11] Split
        print("\n[3/11] Split...")
        splits = auto_split(n_bars)
        if splits is None:
            report["meta"]["status"] = "insufficient_bars"
            log(f"Insuficientes barras: {n_bars}")
            return
        report["split"] = splits
        log(f"IS=[{splits['warmup']},{splits['train_end']}) "
            f"VAL=[{splits['train_end']},{splits['val_end']}) "
            f"OOS=[{splits['val_end']},{splits['test_end']})")

        # [4/11] SHORT LAB
        print("\n[4/11] SHORT LAB (optimization + test)...")
        short_lab = run_dedicated_lab(arr, splits, "short", rng, verbose=True)
        report["short_lab"] = {
            "direction": "short",
            "best_cfg": short_lab["best_cfg"],
            "best_score": short_lab["best_score"],
            "evals": short_lab["evals"],
            "metrics": short_lab["metrics"],
            "trades_count": short_lab["trades_count"],
            "score_analysis": short_lab["score_analysis"],
            "cross_asset": short_lab["cross_asset"],
            "validation": short_lab["validation"],
            "capital_preservation": short_lab["capital_preservation"],
            "trades": short_lab["trades"][:100],
        }
        log(f"SHORT: N={short_lab['metrics']['N']} PF={short_lab['metrics']['PF']} "
            f"Exp={short_lab['metrics']['Exp_bps']:+.2f}bps")

        # [5/11] LONG LAB
        print("\n[5/11] LONG LAB (optimization + test)...")
        long_lab = run_dedicated_lab(arr, splits, "long", rng, verbose=True)
        report["long_lab"] = {
            "direction": "long",
            "best_cfg": long_lab["best_cfg"],
            "best_score": long_lab["best_score"],
            "evals": long_lab["evals"],
            "metrics": long_lab["metrics"],
            "trades_count": long_lab["trades_count"],
            "score_analysis": long_lab["score_analysis"],
            "cross_asset": long_lab["cross_asset"],
            "validation": long_lab["validation"],
            "capital_preservation": long_lab["capital_preservation"],
            "trades": long_lab["trades"][:100],
        }
        log(f"LONG: N={long_lab['metrics']['N']} PF={long_lab['metrics']['PF']} "
            f"Exp={long_lab['metrics']['Exp_bps']:+.2f}bps")

        # [6/11] LONG vs SHORT comparison
        print("\n[6/11] LONG vs SHORT comparison...")
        comparison = compare_long_short(long_lab, short_lab)
        report["long_short_comparison"] = comparison
        print_long_short_comparison(comparison)

        # [7/11] Score time-series analysis
        print("\n[7/11] Score time-series analysis...")
        print_score_analysis(short_lab["score_analysis"], "SHORT")
        print_score_analysis(long_lab["score_analysis"], "LONG")
        print_cross_asset(short_lab["cross_asset"], "SHORT")
        print_cross_asset(long_lab["cross_asset"], "LONG")

        # [8/11] Ranking function optimizer
        print("\n[8/11] Ranking function optimizer...")
        # Use the better direction
        best_dir = "short" if short_lab["metrics"]["Exp_bps"] >= long_lab["metrics"]["Exp_bps"] else "long"
        best_cfg = short_lab["best_cfg"] if best_dir == "short" else long_lab["best_cfg"]
        glob = _glob_for(arr, best_cfg)
        gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                     "liq_min": best_cfg["gate_liq_min"]}
        ranking_opt = optimize_ranking_function(arr, best_cfg, splits, glob, gates_cfg)
        report["ranking_optimizer"] = ranking_opt
        print_ranking_optimizer(ranking_opt)

        # [9/11] Studies (per-asset, sweeps, etc) - based on better direction
        print("\n[9/11] Studies (per-asset, sweeps, leverage, MTF)...")
        better_lab = short_lab if best_dir == "short" else long_lab
        better_trades = better_lab["trades"]
        best_metrics = better_lab["metrics"]
        per_asset = per_asset_stats(better_trades, SIM_CONFIG)
        report["per_asset"] = per_asset
        report["test_metrics"] = best_metrics
        report["best_cfg_global"] = best_cfg

        print_per_asset_table(per_asset)

        tp_sweep = tp_sweep_study(arr, best_cfg, splits, glob, gates_cfg)
        sl_sweep = sl_sweep_study(arr, best_cfg, splits, glob, gates_cfg)
        be_sweep = be_sweep_study(arr, best_cfg, splits, glob, gates_cfg)
        report["tp_sweep"] = tp_sweep
        report["sl_sweep"] = sl_sweep
        report["be_sweep"] = be_sweep

        mfe_mae = mfe_mae_study(better_trades)
        report["mfe_mae"] = mfe_mae

        lev_surv = high_leverage_survival(better_trades)
        report["high_leverage_survival"] = lev_surv
        print(f"\n  Leverage survival:")
        for lev in lev_surv.get("leverages", []):
            print(f"    {lev['leverage']:>2}x: final={lev['final_equity']:.2f} "
                  f"ruined={lev['ruined']}")

        mtf = mtf_analysis(arr, best_cfg, splits, glob, gates_cfg)
        report["mtf"] = mtf
        print(f"\n  MTF verdict: {mtf.get('verdict')}")

        multi = multi_asset_test(arr, best_cfg, splits, glob, gates_cfg)
        report["multi_asset"] = multi
        print(f"  Multi-asset verdict: {multi.get('verdict')}")

        aq = _asset_quality(store, syms, best_cfg, splits,
                            splits["val_end"], splits["test_end"])
        report["asset_quality"] = aq

        fimp = _feature_importance(arr, best_cfg, splits)
        report["feature_importance"] = fimp
        print("\n  Feature importance (for best direction):")
        for f in fimp:
            print(f"    {f['rank']}. {f['feature']:12s} drop={f['drop']:+.4f}")

        psens = _parameter_sensitivity(arr, best_cfg, splits)
        report["parameter_sensitivity"] = psens

        # [10/11] Philosophy
        print("\n[10/11] Philosophical/logical analysis...")
        phil = generate_philosophical_analysis(long_lab, short_lab)
        report["philosophical_analysis"] = phil
        print_philosophy(phil)

        # [11/11] Scanner recommendations
        print("\n[11/11] Scanner recommendations...")
        report["scanner_recommendations"] = generate_scanner_recommendations(report)
        rec = report["scanner_recommendations"]
        print(f"  Features KEEP: {rec['features_keep']}")
        print(f"  Features DROP: {rec['features_drop']}")
        print(f"  LONG/SHORT pref: {rec['long_short_preference']}")
        print(f"  Ranking formula: {rec['ranking_formula']}")
        print(f"  DIAGNOSTIC: {rec['diagnostic_suggestion']}")
        print(f"  Optimal params:")
        for k, v in rec.get("parameters_optimal", {}).items():
            print(f"    {k:15s} = {v}")

        report["runtime_sec"] = round(time.time() - t_start, 1)
        report["meta"]["status"] = "ok"

    except Exception as e:
        report["meta"]["status"] = "error"
        report["meta"]["error"] = str(e)
        report["meta"]["traceback"] = traceback.format_exc()
        print(f"\n❌ ERROR: {e}")
        traceback.print_exc()

    finally:
        print("\n[SAVING] JSON + CSVs + philosophy + ZIP...")
        try:
            report_clean = _clean(report)
            json_path = os.path.join(OUT_DIR, "report_full.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report_clean, f, indent=2)
            print(f"  ✅ {json_path} ({os.path.getsize(json_path)/1024:.1f} KB)")

            # Philosophy TXT
            phil_path = os.path.join(OUT_DIR, "philosophical_analysis.txt")
            write_philosophy_txt(report_clean.get("philosophical_analysis"), phil_path)

            # CSVs
            csvs = generate_csvs_from_report(report_clean)

            # ZIP
            zip_path = os.path.join(OUT_DIR, "daps_v8_infinity_report.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(json_path, arcname="report_full.json")
                zf.write(phil_path, arcname="philosophical_analysis.txt")
                for name, df in csvs.items():
                    buf = io.StringIO()
                    df.to_csv(buf, index=False)
                    zf.writestr(name, buf.getvalue())

            with zipfile.ZipFile(zip_path, "r") as zf:
                files_in_zip = len(zf.namelist())
                names = zf.namelist()
            print(f"  ✅ {zip_path} ({os.path.getsize(zip_path)/1024:.1f} KB)")
            print(f"  📦 Files in ZIP: {files_in_zip} (constraint: < 20) "
                  f"{'✓' if files_in_zip < 20 else '✗ TOO MANY'}")
            print(f"  📋 Contents:")
            for n in names:
                print(f"      - {n}")
            print(f"  Status: {report['meta']['status']}")
        except Exception as e:
            print(f"  ❌ SAVE ERROR: {e}")
            traceback.print_exc()
        head("FIN")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\nFATAL ERROR:")
        traceback.print_exc()
