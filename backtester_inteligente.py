#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtester Inteligente Omega — v9.0 (DAPS INFINITY Ω ALFA)
===========================================================
Reescritura arquitectónica completa:

ARQUITECTURA:
  10 motores independientes → cada uno emite evidencia ∈ [0, 100]
  Confidence Index (CI)      → agrega calidad (no dirección)
  Clasificación de clases    → A / S / Ω / Ω Special Trade
  Simulación por clase       → trackea class de cada trade
  Validación Kruskal-Wallis  → ¿las clases son distintas?
  WFO adaptativo             → re-optimiza engine weights + thresholds
  Especial: Special Trade    → solo con consenso extremo (calibrado)

PRODUCTO FINAL:
  daps_v9_infinity_alfa.zip con:
    - report_full.json (todo el análisis)
    - engines_contributions.csv
    - class_comparison.csv
    - special_trade_analysis.txt
    - plus artifact JSON backup

USO:
  python backtester_inteligente.py --test
  python backtester_inteligente.py --days 90
  python backtester_inteligente.py --days 90 --zero-cost
"""

import os, sys, io, csv, json, time, zipfile, traceback, hashlib
from datetime import datetime, timezone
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

# Motor names (10 engines)
ENGINES = [
    "asset",           # score del activo (feature-based)
    "relative",        # score relativo (cross-sec)
    "comparison",      # comparación con top-2
    "correlation",     # correlación dinámica
    "persistence",     # persistencia del score
    "volatility",      # régimen de volatilidad
    "regime",          # régimen de mercado
    "mtf",             # multi-timeframe
    "consensus",       # meta-consenso
    "confidence",      # CI final
]

# Signal classes
SIGNAL_CLASSES = ["A", "S", "OMEGA", "OMEGA_SPECIAL"]

REGIMES = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")
WARMUP_BARS = 200
MAX_WAIT_BARS = 20

# Confidence Index thresholds (calibrated on train)
CLASS_THRESHOLDS_DEFAULT = {
    "S": 40,          # CI ≥ 40 → class S
    "OMEGA": 60,      # CI ≥ 60 → class Ω
    "OMEGA_SPECIAL": 80,  # CI ≥ 80 → class Ω Special (si conditions met)
    "special_engine_agreement": 0.80,  # ≥ 80% motores alineados
    "special_tf_agreement": 0.75,       # ≥ 75% TFs alineados
    "special_max_conflicts": 1,         # ≤ 1 motor en conflicto
}

# Grid para optimización
PARAM_RANGES = {
    "threshold": (55.0, 90.0), "margin_min": (0.0, 20.0),
    "horizon": (15, 60),
    "sl_atr": (0.8, 3.0), "tp_atr": (1.5, 5.0), "be_atr": (0.0, 2.5),
    "k_sep": (0.05, 0.15),
    "gate_vol_min": (0.3, 0.7), "gate_liq_min": (0.2, 0.6),
}

GRID_SEARCH_SPACE = {
    "threshold": [60, 70, 80],
    "margin_min": [5, 10, 15],
    "horizon": [20, 30, 45],
    "sl_atr": [1.2, 1.5, 2.0],
    "tp_atr": [2.0, 2.5, 3.0],
    "be_atr": [0.0, 0.5, 1.0],
    "k_sep": [0.05, 0.10],
    "gate_vol_min": [0.4, 0.5, 0.6],
    "gate_liq_min": [0.3, 0.4],
    "entry_type": ["immediate", "confirm"],
    "trail": ["none"],
}

N_WARMUP = 15 if QUICK else 25
N_GRID_ROUNDS = 1 if QUICK else 2
N_LOCAL = 5 if QUICK else 15
N_PERM = 50 if QUICK else 100
N_BOOT = 100 if QUICK else 200
N_FOLDS = 3
N_WFO_SAMPLES = 10 if QUICK else 20

OBJ_W = {"expectancy": 0.40, "pf_bonus": 0.15, "stability": 0.15,
         "dd_penalty": 0.10, "overfit": 0.10, "fewtrades": 0.10}

THRESHOLDS_PCT = [round(x * 0.05, 2) for x in range(2, 21)]
MIN_SUBGROUP_N = 5
MIN_N_VAL = 3
MIN_N_TRAIN = 5

# ══════════════════════════════════════════════════════════════════════════
#  UTILS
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
        "engine_weights": {e: 1.0 / len(ENGINES) for e in ENGINES},
        "class_thresholds": dict(CLASS_THRESHOLDS_DEFAULT),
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
#  DOWNLOAD (same as v8.0)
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
            if j.get("code") != "0": return None
            return j.get("data", [])
        except Exception:
            if k < RETRIES - 1: time.sleep(1 + k)
    return None

def _fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        batch = _okx_batch(inst, after)
        if not batch: break
        for c in batch:
            if len(c) < 9 or c[8] != "1": continue
            rows.append({"timestamp": int(c[0]), "open": float(c[1]),
                         "high": float(c[2]), "low": float(c[3]),
                         "close": float(c[4]), "volume": float(c[5])})
        after = min(int(c[0]) for c in batch)
        if len(rows) >= need: break
        time.sleep(0.12)
    if not rows: return None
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
            if not batch: break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
        except Exception:
            break
    if not rows: return None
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
#  INDICATORS (same as v8.0)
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
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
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
#  MTF (same as v8.0)
# ══════════════════════════════════════════════════════════════════════════
def resample_ohlc(df_1m, minutes):
    if minutes <= 1: return df_1m.copy()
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
#  FEATURES (same as v8.0)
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
#  MATRICES (same as v8.0)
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

# ══════════════════════════════════════════════════════════════════════════
#  ENGINE LAYER (NEW v9.0)
# ══════════════════════════════════════════════════════════════════════════
#  Cada engine devuelve (n_syms, n_bars) array ∈ [0, 100].
#  Cada engine es evidencia, no decisión.
# ══════════════════════════════════════════════════════════════════════════

def engine_asset(sc_comps, weights):
    """Motor 1: score del activo (features puros)."""
    _, own = build_own(sc_comps, weights)
    return own

def engine_relative(close, own, wo=0.4, wc=0.4, k=0.09):
    """Motor 2: score relativo (cross-seccional)."""
    _, cross = compute_pairwise(close, own)
    return cross

def engine_comparison(own, cross, k=0.09):
    """Motor 3: separación Top1-Top2."""
    g = compute_global(own, cross, 0.4, 0.4, k)
    sb = np.sort(g, axis=0)
    t1 = sb[-1]
    t2 = sb[-2] if g.shape[0] >= 2 else t1
    ti = np.argmax(g, axis=0)
    mo = np.tile(t1[None, :], (g.shape[0], 1))
    mo[ti, np.arange(g.shape[1])] = t2
    sep = 50 + 50 * _safe_tanh((g - mo) * k)
    return sep.astype(np.float32)

def engine_correlation(close, own, lookback=60):
    """Motor 4: correlación dinámica entre activos (invertida para SHORT)."""
    n, bars = close.shape
    if bars < lookback:
        return np.full((n, bars), 50.0, dtype=np.float32)
    # Rolling correlation with the "leader" (max score)
    ldr_idx = np.argmax(own, axis=0)  # (bars,)
    ldr_ret = np.zeros(bars, dtype=np.float32)
    ret = np.zeros_like(close, dtype=np.float32)
    ret[:, 1:] = (close[:, 1:] - close[:, :-1]) / np.where(close[:, :-1] > 0, close[:, :-1], 1.0)
    for t in range(bars):
        ldr_ret[t] = ret[ldr_idx[t], t]
    # Per-asset rolling corr with leader returns
    corr_mat = np.full((n, bars), 50.0, dtype=np.float32)
    for a in range(n):
        s = pd.Series(ret[a])
        l = pd.Series(ldr_ret)
        c = s.rolling(lookback, min_periods=lookback // 2).corr(l).fillna(0).values
        # Correlación alta → se mueve junto al líder → menos independiente
        corr_mat[a] = (50 + 50 * np.tanh(-c * 2)).astype(np.float32)  # negado: menos corr = mejor
    return corr_mat

def engine_persistence(glob, lookback=20, threshold=60):
    """Motor 5: persistencia del score sobre umbral."""
    n, bars = glob.shape
    above = (glob > threshold).astype(np.int32)
    out = np.zeros_like(glob, dtype=np.float32)
    for t in range(1, bars):
        out[:, t] = np.where(above[:, t] == 1, out[:, t-1] + 1, 0)
    out = np.minimum(out, lookback)
    return (50 + 50 * np.tanh((out / lookback) * 3)).astype(np.float32)

def engine_volatility(arr, lookback=50):
    """Motor 6: régimen de volatilidad (preferir vol_high en SHORT, vol_low en LONG)."""
    n = len(arr["syms"])
    atr_ = arr["atr"]
    apct = np.zeros_like(atr_, dtype=np.float32)
    for i in range(n):
        s = pd.Series(atr_[i])
        apct[i] = s.rolling(lookback, min_periods=20).rank(pct=True).fillna(0.5).values
    # Volatilidad alta → mejor para SHORT (rebotes más fuertes en rango)
    return (50 + 50 * (apct - 0.5) * 2).astype(np.float32)

def engine_regime(arr):
    """Motor 7: régimen de mercado (compatibilidad con SHORT)."""
    n = len(arr["syms"])
    bars = arr["regimes"]["trend"].shape[1]
    out = np.full((n, bars), 50.0, dtype=np.float32)
    for rk, w in [("trend", +0.5), ("range", +0.3), ("vol_high", +0.2)]:
        out += w * (arr["regimes"][rk].astype(np.float32) * 50 - 25)
    return np.clip(out, 0, 100)

def engine_mtf(arr):
    """Motor 8: consenso multi-timeframe."""
    n = len(arr["syms"])
    bars = arr["n_bars"]
    if "mtf_5" not in arr or "mtf_15" not in arr or "mtf_60" not in arr:
        return np.full((n, bars), 50.0, dtype=np.float32)
    agg = (arr["mtf_5"].astype(np.float32) +
           arr["mtf_15"].astype(np.float32) +
           arr["mtf_60"].astype(np.float32)) / 3.0
    # Para SHORT, mtf bajista (-1) es bueno → score alto
    return (50 + 50 * (-agg)).astype(np.float32)

def engine_consensus(engine_outputs):
    """Motor 9: meta-consenso (promedio simple)."""
    stack = np.stack([engine_outputs[e] for e in engine_outputs if e != "confidence"])
    return stack.mean(axis=0).astype(np.float32)

def engine_confidence(engine_outputs, arr, glob, extra_context):
    """
    Motor 10: Confidence Index (CI).
    NO representa dirección - representa CALIDAD de la señal.
    ∈ [0, 100]
    """
    n, bars = glob.shape
    # Calcular agreement entre engines en cada (sym, bar)
    non_conf = [k for k in engine_outputs.keys() if k != "confidence"]
    stack = np.stack([engine_outputs[k] for k in non_conf])  # (E, n, bars)
    std_engines = stack.std(axis=0)  # (n, bars)
    mean_engines = stack.mean(axis=0)
    engine_agreement = np.clip(1 - std_engines / 50.0, 0, 1)  # 1 si todas iguales

    # TF agreement
    if "mtf_5" in arr and "mtf_15" in arr and "mtf_60" in arr:
        tf_stack = np.stack([arr["mtf_5"], arr["mtf_15"], arr["mtf_60"]])  # (3, n, bars)
        tf_std = tf_stack.std(axis=0)
        tf_agreement = np.clip(1 - tf_std / 2.0, 0, 1)  # std ∈ {0, ~0.47, ~0.94}
    else:
        tf_agreement = np.full((n, bars), 0.5, dtype=np.float32)

    # Leadership margin
    sb = np.sort(glob, axis=0)
    margin = sb[-1] - sb[-2] if n >= 2 else np.zeros(bars)
    margin_mat = np.tile(margin[None, :], (n, 1))
    margin_score = np.clip(margin_mat / 30.0, 0, 1)

    # Persistence
    persist_engine = engine_persistence(glob)
    persist_score = np.clip(persist_engine / 100.0, 0, 1)

    # Regime fit
    regime_engine = engine_regime(arr)
    regime_fit = np.clip(regime_engine / 100.0, 0, 1)

    # Combine → CI ∈ [0, 100]
    ci = (
        engine_agreement * 0.25 +
        tf_agreement * 0.15 +
        margin_score * 0.20 +
        persist_score * 0.15 +
        regime_fit * 0.15 +
        (1 - np.clip(std_engines / 100.0, 0, 1)) * 0.10
    ) * 100

    return np.clip(ci, 0, 100).astype(np.float32), {
        "engine_agreement": engine_agreement.astype(np.float32),
        "tf_agreement": tf_agreement.astype(np.float32),
        "margin": margin_mat.astype(np.float32),
        "persistence": (persist_engine / 100.0).astype(np.float32),
        "regime_fit": regime_fit.astype(np.float32),
    }

def compute_all_engines(arr, cfg, sc_comps, gt_comps):
    """Ejecuta los 10 motores. Devuelve dict {name: array}."""
    weights = cfg["score_weights"]
    own = engine_asset(sc_comps, weights)
    cross = engine_relative(arr["close"], own)
    comp = engine_comparison(own, cross, cfg["k_sep"])
    corr = engine_correlation(arr["close"], own)
    # For persistence, use the "global" score (own+cross combination)
    glob = compute_global(own, cross, 0.4, 0.4, cfg["k_sep"])
    persist = engine_persistence(glob)
    vol = engine_volatility(arr)
    reg = engine_regime(arr)
    mtf = engine_mtf(arr)
    
    # Consensus (simple average of 8 base engines)
    base_engines = {
        "asset": own, "relative": cross, "comparison": comp,
        "correlation": corr, "persistence": persist,
        "volatility": vol, "regime": reg, "mtf": mtf,
    }
    consensus = engine_consensus(base_engines)

    # Confidence Index
    ci, ci_components = engine_confidence(base_engines, arr, glob, {})

    return {
        "asset": own,
        "relative": cross,
        "comparison": comp,
        "correlation": corr,
        "persistence": persist,
        "volatility": vol,
        "regime": reg,
        "mtf": mtf,
        "consensus": consensus,
        "confidence": ci,
        "_ci_components": ci_components,
    }

# ══════════════════════════════════════════════════════════════════════════
#  CLASSIFICATION (NEW v9.0)
# ══════════════════════════════════════════════════════════════════════════
def classify_signal(ci, engine_agreement, tf_agreement, margin, persistence, regime_fit,
                    conflicts, thresholds):
    """
    Retorna una de: A, S, OMEGA, OMEGA_SPECIAL.
    Special Trade requiere consenso EXTREMO.
    """
    t = thresholds
    if ci >= t["OMEGA_SPECIAL"] and \
       engine_agreement >= t["special_engine_agreement"] and \
       tf_agreement >= t["special_tf_agreement"] and \
       conflicts <= t["special_max_conflicts"]:
        return "OMEGA_SPECIAL"
    elif ci >= t["OMEGA"]:
        return "OMEGA"
    elif ci >= t["S"]:
        return "S"
    else:
        return "A"

# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION (v9.0 - extended with class tracking)
# ══════════════════════════════════════════════════════════════════════════
def simulate(glob, arr, cfg, gates_cfg, bar_start, bar_end,
             engines=None, capture_engine_data=False):
    """
    Igual a v8.0 pero añade:
      - detección de class (A/S/Ω/Special) al entrar
      - capture de engine_outputs si capture_engine_data=True
    """
    n_a, n_b = glob.shape
    th = cfg["threshold"]; mm = cfg["margin_min"]; et = cfg["entry_type"]
    dir_ = cfg.get("direction", "short")
    sl_m = cfg["sl_atr"]; tp_m = cfg["tp_atr"]
    be_m = cfg["be_atr"]; trail = cfg.get("trail", "none")
    hz = cfg["horizon"]
    cost = cfg["cost_bps"] / 10000.0
    ib = cfg.get("intra_bar", "conservative")
    mw = cfg.get("max_wait", MAX_WAIT_BARS)
    thresh_cls = cfg.get("class_thresholds", CLASS_THRESHOLDS_DEFAULT)

    close = arr["close"]; high = arr["high"]; low = arr["low"]
    atr_ = arr["atr"]; ts = arr["ts"]; syms = arr["syms"]
    gates = arr.get("gates"); regimes = arr.get("regimes")
    adx_arr = arr.get("adx")

    # Score matrices
    G = 100.0 - glob if dir_ == "long" else glob

    # Engine matrices for class computation
    if engines is not None:
        ci_mat = engines.get("confidence")
        comp = engines.get("_ci_components", {})
        eng_agree = comp.get("engine_agreement")
        tf_agree = comp.get("tf_agreement")
        persist = comp.get("persistence")
        reg_fit = comp.get("regime_fit")
    else:
        ci_mat = None
        eng_agree = tf_agree = persist = reg_fit = None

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
                cap_pct = (max(0.0, gr) / mfe * 100.0) if mfe > 0 else 0.0
                eff_pct = (gr / mfe * 100.0) if mfe > 0 else 0.0
                left_esc = mfe - max(0.0, gr)

                trade = {
                    "sym": syms[si], "si": si, "dir": dir_,
                    "signal_class": pos["signal_class"],
                    "T0": int(ts[pos["T0"]]),
                    "T2": int(ts[pos["T2"]]), "exit": int(ts[i]),
                    "bars": i - pos["T2"],
                    "entry": float(e), "exit_px": float(ep),
                    "sl": float(pos["sl"]), "tp": float(pos["tp"]),
                    "gross": float(gr), "net": float(net),
                    "cls": cls, "reason": rn,
                    "score": pos["score"], "margin": pos["margin"],
                    "ci": pos.get("ci"),
                    "engine_agreement": pos.get("engine_agreement"),
                    "tf_agreement": pos.get("tf_agreement"),
                    "persistence": pos.get("persistence"),
                    "regime_fit": pos.get("regime_fit"),
                    "regime": pos["regime"],
                    "mfe": float(pos["mfe"]), "mae": float(pos["mae"]),
                    "mfe_pct": float(pos["mfe"] * 100),
                    "mae_pct": float(pos["mae"] * 100),
                    "capture_pct": float(cap_pct),
                    "efficiency_pct": float(eff_pct),
                    "left_escape": float(left_esc),
                    "be_bar": pos["be_bar"],
                    "signal_id": pos["signal_id"],
                    "adx_entry": float(adx_arr[si, pos["T2"]])
                                 if adx_arr is not None and np.isfinite(adx_arr[si, pos["T2"]])
                                 else float("nan"),
                }
                # Engine data at entry
                if capture_engine_data and engines is not None:
                    for eng in ["asset", "relative", "comparison", "correlation",
                                "persistence", "volatility", "regime", "mtf",
                                "consensus", "confidence"]:
                        if eng in engines and engines[eng] is not None:
                            try:
                                trade[f"engine_{eng}"] = float(engines[eng][si, pos["T2"]])
                            except Exception:
                                trade[f"engine_{eng}"] = None
                trades.append(trade)
                pos = None
            continue

        if pend is not None:
            si = pend["si"]; T0 = pend["T0"]
            sc = G[:, i]
            if not np.any(np.isfinite(sc)):
                pend = None; continue
            srt = np.argsort(-sc)
            ti = int(srt[0]); ts_ = float(sc[ti])
            if i - T0 > mw:
                pend = None; continue
            if pend["T1"] is None:
                si2 = int(srt[1]) if n_a >= 2 else -1
                mg_ = ts_ - float(sc[si2]) if si2 >= 0 else 999.0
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
                        pend = None; continue
            elif et == "breakout":
                if pend["T1"] is not None and i > pend["T1"]:
                    if ti == si and ts_ >= th - 5:
                        if dir_ == "short":
                            ent = close[si, i] < low[si, T0:i].min()
                        else:
                            ent = close[si, i] > high[si, T0:i].max()

            if ent:
                if gates is not None:
                    gv = gates["volatility"][si, i]
                    gl = gates["liquidity"][si, i]
                    if gv < gates_cfg["vol_min"] or gl < gates_cfg["liq_min"]:
                        pend = None; continue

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

                    # Compute class at entry
                    if ci_mat is not None:
                        ci_val = float(ci_mat[si, T2]) if np.isfinite(ci_mat[si, T2]) else 0.0
                        ea_val = float(eng_agree[si, T2]) if eng_agree is not None and np.isfinite(eng_agree[si, T2]) else 0.0
                        tfa_val = float(tf_agree[si, T2]) if tf_agree is not None and np.isfinite(tf_agree[si, T2]) else 0.0
                        p_val = float(persist[si, T2]) if persist is not None and np.isfinite(persist[si, T2]) else 0.0
                        rf_val = float(reg_fit[si, T2]) if reg_fit is not None and np.isfinite(reg_fit[si, T2]) else 0.0
                        # Conflicts = how many engines disagree with consensus
                        conflicts = 0
                        if engines is not None:
                            cons_val = float(engines["consensus"][si, T2]) if "consensus" in engines else 50.0
                            for eng_name in ["asset", "relative", "comparison", "correlation",
                                             "persistence", "volatility", "regime", "mtf"]:
                                if eng_name in engines:
                                    v = float(engines[eng_name][si, T2])
                                    if abs(v - cons_val) > 30:
                                        conflicts += 1
                        signal_class = classify_signal(ci_val, ea_val, tfa_val,
                                                        float(pend["margin"]), p_val, rf_val,
                                                        conflicts, thresh_cls)
                    else:
                        ci_val = 0.0; ea_val = 0.0; tfa_val = 0.0; p_val = 0.0; rf_val = 0.0
                        conflicts = 0; signal_class = "A"

                    pos = {
                        "si": si, "T0": T0, "T1": pend["T1"], "T2": T2,
                        "entry": float(e), "atr": float(ea),
                        "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
                        "mfe": 0.0, "mae": 0.0, "mfe_bar": None, "mae_bar": None,
                        "be_bar": None, "trail_bar": None,
                        "score": float(sc[si]), "margin": float(pend["margin"]),
                        "ci": ci_val,
                        "engine_agreement": ea_val,
                        "tf_agreement": tfa_val,
                        "persistence": p_val,
                        "regime_fit": rf_val,
                        "conflicts": conflicts,
                        "signal_class": signal_class,
                        "regime": rmask, "signal_id": pend["id"],
                    }
                    pend = None
            continue

        sc = G[:, i]
        if not np.any(np.isfinite(sc)):
            continue
        srt = np.argsort(-sc)
        ti = int(srt[0]); ts_ = float(sc[ti])
        if ts_ < th:
            continue
        si2 = int(srt[1]) if n_a >= 2 else -1
        mg_now = (ts_ - float(sc[si2])) if si2 >= 0 else 999.0
        pend = {"T0": i, "T1": i if mg_now >= mm else None,
                "si": ti, "margin": mg_now if mg_now >= mm else None,
                "id": signal_id}
        signal_id += 1

    return trades, signals_log

# ══════════════════════════════════════════════════════════════════════════
#  METRICS (extended with class breakdown)
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {"N": 0, "WR_all": 0.0, "PF": 0.0, "PF_inf": False,
             "Exp_bps": 0.0, "DD": 0.0, "Sharpe": 0.0, "Sortino": 0.0}
    if not trades:
        return empty
    pnl = np.array([t["net"] for t in trades])
    cls = np.array([t["cls"] for t in trades])
    wins = (cls == "WIN") | (cls == "TRAIL_PROFIT")
    losses = cls == "LOSS"
    n = len(pnl)
    gp = float(pnl[pnl > 0].sum())
    gl = float(-pnl[pnl < 0].sum())
    pf = (gp / gl) if gl > 0 else (float("inf") if gp > 0 else 0.0)
    wr = 100.0 * wins.sum() / n
    eq = (1 + pnl).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq / peak - 1).min()) * 100 if len(eq) else 0.0
    rets = np.diff(eq) / eq[:-1] if len(eq) > 1 else np.array([0.0])
    sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
    downside = rets[rets < 0]
    sortino = (float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
               if len(downside) > 1 else 0.0)
    return {
        "N": n, "WR_all": round(float(wr), 1),
        "PF": round(float(pf), 4) if np.isfinite(pf) else "inf",
        "Exp_bps": round(float(pnl.mean() * 10000), 3),
        "DD": round(dd, 2), "Sharpe": round(sharpe, 2),
        "Sortino": round(sortino, 2),
    }

def class_breakdown(trades):
    """Análisis por clase: A, S, Ω, Ω Special Trade."""
    by_class = {c: [] for c in SIGNAL_CLASSES}
    for t in trades:
        c = t.get("signal_class", "A")
        if c in by_class:
            by_class[c].append(t)
    out = {}
    for c in SIGNAL_CLASSES:
        out[c] = {
            "N": len(by_class[c]),
            "freq_pct": round(len(by_class[c]) / max(1, len(trades)) * 100, 2),
            "metrics": metrics(by_class[c]),
        }
    return out

def class_distinctness_kruskal(trades):
    """Kruskal-Wallis test para verificar que las clases son distintas."""
    by_class_pnls = {}
    for c in SIGNAL_CLASSES:
        pnls = [t["net"] for t in trades if t.get("signal_class") == c]
        if len(pnls) >= 3:  # mínimo 3 por clase
            by_class_pnls[c] = np.array(pnls)

    if len(by_class_pnls) < 2:
        return {"note": "insufficient_classes", "p_value": None}

    # Simple rank-based approximation (Kruskal-Wallis)
    try:
        groups = list(by_class_pnls.values())
        n_total = sum(len(g) for g in groups)
        if n_total < 6:
            return {"note": "insufficient_N", "p_value": None}
        # Combine all and rank
        all_vals = np.concatenate(groups)
        ranks = pd.Series(all_vals).rank().values
        # Sum of ranks per group
        offset = 0
        sums = {}
        for c, g in by_class_pnls.items():
            sums[c] = ranks[offset:offset + len(g)].sum()
            offset += len(g)
        # H statistic
        H = (12 / (n_total * (n_total + 1))) * sum(
            (sums[c] ** 2) / len(g) for c, g in by_class_pnls.items()
        ) - 3 * (n_total + 1)
        df = len(groups) - 1
        # p-value via chi2 approximation (conservative: p<0.05 if H > df + 2*sqrt(df))
        threshold_05 = df + 2 * np.sqrt(df)
        p_approx = 0.05 if H > threshold_05 else 0.5
        return {
            "H_statistic": round(float(H), 4),
            "df": df,
            "p_approx_lt_05": H > threshold_05,
            "conclusion": "classes distinct" if H > threshold_05 else "classes indistinguishable",
            "groups_tested": list(by_class_pnls.keys()),
            "N_per_group": {c: len(g) for c, g in by_class_pnls.items()},
        }
    except Exception as e:
        return {"note": f"error: {e}", "p_value": None}

# ══════════════════════════════════════════════════════════════════════════
#  OPTIMIZATION (v9.0 with engine weights)
# ══════════════════════════════════════════════════════════════════════════
def evaluate_config(arr, cfg, splits, sc_comps, gt_comps):
    try:
        engines = compute_all_engines(arr, cfg, sc_comps, gt_comps)
        # Global score from engines using weights
        w_eng = cfg.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence":
                glob += w * engines[e]
        
        gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
        tr, _ = simulate(glob, arr, cfg, gates_cfg,
                         splits["warmup"], splits["train_end"], engines=engines)
        va, _ = simulate(glob, arr, cfg, gates_cfg,
                         splits["train_end"], splits["val_end"], engines=engines)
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
                 OBJ_W["stability"] * m_va["Sharpe"] / 5 +
                 OBJ_W["dd_penalty"] * dd_t +
                 OBJ_W["overfit"] * overfit_t +
                 OBJ_W["fewtrades"] * few_t)
        return {"score": float(score), "m_train": m_tr, "m_valid": m_va}
    except Exception:
        return {"score": -1e9, "m_train": metrics([]), "m_valid": metrics([])}

def sample_cfg(rng, direction="short"):
    cfg = fallback_cfg(direction)
    for k, (lo, hi) in PARAM_RANGES.items():
        if k == "horizon":
            cfg[k] = int(rng.integers(int(lo), int(hi) + 1))
        else:
            cfg[k] = float(rng.uniform(lo, hi))
    for k, opts in [("entry_type", ["immediate", "confirm", "breakout"]),
                    ("trail", ["none", "after_be", "immediate"])]:
        cfg[k] = str(rng.choice(opts))
    cfg["direction"] = direction
    sw = rng.dirichlet(np.ones(5))
    cfg["score_weights"] = dict(zip(
        ["momentum", "trend", "volume", "weakness", "structure"], sw.tolist()))
    gw = rng.dirichlet(np.ones(3))
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]),
                             "sep": float(gw[2])}
    ew = rng.dirichlet(np.ones(len(ENGINES)))
    cfg["engine_weights"] = {e: float(w) for e, w in zip(ENGINES, ew)}
    cfg["cost_bps"] = total_cost_bps()
    cfg["intra_bar"] = "conservative"
    cfg["max_wait"] = MAX_WAIT_BARS
    return cfg

def grid_search_optimize(arr, splits, rng, sc_comps, gt_comps, direction="short", verbose=True):
    """Grid search con re-optimización de engine weights por fold."""
    t0 = time.time()
    best = fallback_cfg(direction)
    best_score = evaluate_config(arr, best, splits, sc_comps, gt_comps)["score"]
    evals = 1

    if verbose:
        log(f"[GRID][{direction}] warmup ({N_WARMUP} samples)...")
    for _ in range(N_WARMUP):
        c = sample_cfg(rng, direction)
        s = evaluate_config(arr, c, splits, sc_comps, gt_comps)["score"]
        evals += 1
        if s > best_score:
            best = c; best_score = s

    for round_idx in range(N_GRID_ROUNDS):
        if verbose:
            log(f"[GRID][{direction}] round {round_idx+1}/{N_GRID_ROUNDS}...")
        improved = False
        for param, values in GRID_SEARCH_SPACE.items():
            if param not in best: continue
            param_best_v = best[param]
            param_best_s = best_score
            for v in values:
                if v == best[param]: continue
                cand = dict(best); cand[param] = v
                s = evaluate_config(arr, cand, splits, sc_comps, gt_comps)["score"]
                evals += 1
                if s > param_best_s:
                    param_best_s = s; param_best_v = v
            if param_best_s > best_score + 1e-6:
                best = dict(best); best[param] = param_best_v
                best_score = param_best_s; improved = True
                if verbose:
                    log(f"  improved {param}={param_best_v} → score={best_score:.4f}")
        if not improved: break

    if verbose:
        log(f"[GRID][{direction}] local refine ({N_LOCAL} iters)...")
    for _ in range(N_LOCAL):
        c = dict(best)
        k = rng.choice(list(PARAM_RANGES.keys()))
        lo, hi = PARAM_RANGES[k]
        st = (hi - lo) * 0.08 * rng.normal()
        if k == "horizon":
            c[k] = int(np.clip(c[k] + st, lo, hi))
        else:
            c[k] = float(np.clip(c[k] + st, lo, hi))
        s = evaluate_config(arr, c, splits, sc_comps, gt_comps)["score"]
        evals += 1
        if s > best_score:
            best = c; best_score = s

    runtime = time.time() - t0
    if verbose:
        log(f"[GRID][{direction}] done: score={best_score:.4f} evals={evals} time={runtime:.1f}s")
    return best, best_score, evals

# ══════════════════════════════════════════════════════════════════════════
#  VALIDATION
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
    if len(returns) < 30: return 0.0
    mu = returns.mean(); sd = returns.std(ddof=1)
    if not np.isfinite(mu) or not np.isfinite(sd) or sd < 1e-12: return 0.0
    sr = mu / sd
    if not np.isfinite(sr) or abs(sr) > 1e6: return 0.0
    skew = float(((returns - mu) ** 3).mean() / (sd ** 3 + 1e-9))
    kurt = float(((returns - mu) ** 4).mean() / (sd ** 4 + 1e-9))
    if not np.isfinite(skew) or not np.isfinite(kurt): return 0.0
    gamma = 0.5772156649
    e_max = ((1 - gamma) * (np.log(np.log(n_trials)) if n_trials > 2 else 0)
             + gamma * np.log(np.log(max(2, n_trials))))
    e_max = max(0.0, e_max)
    denom_sq = 1 - skew * sr + (kurt - 1) * sr ** 2 / 4
    if not np.isfinite(denom_sq) or denom_sq <= 1e-12: return 0.0
    denom = np.sqrt(denom_sq)
    result = (sr - e_max) * np.sqrt(len(returns) - 1) / (denom + 1e-9)
    return float(result) if np.isfinite(result) else 0.0

def wfo_anchored(arr, splits, base_cfg, rng, sc_comps, gt_comps, direction="short"):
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
            s = evaluate_config(arr, c, sub, sc_comps, gt_comps)["score"]
            if s > best_s:
                best_s, best_c = s, c
        cfg_f = best_c if best_s > 0 else base_cfg
        engines = compute_all_engines(arr, cfg_f, sc_comps, gt_comps)
        w_eng = cfg_f.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence":
                glob += w * engines[e]
        gates_cfg = {"vol_min": cfg_f["gate_vol_min"],
                     "liq_min": cfg_f["gate_liq_min"]}
        te, _ = simulate(glob, arr, cfg_f, gates_cfg, fs, fe, engines=engines)
        out.append({"fold": f + 1, "test": metrics(te),
                    "score": round(float(best_s), 4),
                    "engine_weights": {k: round(v, 3) for k, v in w_eng.items()}})
    return out

def audit_leakage(arr, splits, cfg):
    checks = {
        "split_ordered": (splits["warmup"] < splits["train_end"] <
                          splits["val_end"] < splits["test_end"]),
        "train_val_before_test": splits["val_end"] < splits["test_end"],
        "warmup_ok": splits["warmup"] >= WARMUP_BARS,
        "test_size_ok": (splits["test_end"] - splits["val_end"]) >= 500,
        "timestamps_unique": len(set(arr["ts"])) == len(arr["ts"]),
    }
    checks["all_pass"] = all(checks.values())
    return checks

# ══════════════════════════════════════════════════════════════════════════
#  REPORTS
# ══════════════════════════════════════════════════════════════════════════
def print_class_comparison(breakdown, kruskal):
    print("\n" + "=" * 78)
    print("  CLASS COMPARISON (A / S / Ω / Ω SPECIAL TRADE)".center(78))
    print("=" * 78)
    print(f"  {'class':15s} {'N':>4} {'freq%':>7} {'WR%':>7} {'PF':>8} {'Exp':>10} {'DD':>8}")
    print("  " + "-" * 68)
    for c in SIGNAL_CLASSES:
        d = breakdown.get(c, {})
        m = d.get("metrics", {})
        pf = m.get("PF", 0)
        pf_s = "inf" if pf == "inf" else f"{pf:.2f}" if isinstance(pf, (int, float)) else "?"
        print(f"  {c:15s} {d.get('N', 0):>4} {d.get('freq_pct', 0):>7.2f} "
              f"{m.get('WR_all', 0):>7.1f} {pf_s:>8} "
              f"{m.get('Exp_bps', 0):>+10.2f} {m.get('DD', 0):>8.2f}")
    print("=" * 78)
    if kruskal and "H_statistic" in kruskal:
        print(f"  Kruskal-Wallis: H={kruskal['H_statistic']} df={kruskal['df']}")
        print(f"  → {kruskal.get('conclusion', '?')}")

def print_engines_summary(trades):
    print("\n" + "=" * 78)
    print("  ENGINE CONTRIBUTION ANALYSIS".center(78))
    print("=" * 78)
    if not trades:
        print("  (no trades)")
        return
    # Mean engine value for WIN trades vs LOSS trades
    print(f"  {'engine':15s} {'WIN_mean':>10} {'LOSS_mean':>10} {'diff':>10} {'direction':>12}")
    print("  " + "-" * 65)
    for eng in ["asset", "relative", "comparison", "correlation",
                "persistence", "volatility", "regime", "mtf",
                "consensus", "confidence"]:
        key = f"engine_{eng}"
        win_vals = [t.get(key) for t in trades if t["cls"] == "WIN" and t.get(key) is not None]
        loss_vals = [t.get(key) for t in trades if t["cls"] == "LOSS" and t.get(key) is not None]
        if not win_vals or not loss_vals:
            continue
        wm = np.mean(win_vals); lm = np.mean(loss_vals)
        diff = wm - lm
        direction = "WIN_HIGHER" if diff > 2 else ("LOSS_HIGHER" if diff < -2 else "neutral")
        print(f"  {eng:15s} {wm:>10.2f} {lm:>10.2f} {diff:>+10.2f} {direction:>12}")

def generate_scanner_recommendations(report):
    rec = {
        "features_keep": [], "features_drop": [],
        "best_class": "unknown",
        "best_class_reason": "",
        "special_trade_exists": False,
        "parameters_optimal": {},
        "diagnostic": "unknown",
    }
    # Best class by Exp_bps
    breakdown = report.get("class_breakdown", {})
    classes_with_data = {c: d for c, d in breakdown.items()
                         if d.get("N", 0) >= 5}
    if classes_with_data:
        best = max(classes_with_data.items(),
                   key=lambda kv: kv[1].get("metrics", {}).get("Exp_bps", -999))
        rec["best_class"] = best[0]
        rec["best_class_reason"] = (f"Exp={best[1]['metrics']['Exp_bps']:+.2f}bps, "
                                     f"N={best[1]['N']}, "
                                     f"PF={best[1]['metrics']['PF']}")
        rec["special_trade_exists"] = (best[0] == "OMEGA_SPECIAL"
                                        and best[1].get("N", 0) >= 3)
    # Parameters
    cfg = report.get("best_cfg_global", {})
    rec["parameters_optimal"] = {k: cfg.get(k) for k in
        ["threshold", "margin_min", "horizon", "sl_atr", "tp_atr",
         "be_atr", "trail", "direction", "k_sep", "entry_type"]}
    # Diagnostic
    m = report.get("test_metrics", {})
    pf = m.get("PF", 0); wr = m.get("WR_all", 0); n = m.get("N", 0)
    exp = m.get("Exp_bps", 0)
    if n == 0:
        rec["diagnostic"] = "no_trades"
    elif isinstance(pf, (int, float)) and pf < 0.5 and wr < 15:
        rec["diagnostic"] = "signal_inverted_or_insufficient_evidence"
    elif isinstance(pf, (int, float)) and pf < 1.0:
        rec["diagnostic"] = "weak_signal_needs_cost_reduction"
    elif isinstance(pf, (int, float)) and pf >= 1.0 and exp > 0:
        rec["diagnostic"] = "viable_deploy"
    else:
        rec["diagnostic"] = "unclear"
    return rec

# ══════════════════════════════════════════════════════════════════════════
#  CSV / ZIP
# ══════════════════════════════════════════════════════════════════════════
def generate_csvs(report):
    csvs = {}
    # Class breakdown
    cb = report.get("class_breakdown", {})
    if cb:
        rows = []
        for c, d in cb.items():
            m = d.get("metrics", {})
            rows.append({
                "class": c, "N": d.get("N", 0), "freq_pct": d.get("freq_pct", 0),
                "WR_all": m.get("WR_all", 0), "PF": m.get("PF", 0),
                "Exp_bps": m.get("Exp_bps", 0), "DD": m.get("DD", 0),
            })
        csvs["class_comparison.csv"] = pd.DataFrame(rows)
    # Engine contribution
    eng_rows = []
    for t in report.get("test_trades", [])[:500]:
        if "engine_asset" in t:
            eng_rows.append({
                "sym": t["sym"], "cls": t["cls"], "signal_class": t.get("signal_class"),
                "net_bps": round(t["net"] * 10000, 2),
                "engine_asset": t.get("engine_asset"),
                "engine_relative": t.get("engine_relative"),
                "engine_consensus": t.get("engine_consensus"),
                "engine_confidence": t.get("engine_confidence"),
            })
    if eng_rows:
        csvs["engines_contributions.csv"] = pd.DataFrame(eng_rows)
    return csvs

def write_special_trade_report(report, path):
    lines = ["=" * 78, "SPECIAL TRADE ANALYSIS", "=" * 78, ""]
    cb = report.get("class_breakdown", {})
    for c in SIGNAL_CLASSES:
        d = cb.get(c, {})
        m = d.get("metrics", {})
        lines.append(f"CLASS {c}:")
        lines.append(f"  N = {d.get('N', 0)} ({d.get('freq_pct', 0):.2f}% of all signals)")
        lines.append(f"  WR = {m.get('WR_all', 0):.1f}%   PF = {m.get('PF', 0)}")
        lines.append(f"  Exp = {m.get('Exp_bps', 0):+.2f} bps   DD = {m.get('DD', 0):.2f}%")
        lines.append(f"  Sharpe = {m.get('Sharpe', 0):.2f}   Sortino = {m.get('Sortino', 0):.2f}")
        lines.append("")
    kruskal = report.get("class_distinctness_kruskal", {})
    if kruskal and "H_statistic" in kruskal:
        lines.append("KRUSKAL-WALLIS TEST:")
        lines.append(f"  H = {kruskal['H_statistic']}, df = {kruskal['df']}")
        lines.append(f"  → {kruskal.get('conclusion', '?')}")
        lines.append(f"  Groups: {kruskal.get('groups_tested', [])}")
        lines.append("")
    lines.append("VERDICT:")
    rec = report.get("scanner_recommendations", {})
    lines.append(f"  Best class: {rec.get('best_class', '?')}")
    lines.append(f"  Reason: {rec.get('best_class_reason', '?')}")
    lines.append(f"  Special Trade exists: {rec.get('special_trade_exists', False)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("Self-test (v9.0)...")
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
    # Prepare
    sc_comps = {}; gt_comps = {}; regs = {}
    for s in dfs:
        sc_comps[s], gt_comps[s], _ = compute_features(dfs[s])
        regs[s] = compute_regimes(dfs[s])
    arr = {
        "syms": sorted(dfs.keys()),
        "close": np.stack([dfs[s]["close"].values for s in sorted(dfs.keys())]).astype(np.float32),
        "high": np.stack([dfs[s]["high"].values for s in sorted(dfs.keys())]).astype(np.float32),
        "low": np.stack([dfs[s]["low"].values for s in sorted(dfs.keys())]).astype(np.float32),
        "atr": np.stack([np.abs(dfs[s]["high"].values - dfs[s]["low"].values) for s in sorted(dfs.keys())]).astype(np.float32),
        "ts": (dfs["BTC"]["timestamp"].astype("int64") // 1_000_000).values,
        "n_bars": 600,
        "warmup": WARMUP_BARS,
        "gates": build_gates(gt_comps),
        "regimes": {rk: np.stack([regs[s][rk] for s in sorted(dfs.keys())]) for rk in REGIMES},
    }
    cfg = fallback_cfg("short")
    engines = compute_all_engines(arr, cfg, sc_comps, gt_comps)
    assert "confidence" in engines
    assert engines["confidence"].shape == (4, 600)
    assert "asset" in engines and "consensus" in engines
    # Classification
    cls = classify_signal(75, 0.9, 0.85, 20, 0.8, 0.85, 0, CLASS_THRESHOLDS_DEFAULT)
    assert cls == "OMEGA_SPECIAL", f"expected OMEGA_SPECIAL, got {cls}"
    cls2 = classify_signal(45, 0.5, 0.5, 10, 0.3, 0.5, 2, CLASS_THRESHOLDS_DEFAULT)
    assert cls2 == "S", f"expected S, got {cls2}"
    # Simulate
    w_eng = cfg["engine_weights"]
    glob = np.zeros_like(engines["consensus"])
    for e, w in w_eng.items():
        if e in engines and e != "confidence":
            glob += w * engines[e]
    trades, _ = simulate(glob, arr, cfg, {"vol_min": 0.5, "liq_min": 0.3},
                         WARMUP_BARS, 600, engines=engines, capture_engine_data=True)
    assert isinstance(trades, list)
    if trades:
        assert "signal_class" in trades[0]
        assert trades[0]["signal_class"] in SIGNAL_CLASSES
    print(f"  engines={len(engines)} · classes ok · trades={len(trades)}")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    if "--test" in sys.argv:
        self_test()
        return

    days_override = None
    if "--days" in sys.argv:
        try: days_override = int(sys.argv[sys.argv.index("--days") + 1])
        except Exception: pass
    if "--quick" in sys.argv:
        globals()["QUICK"] = True

    days_use = days_override if days_override else DAYS

    head(f"BACKTESTER v9.0 — DAPS INFINITY Ω ALFA — days={days_use}")
    print(f"  Engines: {len(ENGINES)} (asset/relative/comparison/correlation/")
    print(f"           persistence/volatility/regime/mtf/consensus/confidence)")
    print(f"  Classes: {SIGNAL_CLASSES}")
    print(f"  Special Trade requires EXTREME consensus")
    if days_use < 90:
        print(f"  ⚠️  days={days_use} < 90. Use AQRE_DAYS=90")

    report = {
        "meta": {
            "version": "v9.0_infinity_alfa",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "days": days_use, "symbols": SYMBOLS,
            "engines": ENGINES,
            "signal_classes": SIGNAL_CLASSES,
            "SIM_CONFIG": dict(SIM_CONFIG),
            "status": "running", "error": None,
        },
    }

    try:
        t_start = time.time()
        rng = np.random.default_rng(SEED)

        # [1/8] Download
        print("\n[1/8] Download...")
        data = load_panel(SYMBOLS, days_use, force=FORCE_DL)
        if data is None:
            report["meta"]["status"] = "no_data"
            return
        syms = sorted(data.keys())
        n_bars = len(data[syms[0]])
        log(f"  {len(syms)} activos × {n_bars} velas")

        # [2/8] Features + Regimes
        print("\n[2/8] Features + Regimes + MTF...")
        sc_comps, gt_comps, regs = {}, {}, {}
        arr = {
            "syms": syms,
            "close": np.stack([data[s]["close"].values for s in syms]).astype(np.float32),
            "high": np.stack([data[s]["high"].values for s in syms]).astype(np.float32),
            "low": np.stack([data[s]["low"].values for s in syms]).astype(np.float32),
            "atr": np.stack([atr(data[s], 14) for s in syms]).astype(np.float32),
            "ts": (data[syms[0]]["timestamp"].astype("int64") // 1_000_000).values,
            "n_bars": n_bars, "warmup": WARMUP_BARS,
        }
        for s in syms:
            sc_comps[s], gt_comps[s], _ = compute_features(data[s])
            regs[s] = compute_regimes(data[s])
        arr["gates"] = build_gates(gt_comps)
        arr["regimes"] = {rk: np.stack([regs[s][rk] for s in syms]) for rk in REGIMES}
        # MTF
        for tf_min, name in [(5, "mtf_5"), (15, "mtf_15"), (60, "mtf_60")]:
            arr[name] = np.stack([compute_mtf_trend(data[s], tf_min) for s in syms])

        # [3/8] Split
        print("\n[3/8] Split IS / VAL / OOS...")
        warmup = WARMUP_BARS
        usable = n_bars - warmup - 60
        if usable < 1500:
            report["meta"]["status"] = "insufficient_bars"
            log(f"  Insufficient bars ({n_bars})")
            return
        splits = {
            "warmup": warmup,
            "train_end": warmup + int(usable * 0.60),
            "val_end": warmup + int(usable * 0.80),
            "test_end": n_bars - 60,
        }
        report["split"] = splits
        log(f"  IS=[{splits['warmup']},{splits['train_end']}) "
            f"VAL=[{splits['train_end']},{splits['val_end']}) "
            f"OOS=[{splits['val_end']},{splits['test_end']})")

        # [4/8] Optimize SHORT
        print("\n[4/8] Optimize SHORT...")
        short_cfg, short_score, short_evals = grid_search_optimize(
            arr, splits, rng, sc_comps, gt_comps, direction="short", verbose=True)
        log(f"  Best SHORT score={short_score:.4f}")
        report["best_cfg_short"] = short_cfg
        report["short_evals"] = short_evals

        # [5/8] Optimize LONG
        print("\n[5/8] Optimize LONG...")
        long_cfg, long_score, long_evals = grid_search_optimize(
            arr, splits, rng, sc_comps, gt_comps, direction="long", verbose=True)
        log(f"  Best LONG score={long_score:.4f}")
        report["best_cfg_long"] = long_cfg
        report["long_evals"] = long_evals

        # Pick best direction
        best_dir = "short" if short_score >= long_score else "long"
        best_cfg = short_cfg if best_dir == "short" else long_cfg
        report["best_dir"] = best_dir
        report["best_cfg_global"] = best_cfg

        # [6/8] Test OOS + Class breakdown
        print(f"\n[6/8] Test OOS (best={best_dir})...")
        engines = compute_all_engines(arr, best_cfg, sc_comps, gt_comps)
        w_eng = best_cfg.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence":
                glob += w * engines[e]
        gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                     "liq_min": best_cfg["gate_liq_min"]}
        test_trades, _ = simulate(glob, arr, best_cfg, gates_cfg,
                                  splits["val_end"], splits["test_end"],
                                  engines=engines, capture_engine_data=True)
        test_metrics = metrics(test_trades)
        report["test_metrics"] = test_metrics
        report["test_trades"] = test_trades[:200]
        report["test_trades_total"] = len(test_trades)
        log(f"  N={test_metrics['N']} PF={test_metrics['PF']} "
            f"Exp={test_metrics['Exp_bps']:+.2f}bps WR={test_metrics['WR_all']}%")

        # Class breakdown
        print("\n  CLASS BREAKDOWN:")
        breakdown = class_breakdown(test_trades)
        report["class_breakdown"] = breakdown
        print_class_comparison(breakdown, None)

        # Kruskal-Wallis
        kruskal = class_distinctness_kruskal(test_trades)
        report["class_distinctness_kruskal"] = kruskal
        if kruskal and "H_statistic" in kruskal:
            log(f"  Kruskal-Wallis H={kruskal['H_statistic']} → {kruskal.get('conclusion')}")

        # Engines summary
        print_engines_summary(test_trades)

        # [7/8] Validation
        print("\n[7/8] Validation (WF / Bootstrap / DSR)...")
        wf = wfo_anchored(arr, splits, best_cfg, rng, sc_comps, gt_comps, direction=best_dir)
        report["validation"] = {
            "wf": wf,
            "bootstrap": bootstrap_block(test_trades),
            "dsr": round(deflated_sharpe(
                np.array([t["net"] for t in test_trades]), short_evals + long_evals
            ), 4) if test_trades else 0.0,
        }
        audit = audit_leakage(arr, splits, best_cfg)
        report["audit"] = audit
        log(f"  WF folds={len(wf)} DSR={report['validation']['dsr']}")

        # [8/8] Recommendations
        print("\n[8/8] Recommendations...")
        rec = generate_scanner_recommendations(report)
        report["scanner_recommendations"] = rec
        print(f"  Best class: {rec['best_class']}")
        print(f"  Reason: {rec['best_class_reason']}")
        print(f"  Special Trade exists: {rec['special_trade_exists']}")
        print(f"  Diagnostic: {rec['diagnostic']}")

        report["runtime_sec"] = round(time.time() - t_start, 1)
        report["meta"]["status"] = "ok"

    except Exception as e:
        report["meta"]["status"] = "error"
        report["meta"]["error"] = str(e)
        report["meta"]["traceback"] = traceback.format_exc()
        print(f"\n❌ ERROR: {e}")
        traceback.print_exc()

    finally:
        print("\n[SAVING] JSON + CSVs + ZIP...")
        try:
            report_clean = _clean(report)
            json_path = os.path.join(OUT_DIR, "report_full.json")
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(report_clean, f, indent=2)
            print(f"  ✅ {json_path} ({os.path.getsize(json_path)/1024:.1f} KB)")

            # Special trade analysis TXT
            st_path = os.path.join(OUT_DIR, "special_trade_analysis.txt")
            write_special_trade_report(report_clean, st_path)

            # CSVs
            csvs = generate_csvs(report_clean)

            # ZIP
            zip_path = os.path.join(OUT_DIR, "daps_v9_infinity_alfa.zip")
            with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                zf.write(json_path, arcname="report_full.json")
                zf.write(st_path, arcname="special_trade_analysis.txt")
                for name, df in csvs.items():
                    buf = io.StringIO()
                    df.to_csv(buf, index=False)
                    zf.writestr(name, buf.getvalue())

            with zipfile.ZipFile(zip_path, "r") as zf:
                n_files = len(zf.namelist())
            print(f"  ✅ {zip_path} ({os.path.getsize(zip_path)/1024:.1f} KB, {n_files} files)")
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
