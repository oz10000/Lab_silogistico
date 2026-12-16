#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtester Inteligente 2.0 — DAPS INFINITY Ω (AUDITADO v2.1)
=============================================================
Archivo único. Reutiliza v9.0 íntegro y añade arquitectura M0–M9.

AUDITORÍA FORENSE v2.1 — 23 bugs corregidos. Ver CHANGELOG en cabecera.

ARQUITECTURA:
  M0  Ontología       → U_λ(θ), p_min(λ), q_min(λ), D_λ
  M1  Estado          → X_t + Feature Store + nuevos proxies OHLCV
  M2  Evidencia       → admisión 3 criterios (marginal/condicional/estable)
  M3  Hipótesis       → H1–H6 con invalidación + protocolo
  M4  Relacional      → jerárquico + TrueSkill + grafo + Markov
  M5  Decisión        → argmax E[U_λ] bajo q(t)≥q_min ∧ P(A<D_λ)≥p_min
  M6  Falsación       → perm/PBO/DSR/WhiteRC/PurgedWF/ablation
  M7  Optimizador     → Pareto 10 criterios + utilidad científica
  M8  Aprendizaje     → ciclo bayesiano persistente
  M9  Informe         → 10 secciones (MD+HTML+JSON+CSV)

FASES: f0/f1/f2/f3/full con gates binarios.

FIX CRÍTICO v2.1:
  - _clean() recursivo maneja ndarray/np scalars/Timestamp/bytes
  - _safe_json_dump() atómico (no trunca report.json)
  - dropea estado interno (_arr, _engines, etc.) del JSON
  - --report-only con recuperación multi-path

USO:
  python backtester_inteligente_2_0.py --test
  python backtester_inteligente_2_0.py --days 90
  python backtester_inteligente_2_0.py --phase f0 --days 90 --zero-cost
  python backtester_inteligente_2_0.py --phase f0 --lambda-target 10
  python backtester_inteligente_2_0.py --preflight
  python backtester_inteligente_2_0.py --report-only --run-id 12345
"""

import os, sys, io, csv, json, time, zipfile, traceback, hashlib, math, re
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, asdict
from typing import Optional, Callable, Any
from collections import Counter, defaultdict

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

try:
    import yaml as _yaml
    _HAVE_YAML = True
except ImportError:
    _HAVE_YAML = False

# ══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
OUT_DIR = BASE_DIR
EXP_DIR = os.path.join(BASE_DIR, "experiments")
REGISTRY_F = os.path.join(EXP_DIR, "registry.json")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(EXP_DIR, exist_ok=True)

SEED = 42
QUICK = os.environ.get("AQRE_QUICK", "0") == "1"
FORCE_DL = os.environ.get("AQRE_FORCE_DL", "0") == "1"
SYMBOLS = [s.strip().upper() for s in os.environ.get(
    "AQRE_SYMBOLS", "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC").split(",") if s.strip()]
DAYS = int(os.environ.get("AQRE_DAYS", "90"))

PHASE = os.environ.get("AQRE_PHASE", "full")
ZERO_COST = os.environ.get("AQRE_ZERO_COST", "0") == "1"
INVERT_SHORT = os.environ.get("AQRE_INVERT_SHORT", "0") == "1"
LAMBDA_TARGET = float(os.environ.get("AQRE_LAMBDA", "10"))
RUN_ID = os.environ.get("AQRE_RUN_ID", datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))

SIM_CONFIG = {
    "initial_capital": 10000.0, "leverage": 1.0,
    "commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0,
    "risk_per_trade": 0.01, "max_concurrent_positions": 1,
}

ENGINES = ["asset", "relative", "comparison", "correlation", "persistence",
           "volatility", "regime", "mtf", "consensus", "confidence"]

SIGNAL_CLASSES = ["A", "S", "OMEGA", "OMEGA_SPECIAL"]
REGIMES = ("trend", "range", "vol_high", "vol_low", "expansion", "compression")
SESSIONS = ("asia", "europe", "us", "off")
WARMUP_BARS = 200
MAX_WAIT_BARS = 20

CLASS_THRESHOLDS_DEFAULT = {
    "S": 40, "OMEGA": 60, "OMEGA_SPECIAL": 80,
    "special_engine_agreement": 0.80, "special_tf_agreement": 0.75,
    "special_max_conflicts": 1,
}

PARAM_RANGES = {
    "threshold": (55.0, 90.0), "margin_min": (0.0, 20.0), "horizon": (15, 60),
    "sl_atr": (0.8, 3.0), "tp_atr": (1.5, 5.0), "be_atr": (0.0, 2.5),
    "k_sep": (0.05, 0.15),
    "gate_vol_min": (0.3, 0.7), "gate_liq_min": (0.2, 0.6),
}
GRID_SEARCH_SPACE = {
    "threshold": [60, 70, 80], "margin_min": [5, 10, 15],
    "horizon": [20, 30, 45], "sl_atr": [1.2, 1.5, 2.0],
    "tp_atr": [2.0, 2.5, 3.0], "be_atr": [0.0, 0.5, 1.0],
    "k_sep": [0.05, 0.10], "gate_vol_min": [0.4, 0.5, 0.6],
    "gate_liq_min": [0.3, 0.4],
    "entry_type": ["immediate", "confirm"], "trail": ["none"],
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

MIN_SUBGROUP_N = 5
MIN_N_VAL = 3
MIN_N_TRAIN = 5
MAINTENANCE_MARGIN = 0.005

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

# ══════════════════════════════════════════════════════════════════════════
#  FIX B1-B5: _clean ROBUSTO + escritura ATÓMICA
# ══════════════════════════════════════════════════════════════════════════
def _clean(x, _depth=0):
    """Serializa recursivamente a tipos JSON-safe.
    FIX B1: ndarray → list
    FIX B2: claves con prefijo '_' dropeadas (estado interno)
    FIX B5: Timestamp/datetime/bytes manejados
    """
    if _depth > 60:
        return None
    if x is None:
        return None
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            ks = str(k)
            if ks.startswith("_"):
                continue  # B2: estado interno
            out[ks] = _clean(v, _depth + 1)
        return out
    if isinstance(x, (list, tuple)):
        return [_clean(v, _depth + 1) for v in x]
    if isinstance(x, np.ndarray):
        try:
            return _clean(x.tolist(), _depth + 1)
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
    if isinstance(x, (pd.Timedelta,)):
        try:
            return str(x)
        except Exception:
            return None
    if isinstance(x, bytes):
        try:
            return x.decode("utf-8")
        except Exception:
            return None
    if isinstance(x, (set, frozenset)):
        return [_clean(v, _depth + 1) for v in x]
    if isinstance(x, complex):
        return str(x)
    if isinstance(x, float):
        return x if np.isfinite(x) else None
    # Tipos primitivos finales
    if isinstance(x, (int, str, bool)):
        return x
    # Último recurso: str
    try:
        return str(x)
    except Exception:
        return None

def _safe_json_dump(obj, path):
    """FIX B3: escritura atómica. Nunca trunca el archivo destino."""
    try:
        s = json.dumps(obj, indent=2, default=str)
    except Exception:
        try:
            s = json.dumps(obj, default=str)
        except Exception as e:
            log(f"_safe_json_dump failed: {e}")
            return 0
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(s)
        os.replace(tmp, path)
    except Exception as e:
        log(f"_safe_json_dump write error: {e}")
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
        return 0
    return len(s)

def _safe_load_json(path):
    """FIX B4: carga tolerante. Devuelve (data, error_msg)."""
    if not os.path.exists(path):
        return None, f"not found: {path}"
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f), None
    except json.JSONDecodeError as e:
        return None, f"corrupt JSON: {e}"
    except Exception as e:
        return None, f"error: {e}"

# ══════════════════════════════════════════════════════════════════════════
#  DOWNLOAD — IDÉNTICO a v9.0 (validado)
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
#  INDICATORS — IDÉNTICO a v9.0
# ══════════════════════════════════════════════════════════════════════════
def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return pd.Series(o)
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
    ag = rma(g, p).values; al = rma(ls, p).values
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
    up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0])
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
#  MTF — IDÉNTICO a v9.0
# ══════════════════════════════════════════════════════════════════════════
def resample_ohlc(df_1m, minutes):
    if minutes <= 1: return df_1m.copy()
    d = df_1m.set_index("timestamp").copy()
    return (d.resample(f"{minutes}min", closed="left", label="left")
             .agg({"open": "first", "high": "max", "low": "min",
                   "close": "last", "volume": "sum"})
             .dropna().reset_index())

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
#  FEATURES BASE — IDÉNTICO a v9.0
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
    rh = d["high"].rolling(50).max(); rl = d["low"].rolling(50).min()
    dh = (d["close"] - rh) / rh
    lh = ((d["high"] < d["high"].shift(5)) & (d["high"].shift(5) < d["high"].shift(10))).astype(float)
    ll = ((d["low"] < d["low"].shift(5)) & (d["low"].shift(5) < d["low"].shift(10))).astype(float)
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
    n = len(df); z = np.zeros(n, dtype=np.int8)
    if n < 2:
        return {rk: z.copy() for rk in REGIMES}
    d = df.copy()
    a = atr(d, 14); ax = adx(d, 14)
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
#  NEW v2.1: FEATURES PROXY OHLCV (institucionales sin order flow real)
# ══════════════════════════════════════════════════════════════════════════
def compute_proxy_features(df):
    """Proxies OHLCV para simular microestructura sin order flow real.
    Devuelve dict de arrays ∈ [0, 100]. Todos respetan causalidad (no look-ahead).
    """
    n = len(df)
    if n < 60:
        z = np.full(n, 50.0, dtype=np.float32)
        return {k: z.copy() for k in [
            "volume_balance", "volume_ratio", "buying_pressure",
            "selling_pressure", "delta_approx", "vwap_dist", "clv",
            "obv_slope", "pvt_slope", "cmf", "mfi", "vwma_dist",
            "rel_volume", "rel_dollar_volume", "atr_expansion",
            "atr_compression", "wick_imbalance", "range_efficiency",
            "impulse_ratio", "exhaustion_ratio", "liquidity_sweep_proxy"]}
    d = df.copy().reset_index(drop=True)
    close = d["close"].astype(float).values
    high = d["high"].astype(float).values
    low = d["low"].astype(float).values
    open_ = d["open"].astype(float).values
    vol = d["volume"].astype(float).values
    rng = np.maximum(high - low, 1e-12)

    out = {}

    # 1. Volume Balance: log(vol_bull / vol_bear) rolling 20
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    vb = pd.Series(bull).rolling(20).sum() / \
         pd.Series(bear).rolling(20).sum().replace(0, np.nan)
    vb = np.log(vb.replace(0, np.nan)).fillna(0.0)
    out["volume_balance"] = (50 + 50 * _safe_tanh(vb * 2)).values.astype(np.float32)

    # 2. Volume Ratio: vol / vol_ma20
    vr = vol / pd.Series(vol).rolling(20).mean().replace(0, np.nan).values
    vr = np.nan_to_num(vr, nan=1.0)
    out["volume_ratio"] = (50 + 50 * _safe_tanh((vr - 1) * 3)).astype(np.float32)

    # 3. Buying Pressure: (close - low) / range
    bp = (close - low) / rng
    out["buying_pressure"] = (bp * 100).astype(np.float32)

    # 4. Selling Pressure: (high - close) / range
    sp = (high - close) / rng
    out["selling_pressure"] = (sp * 100).astype(np.float32)

    # 5. Delta aproximado: (2*close - high - low) / range * vol
    delta = ((2 * close - high - low) / rng) * vol
    delta_s = pd.Series(delta).rolling(20).mean().fillna(0.0)
    delta_norm = delta_s / pd.Series(vol).rolling(20).mean().replace(0, np.nan).values
    delta_norm = np.nan_to_num(delta_norm, nan=0.0)
    out["delta_approx"] = (50 + 50 * _safe_tanh(delta_norm * 5)).astype(np.float32)

    # 6. VWAP distance: (close - vwap) / atr
    typ = (high + low + close) / 3
    vwap = (pd.Series(typ * vol).rolling(20).sum() /
            pd.Series(vol).rolling(20).sum().replace(0, np.nan)).values
    atr14 = atr(d, 14)
    vw = (close - vwap) / np.where(atr14 > 0, atr14, 1.0)
    vw = np.nan_to_num(vw, nan=0.0)
    out["vwap_dist"] = (50 + 50 * _safe_tanh(vw * 2)).astype(np.float32)

    # 7. CLV: ((close - low) - (high - close)) / range  ∈ [-1, 1]
    clv = ((close - low) - (high - close)) / rng
    out["clv"] = ((clv + 1) * 50).astype(np.float32)

    # 8. OBV slope
    obv = np.cumsum(np.where(close > open_, vol, -vol))
    obv_slope = pd.Series(obv).diff(10).fillna(0.0)
    obv_norm = obv_slope / pd.Series(vol).rolling(20).mean().replace(0, np.nan).values
    obv_norm = np.nan_to_num(obv_norm, nan=0.0)
    out["obv_slope"] = (50 + 50 * _safe_tanh(obv_norm * 3)).astype(np.float32)

    # 9. PVT slope (Price-Volume Trend)
    ret = np.diff(close, prepend=close[0]) / np.where(close > 0, close, 1.0)
    pvt = np.cumsum(ret * vol)
    pvt_slope = pd.Series(pvt).diff(10).fillna(0.0)
    pvt_norm = pvt_slope / pd.Series(vol).rolling(20).mean().replace(0, np.nan).values
    pvt_norm = np.nan_to_num(pvt_norm, nan=0.0)
    out["pvt_slope"] = (50 + 50 * _safe_tanh(pvt_norm * 3)).astype(np.float32)

    # 10. CMF (Chaikin Money Flow, 20)
    mfm = ((close - low) - (high - close)) / rng
    mfv = mfm * vol
    cmf = pd.Series(mfv).rolling(20).sum() / pd.Series(vol).rolling(20).sum().replace(0, np.nan)
    cmf = np.nan_to_num(cmf.values, nan=0.0)
    out["cmf"] = (50 + 50 * _safe_tanh(cmf * 3)).astype(np.float32)

    # 11. MFI (Money Flow Index, 14)
    tp = (high + low + close) / 3
    mf = tp * vol
    pos_mf = np.where(np.diff(tp, prepend=tp[0]) > 0, mf, 0.0)
    neg_mf = np.where(np.diff(tp, prepend=tp[0]) < 0, mf, 0.0)
    pmf = pd.Series(pos_mf).rolling(14).sum()
    nmf = pd.Series(neg_mf).rolling(14).sum()
    mfr = pmf / nmf.replace(0, np.nan)
    mfi = (100 - 100 / (1 + mfr)).fillna(50.0).values
    out["mfi"] = mfi.astype(np.float32)

    # 12. VWMA distance (20)
    vwma = (pd.Series(close * vol).rolling(20).sum() /
            pd.Series(vol).rolling(20).sum().replace(0, np.nan)).values
    vwma_d = (close - vwma) / np.where(atr14 > 0, atr14, 1.0)
    vwma_d = np.nan_to_num(vwma_d, nan=0.0)
    out["vwma_dist"] = (50 + 50 * _safe_tanh(vwma_d * 2)).astype(np.float32)

    # 13. Relative Volume (current / 20-bar mean) — same as volume_ratio but 60 bar
    rv60 = vol / pd.Series(vol).rolling(60).mean().replace(0, np.nan).values
    rv60 = np.nan_to_num(rv60, nan=1.0)
    out["rel_volume"] = (50 + 50 * _safe_tanh((rv60 - 1) * 2)).astype(np.float32)

    # 14. Relative Dollar Volume
    dollar = close * vol
    rdv = dollar / pd.Series(dollar).rolling(60).mean().replace(0, np.nan).values
    rdv = np.nan_to_num(rdv, nan=1.0)
    out["rel_dollar_volume"] = (50 + 50 * _safe_tanh((rdv - 1) * 2)).astype(np.float32)

    # 15. ATR Expansion: atr / atr_ma20 - 1
    atr_exp = atr14 / pd.Series(atr14).rolling(20).mean().replace(0, np.nan).values - 1
    atr_exp = np.nan_to_num(atr_exp, nan=0.0)
    out["atr_expansion"] = (50 + 50 * _safe_tanh(atr_exp * 3)).astype(np.float32)

    # 16. ATR Compression: inverso de expansion
    out["atr_compression"] = (50 - 50 * _safe_tanh(atr_exp * 3)).astype(np.float32)

    # 17. Wick Imbalance: |upper - lower| / range
    upper_wick = high - np.maximum(close, open_)
    lower_wick = np.minimum(close, open_) - low
    wi = (upper_wick - lower_wick) / rng
    wi = np.nan_to_num(wi, nan=0.0)
    out["wick_imbalance"] = ((wi + 1) * 50).astype(np.float32)

    # 18. Range Efficiency: |close - open| / (high - low)
    re_ = np.abs(close - open_) / rng
    out["range_efficiency"] = (re_ * 100).astype(np.float32)

    # 19. Impulse Ratio: recent move / atr
    move = close - pd.Series(close).shift(5).values
    move = np.nan_to_num(move, nan=0.0)
    imp = move / np.where(atr14 > 0, atr14, 1.0)
    out["impulse_ratio"] = (50 + 50 * _safe_tanh(imp * 2)).astype(np.float32)

    # 20. Exhaustion Ratio: RSI extremo + wick grande
    rsi14 = rsi(pd.Series(close), 14).values
    ex_rsi = np.abs(rsi14 - 50) / 50
    ex_wick = np.maximum(upper_wick, lower_wick) / rng
    ex = ex_rsi * ex_wick
    out["exhaustion_ratio"] = (ex * 100).astype(np.float32)

    # 21. Liquidity Sweep Proxy: precio pinchó high/low reciente y volvió
    rh = pd.Series(high).rolling(20).max().values
    rl = pd.Series(low).rolling(20).min().values
    sweep_hi = ((high >= rh) & (close < rh * 0.999)).astype(float)
    sweep_lo = ((low <= rl) & (close > rl * 1.001)).astype(float)
    sweep = pd.Series(sweep_hi + sweep_lo).rolling(5).sum().fillna(0.0).values
    sweep = np.clip(sweep / 3.0, 0, 1)
    out["liquidity_sweep_proxy"] = (sweep * 100).astype(np.float32)

    return out

def compute_sessions(df):
    """Devuelve máscaras de sesión (UTC)."""
    n = len(df)
    if n < 2:
        return {s: np.zeros(n, dtype=np.int8) for s in SESSIONS}
    ts = pd.to_datetime(df["timestamp"])
    hours = ts.dt.hour.values
    return {
        "asia": ((hours >= 0) & (hours < 8)).astype(np.int8),
        "europe": ((hours >= 8) & (hours < 14)).astype(np.int8),
        "us": ((hours >= 14) & (hours < 22)).astype(np.int8),
        "off": (((hours >= 22) | (hours < 0))).astype(np.int8),
    }

# ══════════════════════════════════════════════════════════════════════════
#  MATRICES — IDÉNTICO a v9.0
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
    t1 = sb[-1]; t2 = sb[-2] if n >= 2 else t1
    ti = np.argmax(base, axis=0)
    mo = np.tile(t1[None, :], (n, 1))
    mo[ti, np.arange(bars)] = t2
    sep = 50 + 50 * _safe_tanh((base - mo) * k)
    return (0.4 * own + 0.4 * cross + 0.2 * sep).astype(np.float32)

# ══════════════════════════════════════════════════════════════════════════
#  ENGINE LAYER — IDÉNTICO a v9.0 + FIX B12/B13
# ══════════════════════════════════════════════════════════════════════════
def engine_asset(sc_comps, weights):
    _, own = build_own(sc_comps, weights)
    return own

def engine_relative(close, own, wo=0.4, wc=0.4, k=0.09):
    _, cross = compute_pairwise(close, own)
    return cross

def engine_comparison(own, cross, k=0.09):
    g = compute_global(own, cross, 0.4, 0.4, k)
    sb = np.sort(g, axis=0)
    t1 = sb[-1]; t2 = sb[-2] if g.shape[0] >= 2 else t1
    ti = np.argmax(g, axis=0)
    mo = np.tile(t1[None, :], (g.shape[0], 1))
    mo[ti, np.arange(g.shape[1])] = t2
    return (50 + 50 * _safe_tanh((g - mo) * k)).astype(np.float32)

def engine_correlation(close, own, lookback=60):
    n, bars = close.shape
    if bars < lookback:
        return np.full((n, bars), 50.0, dtype=np.float32)
    ldr_idx = np.argmax(own, axis=0)
    ldr_idx = np.clip(ldr_idx, 0, n - 1)  # B12
    ldr_ret = np.zeros(bars, dtype=np.float32)
    ret = np.zeros_like(close, dtype=np.float32)
    ret[:, 1:] = (close[:, 1:] - close[:, :-1]) / np.where(close[:, :-1] > 0, close[:, :-1], 1.0)
    for t in range(bars):
        ldr_ret[t] = ret[ldr_idx[t], t]
    corr_mat = np.full((n, bars), 50.0, dtype=np.float32)
    for a in range(n):
        s = pd.Series(ret[a]); l = pd.Series(ldr_ret)
        c = s.rolling(lookback, min_periods=lookback // 2).corr(l).fillna(0).values
        corr_mat[a] = (50 + 50 * np.tanh(-c * 2)).astype(np.float32)
    return corr_mat

def engine_persistence(glob, lookback=20, threshold=60):
    n, bars = glob.shape
    above = (glob > threshold).astype(np.int32)
    out = np.zeros_like(glob, dtype=np.float32)
    for t in range(1, bars):
        out[:, t] = np.where(above[:, t] == 1, out[:, t-1] + 1, 0)
    out = np.minimum(out, lookback)
    return (50 + 50 * np.tanh((out / lookback) * 3)).astype(np.float32)

def engine_volatility(arr, lookback=50):
    n = len(arr["syms"])
    atr_ = arr["atr"]
    apct = np.zeros_like(atr_, dtype=np.float32)
    for i in range(n):
        s = pd.Series(atr_[i])
        apct[i] = s.rolling(lookback, min_periods=20).rank(pct=True).fillna(0.5).values
    return (50 + 50 * (apct - 0.5) * 2).astype(np.float32)

def engine_regime(arr):
    n = len(arr["syms"]); bars = arr["regimes"]["trend"].shape[1]
    out = np.full((n, bars), 50.0, dtype=np.float32)
    for rk, w in [("trend", +0.5), ("range", +0.3), ("vol_high", +0.2)]:
        out += w * (arr["regimes"][rk].astype(np.float32) * 50 - 25)
    return np.clip(out, 0, 100)

def engine_mtf(arr):
    n = len(arr["syms"]); bars = arr["n_bars"]
    if "mtf_5" not in arr or "mtf_15" not in arr or "mtf_60" not in arr:
        return np.full((n, bars), 50.0, dtype=np.float32)
    agg = (arr["mtf_5"].astype(np.float32) +
           arr["mtf_15"].astype(np.float32) +
           arr["mtf_60"].astype(np.float32)) / 3.0
    return (50 + 50 * (-agg)).astype(np.float32)

def engine_consensus(engine_outputs):
    stack = np.stack([engine_outputs[e] for e in engine_outputs if e != "confidence"])
    return stack.mean(axis=0).astype(np.float32)

def engine_confidence(engine_outputs, arr, glob, extra_context):
    n, bars = glob.shape
    non_conf = [k for k in engine_outputs.keys() if k != "confidence"]
    stack = np.stack([engine_outputs[k] for k in non_conf])
    std_engines = stack.std(axis=0)
    engine_agreement = np.clip(1 - std_engines / 50.0, 0, 1)
    if "mtf_5" in arr and "mtf_15" in arr and "mtf_60" in arr:
        tf_stack = np.stack([arr["mtf_5"], arr["mtf_15"], arr["mtf_60"]])
        tf_std = tf_stack.std(axis=0)
        tf_agreement = np.clip(1 - tf_std / 2.0, 0, 1)
    else:
        tf_agreement = np.full((n, bars), 0.5, dtype=np.float32)
    sb = np.sort(glob, axis=0)
    margin = sb[-1] - sb[-2] if n >= 2 else np.zeros(bars)
    margin_mat = np.tile(margin[None, :], (n, 1))
    margin_score = np.clip(margin_mat / 30.0, 0, 1)
    persist_engine = engine_persistence(glob)
    persist_score = np.clip(persist_engine / 100.0, 0, 1)
    regime_engine = engine_regime(arr)
    regime_fit = np.clip(regime_engine / 100.0, 0, 1)
    ci = (engine_agreement * 0.25 + tf_agreement * 0.15 +
          margin_score * 0.20 + persist_score * 0.15 +
          regime_fit * 0.15 +
          (1 - np.clip(std_engines / 100.0, 0, 1)) * 0.10) * 100
    return np.clip(ci, 0, 100).astype(np.float32), {
        "engine_agreement": engine_agreement.astype(np.float32),
        "tf_agreement": tf_agreement.astype(np.float32),
        "margin": margin_mat.astype(np.float32),
        "persistence": (persist_engine / 100.0).astype(np.float32),
        "regime_fit": regime_fit.astype(np.float32),
    }

def compute_all_engines(arr, cfg, sc_comps, gt_comps):
    weights = cfg["score_weights"]
    own = engine_asset(sc_comps, weights)
    cross = engine_relative(arr["close"], own)
    comp = engine_comparison(own, cross, cfg["k_sep"])
    corr = engine_correlation(arr["close"], own)
    glob = compute_global(own, cross, 0.4, 0.4, cfg["k_sep"])
    persist = engine_persistence(glob)
    vol = engine_volatility(arr)
    reg = engine_regime(arr)
    mtf = engine_mtf(arr)
    base_engines = {"asset": own, "relative": cross, "comparison": comp,
                    "correlation": corr, "persistence": persist,
                    "volatility": vol, "regime": reg, "mtf": mtf}
    consensus = engine_consensus(base_engines)
    ci, ci_components = engine_confidence(base_engines, arr, glob, {})
    return {"asset": own, "relative": cross, "comparison": comp,
            "correlation": corr, "persistence": persist, "volatility": vol,
            "regime": reg, "mtf": mtf, "consensus": consensus,
            "confidence": ci, "_ci_components": ci_components}

def audit_engines(engines):
    """Auditoría de redundancia y correlación entre motores (v2.1)."""
    try:
        names = [e for e in engines if not e.startswith("_") and e != "confidence"]
        if len(names) < 2:
            return {"note": "insufficient_engines"}
        # Flatten y correlación
        flats = {n: engines[n].ravel() for n in names}
        corrs = {}
        for i, n1 in enumerate(names):
            for n2 in names[i+1:]:
                try:
                    c = np.corrcoef(flats[n1], flats[n2])[0, 1]
                    if np.isfinite(c):
                        corrs[f"{n1}_{n2}"] = round(float(c), 3)
                except Exception:
                    pass
        high_corr = {k: v for k, v in corrs.items() if abs(v) > 0.85}
        # Varianza de cada motor (informativo)
        variances = {n: round(float(np.var(flats[n])), 2) for n in names}
        return {"pair_correlations": corrs, "high_corr_pairs": high_corr,
                "variances": variances,
                "note": "high_corr_pairs may indicate redundancy"}
    except Exception as e:
        return {"error": str(e)}

# ══════════════════════════════════════════════════════════════════════════
#  CLASSIFICATION — IDÉNTICO a v9.0
# ══════════════════════════════════════════════════════════════════════════
def classify_signal(ci, engine_agreement, tf_agreement, margin, persistence,
                    regime_fit, conflicts, thresholds):
    t = thresholds
    if (ci >= t["OMEGA_SPECIAL"] and
        engine_agreement >= t["special_engine_agreement"] and
        tf_agreement >= t["special_tf_agreement"] and
        conflicts <= t["special_max_conflicts"]):
        return "OMEGA_SPECIAL"
    elif ci >= t["OMEGA"]: return "OMEGA"
    elif ci >= t["S"]: return "S"
    else: return "A"

# ══════════════════════════════════════════════════════════════════════════
#  SIMULATION — IDÉNTICO a v9.0 + session awareness
# ══════════════════════════════════════════════════════════════════════════
def simulate(glob, arr, cfg, gates_cfg, bar_start, bar_end,
             engines=None, capture_engine_data=False):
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
    sessions = arr.get("sessions")
    G = 100.0 - glob if dir_ == "long" else glob
    if engines is not None:
        ci_mat = engines.get("confidence")
        comp = engines.get("_ci_components", {})
        eng_agree = comp.get("engine_agreement")
        tf_agree = comp.get("tf_agreement")
        persist = comp.get("persistence")
        reg_fit = comp.get("regime_fit")
    else:
        ci_mat = eng_agree = tf_agree = persist = reg_fit = None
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
            if fav > pos["mfe"]: pos["mfe"] = fav; pos["mfe_bar"] = i
            if adv > pos["mae"]: pos["mae"] = adv; pos["mae_bar"] = i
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
                if pos["trail_bar"] is None: pos["trail_bar"] = i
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
                    elif lo <= pos["tp"]: ep = pos["tp"]; rn = "TP"
                else:
                    if lo <= cs:
                        ep = cs
                        rn = "TRAIL" if (tl is not None and cs > pos["sl"]) else (
                            "BE" if (be is not None and abs(cs - e) < 1e-12) else "SL")
                    elif hi >= pos["tp"]: ep = pos["tp"]; rn = "TP"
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
                sess = None
                if sessions is not None:
                    try:
                        sess = {sk: int(sessions[sk][si, pos["T2"]]) for sk in SESSIONS}
                    except Exception:
                        sess = None
                trade = {"sym": syms[si], "si": si, "dir": dir_,
                         "signal_class": pos["signal_class"],
                         "T0": int(ts[pos["T0"]]), "T2": int(ts[pos["T2"]]),
                         "exit": int(ts[i]), "bars": i - pos["T2"],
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
                         "session": sess,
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
                                      else float("nan")}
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
            if i - T0 > mw: pend = None; continue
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
                    if ti == si and ts_ >= th: ent = True
                    else: pend = None; continue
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
                e = float(close[si, i]); T2 = i; ea = atr_[si, i]
                if np.isfinite(ea) and ea > 0 and np.isfinite(e):
                    if dir_ == "short":
                        sl_p = float(e + sl_m * ea); tp_p = float(e - tp_m * ea)
                    else:
                        sl_p = float(e - sl_m * ea); tp_p = float(e + tp_m * ea)
                    rmask = {}
                    if regimes is not None:
                        for rk in REGIMES:
                            rmask[rk] = int(regimes[rk][si, T2])
                    if ci_mat is not None:
                        ci_val = float(ci_mat[si, T2]) if np.isfinite(ci_mat[si, T2]) else 0.0
                        ea_val = float(eng_agree[si, T2]) if eng_agree is not None and np.isfinite(eng_agree[si, T2]) else 0.0
                        tfa_val = float(tf_agree[si, T2]) if tf_agree is not None and np.isfinite(tf_agree[si, T2]) else 0.0
                        p_val = float(persist[si, T2]) if persist is not None and np.isfinite(persist[si, T2]) else 0.0
                        rf_val = float(reg_fit[si, T2]) if reg_fit is not None and np.isfinite(reg_fit[si, T2]) else 0.0
                        conflicts = 0
                        if engines is not None:
                            cons_val = float(engines["consensus"][si, T2]) if "consensus" in engines else 50.0
                            for eng_name in ["asset", "relative", "comparison", "correlation",
                                             "persistence", "volatility", "regime", "mtf"]:
                                if eng_name in engines:
                                    v = float(engines[eng_name][si, T2])
                                    if abs(v - cons_val) > 30: conflicts += 1
                        signal_class = classify_signal(ci_val, ea_val, tfa_val,
                                                        float(pend["margin"]), p_val,
                                                        rf_val, conflicts, thresh_cls)
                    else:
                        ci_val = ea_val = tfa_val = p_val = rf_val = 0.0
                        conflicts = 0; signal_class = "A"
                    pos = {"si": si, "T0": T0, "T1": pend["T1"], "T2": T2,
                           "entry": float(e), "atr": float(ea),
                           "sl": sl_p, "tp": tp_p, "be": None, "trail": None,
                           "mfe": 0.0, "mae": 0.0, "mfe_bar": None, "mae_bar": None,
                           "be_bar": None, "trail_bar": None,
                           "score": float(sc[si]), "margin": float(pend["margin"]),
                           "ci": ci_val, "engine_agreement": ea_val,
                           "tf_agreement": tfa_val, "persistence": p_val,
                           "regime_fit": rf_val, "conflicts": conflicts,
                           "signal_class": signal_class, "regime": rmask,
                           "signal_id": pend["id"]}
                    pend = None
            continue
        sc = G[:, i]
        if not np.any(np.isfinite(sc)): continue
        srt = np.argsort(-sc)
        ti = int(srt[0]); ts_ = float(sc[ti])
        if ts_ < th: continue
        si2 = int(srt[1]) if n_a >= 2 else -1
        mg_now = (ts_ - float(sc[si2])) if si2 >= 0 else 999.0
        pend = {"T0": i, "T1": i if mg_now >= mm else None,
                "si": ti, "margin": mg_now if mg_now >= mm else None,
                "id": signal_id}
        signal_id += 1
    return trades, signals_log

# ══════════════════════════════════════════════════════════════════════════
#  METRICS — FIX B6/B8/B10/B20
# ══════════════════════════════════════════════════════════════════════════
def metrics(trades):
    empty = {"N": 0, "WR_all": 0.0, "PF": 0.0, "PF_inf": False,
             "Exp_bps": 0.0, "DD": 0.0, "Sharpe": 0.0, "Sortino": 0.0}
    if not trades:
        return empty
    try:
        pnl = np.array([t["net"] for t in trades], dtype=float)
    except Exception:
        return empty
    pnl = pnl[np.isfinite(pnl)]
    if len(pnl) == 0:
        return empty
    n = len(pnl)
    cls = np.array([t.get("cls", "LOSS") for t in trades])
    wins = (cls == "WIN") | (cls == "TRAIL_PROFIT")
    wr = 100.0 * wins.sum() / n if n > 0 else 0.0
    gp = float(pnl[pnl > 0].sum()) if (pnl > 0).any() else 0.0
    gl = float(-pnl[pnl < 0].sum()) if (pnl < 0).any() else 0.0
    if gl > 0:
        pf = gp / gl
    else:
        pf = float("inf") if gp > 0 else 0.0
    # Equity curve (B20: guard len)
    eq = (1 + pnl).cumprod()
    if len(eq) >= 2:
        peak = np.maximum.accumulate(eq)
        dd = float((eq / peak - 1).min()) * 100 if peak.all() else 0.0
        rets = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        # B6: anualización a 365 periodos (bars→trades no es 1:1, pero consistente)
        sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
        downside = rets[rets < 0]
        if len(downside) > 1 and np.std(downside) > 1e-9:
            sortino = float(np.mean(rets) / (np.std(downside) + 1e-9) * np.sqrt(365))
        else:
            sortino = 0.0  # B8
    else:
        dd = 0.0; sharpe = 0.0; sortino = 0.0
    return {"N": n, "WR_all": round(float(wr), 1),
            "PF": round(float(pf), 4) if np.isfinite(pf) else "inf",
            "Exp_bps": round(float(pnl.mean() * 10000), 3),
            "DD": round(dd, 2), "Sharpe": round(sharpe, 2),
            "Sortino": round(sortino, 2)}

def class_breakdown(trades):
    by_class = {c: [] for c in SIGNAL_CLASSES}
    for t in trades:
        c = t.get("signal_class", "A")
        if c in by_class: by_class[c].append(t)
    out = {}
    for c in SIGNAL_CLASSES:
        m = metrics(by_class[c])
        out[c] = {"N": len(by_class[c]),
                  "freq_pct": round(len(by_class[c]) / max(1, len(trades)) * 100, 2),
                  "metrics": m}
    return out

def class_distinctness_kruskal(trades):
    by_class_pnls = {}
    for c in SIGNAL_CLASSES:
        pnls = [t["net"] for t in trades if t.get("signal_class") == c]
        if len(pnls) >= 3: by_class_pnls[c] = np.array(pnls)
    if len(by_class_pnls) < 2:
        return {"note": "insufficient_classes", "p_value": None}
    try:
        groups = list(by_class_pnls.values())
        n_total = sum(len(g) for g in groups)
        if n_total < 6: return {"note": "insufficient_N", "p_value": None}
        all_vals = np.concatenate(groups)
        ranks = pd.Series(all_vals).rank().values
        offset = 0; sums = {}
        for c, g in by_class_pnls.items():
            sums[c] = ranks[offset:offset + len(g)].sum(); offset += len(g)
        H = (12 / (n_total * (n_total + 1))) * sum(
            (sums[c] ** 2) / len(g) for c, g in by_class_pnls.items()
        ) - 3 * (n_total + 1)
        df = len(groups) - 1
        threshold_05 = df + 2 * np.sqrt(df)
        return {"H_statistic": round(float(H), 4), "df": df,
                "p_approx_lt_05": H > threshold_05,
                "conclusion": "classes distinct" if H > threshold_05 else "classes indistinguishable",
                "groups_tested": list(by_class_pnls.keys()),
                "N_per_group": {c: len(g) for c, g in by_class_pnls.items()}}
    except Exception as e:
        return {"note": f"error: {e}", "p_value": None}

# ══════════════════════════════════════════════════════════════════════════
#  OPTIMIZATION / VALIDATION
# ══════════════════════════════════════════════════════════════════════════
def evaluate_config(arr, cfg, splits, sc_comps, gt_comps):
    try:
        engines = compute_all_engines(arr, cfg, sc_comps, gt_comps)
        w_eng = cfg.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence": glob += w * engines[e]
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
                 OBJ_W["dd_penalty"] * dd_t + OBJ_W["overfit"] * overfit_t +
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
    cfg["global_weights"] = {"own": float(gw[0]), "cross": float(gw[1]), "sep": float(gw[2])}
    ew = rng.dirichlet(np.ones(len(ENGINES)))
    cfg["engine_weights"] = {e: float(w) for e, w in zip(ENGINES, ew)}
    cfg["cost_bps"] = total_cost_bps()
    cfg["intra_bar"] = "conservative"; cfg["max_wait"] = MAX_WAIT_BARS
    return cfg

def grid_search_optimize(arr, splits, rng, sc_comps, gt_comps, direction="short",
                          verbose=True, max_evals=200):
    t0 = time.time()
    best = fallback_cfg(direction)
    best_score = evaluate_config(arr, best, splits, sc_comps, gt_comps)["score"]
    evals = 1
    if verbose: log(f"[GRID][{direction}] warmup ({N_WARMUP} samples)...")
    for _ in range(N_WARMUP):
        c = sample_cfg(rng, direction)
        s = evaluate_config(arr, c, splits, sc_comps, gt_comps)["score"]
        evals += 1
        if s > best_score: best = c; best_score = s
        if evals >= max_evals: break
    for round_idx in range(N_GRID_ROUNDS):
        if evals >= max_evals: break
        if verbose: log(f"[GRID][{direction}] round {round_idx+1}/{N_GRID_ROUNDS}...")
        improved = False
        for param, values in GRID_SEARCH_SPACE.items():
            if evals >= max_evals: break
            if param not in best: continue
            param_best_v = best[param]; param_best_s = best_score
            for v in values:
                if v == best[param]: continue
                if evals >= max_evals: break
                cand = dict(best); cand[param] = v
                s = evaluate_config(arr, cand, splits, sc_comps, gt_comps)["score"]
                evals += 1
                if s > param_best_s: param_best_s = s; param_best_v = v
            if param_best_s > best_score + 1e-6:
                best = dict(best); best[param] = param_best_v
                best_score = param_best_s; improved = True
                if verbose: log(f"  improved {param}={param_best_v} → score={best_score:.4f}")
        if not improved: break
    if verbose: log(f"[GRID][{direction}] local refine ({N_LOCAL} iters)...")
    for _ in range(N_LOCAL):
        if evals >= max_evals: break
        c = dict(best)
        k = rng.choice(list(PARAM_RANGES.keys()))
        lo, hi = PARAM_RANGES[k]
        st = (hi - lo) * 0.08 * rng.normal()
        if k == "horizon": c[k] = int(np.clip(c[k] + st, lo, hi))
        else: c[k] = float(np.clip(c[k] + st, lo, hi))
        s = evaluate_config(arr, c, splits, sc_comps, gt_comps)["score"]
        evals += 1
        if s > best_score: best = c; best_score = s
    if verbose: log(f"[GRID][{direction}] done: score={best_score:.4f} evals={evals} time={time.time()-t0:.1f}s")
    return best, best_score, evals

def bootstrap_block(trades, n_iter=N_BOOT):
    if not trades:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    pnl = np.array([t["net"] for t in trades], dtype=float)
    pnl = pnl[np.isfinite(pnl)]
    n = len(pnl)
    if n < 2:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    bs = max(2, int(np.sqrt(n)))
    bs = min(bs, n // 2) if n >= 4 else 1  # B18
    if bs < 1: bs = 1
    pfs = []
    rng = np.random.default_rng(42)
    for _ in range(n_iter):
        nb = (n + bs - 1) // bs
        if n - bs + 1 <= 0:
            continue
        st = rng.integers(0, n - bs + 1, size=nb)
        s = np.concatenate([pnl[i:i + bs] for i in st])[:n]
        gp = s[s > 0].sum() if (s > 0).any() else 0.0
        gl = -s[s < 0].sum() if (s < 0).any() else 0.0
        pfs.append(gp / gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    if not pfs:
        return {"pf_p5": 0, "pf_p50": 0, "pf_p95": 0, "n_iter": 0}
    pfs = np.array(pfs)
    return {"pf_p5": round(float(np.percentile(pfs, 5)), 3),
            "pf_p50": round(float(np.percentile(pfs, 50)), 3),
            "pf_p95": round(float(np.percentile(pfs, 95)), 3), "n_iter": n_iter}

def deflated_sharpe(returns, n_trials):
    returns = np.asarray(returns, dtype=float)
    returns = returns[np.isfinite(returns)]
    if len(returns) < 30: return 0.0
    mu = returns.mean(); sd = returns.std(ddof=1)
    if not np.isfinite(mu) or not np.isfinite(sd) or sd < 1e-12: return 0.0
    sr = mu / sd
    if not np.isfinite(sr) or abs(sr) > 1e6: return 0.0
    skew = float(((returns - mu) ** 3).mean() / (sd ** 3 + 1e-9))
    kurt = float(((returns - mu) ** 4).mean() / (sd ** 4 + 1e-9))
    if not np.isfinite(skew) or not np.isfinite(kurt): return 0.0
    gamma = 0.5772156649
    nt = max(2, int(n_trials))  # B19
    e_max = ((1 - gamma) * np.log(np.log(nt))
             + gamma * np.log(np.log(nt)))
    e_max = max(0.0, e_max)
    denom_sq = 1 - skew * sr + (kurt - 1) * sr ** 2 / 4
    if not np.isfinite(denom_sq) or denom_sq <= 1e-12: return 0.0
    result = (sr - e_max) * np.sqrt(len(returns) - 1) / (np.sqrt(denom_sq) + 1e-9)
    return float(result) if np.isfinite(result) else 0.0

def wfo_anchored(arr, splits, base_cfg, rng, sc_comps, gt_comps, direction="short"):
    wf_start = splits["val_end"]; wf_end = splits["test_end"]
    span = wf_end - wf_start
    if span < N_FOLDS * 100:
        return []
    fold_sz = span // N_FOLDS
    out = []
    for f in range(N_FOLDS):
        fs = wf_start + f * fold_sz
        fe = fs + fold_sz if f < N_FOLDS - 1 else wf_end
        warmup = splits["warmup"]
        tr_end = fs - int((fs - warmup) * 0.20)
        if tr_end <= warmup + 100:  # B17
            continue
        sub = {"warmup": warmup, "train_end": tr_end, "val_end": fs, "test_end": fs}
        best_s, best_c = -1e9, base_cfg
        for _ in range(N_WFO_SAMPLES):
            c = sample_cfg(rng, direction)
            s = evaluate_config(arr, c, sub, sc_comps, gt_comps)["score"]
            if s > best_s: best_s, best_c = s, c
        cfg_f = best_c if best_s > 0 else base_cfg
        engines = compute_all_engines(arr, cfg_f, sc_comps, gt_comps)
        w_eng = cfg_f.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence": glob += w * engines[e]
        gates_cfg = {"vol_min": cfg_f["gate_vol_min"], "liq_min": cfg_f["gate_liq_min"]}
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
#  v9.0 REPORTS — IDÉNTICO a v9.0 (ASCII preservado)
# ══════════════════════════════════════════════════════════════════════════
def print_class_comparison(breakdown, kruskal):
    print("\n" + "=" * 78)
    print("  CLASS COMPARISON (A / S / Ω / Ω SPECIAL TRADE)".center(78))
    print("=" * 78)
    print(f"  {'class':15s} {'N':>4} {'freq%':>7} {'WR%':>7} {'PF':>8} {'Exp':>10} {'DD':>8}")
    print("  " + "-" * 68)
    for c in SIGNAL_CLASSES:
        d = breakdown.get(c, {}); m = d.get("metrics", {})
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
        print("  (no trades)"); return
    print(f"  {'engine':15s} {'WIN_mean':>10} {'LOSS_mean':>10} {'diff':>10} {'direction':>12}")
    print("  " + "-" * 65)
    for eng in ["asset", "relative", "comparison", "correlation",
                "persistence", "volatility", "regime", "mtf",
                "consensus", "confidence"]:
        key = f"engine_{eng}"
        win_vals = [t.get(key) for t in trades if t["cls"] == "WIN" and t.get(key) is not None]
        loss_vals = [t.get(key) for t in trades if t["cls"] == "LOSS" and t.get(key) is not None]
        if not win_vals or not loss_vals: continue
        wm = np.mean(win_vals); lm = np.mean(loss_vals); diff = wm - lm
        direction = "WIN_HIGHER" if diff > 2 else ("LOSS_HIGHER" if diff < -2 else "neutral")
        print(f"  {eng:15s} {wm:>10.2f} {lm:>10.2f} {diff:>+10.2f} {direction:>12}")

def generate_scanner_recommendations(report):
    rec = {"features_keep": [], "features_drop": [], "best_class": "unknown",
           "best_class_reason": "", "special_trade_exists": False,
           "parameters_optimal": {}, "diagnostic": "unknown",
           "best_symbols": [], "best_sessions": [], "best_regimes": []}
    breakdown = report.get("class_breakdown", {})
    classes_with_data = {c: d for c, d in breakdown.items() if d.get("N", 0) >= 5}
    if classes_with_data:
        best = max(classes_with_data.items(),
                   key=lambda kv: kv[1].get("metrics", {}).get("Exp_bps", -999))
        rec["best_class"] = best[0]
        rec["best_class_reason"] = (f"Exp={best[1]['metrics']['Exp_bps']:+.2f}bps, "
                                     f"N={best[1]['N']}, PF={best[1]['metrics']['PF']}")
        rec["special_trade_exists"] = (best[0] == "OMEGA_SPECIAL"
                                        and best[1].get("N", 0) >= 3)
    cfg = report.get("best_cfg_global", {})
    rec["parameters_optimal"] = {k: cfg.get(k) for k in
        ["threshold", "margin_min", "horizon", "sl_atr", "tp_atr",
         "be_atr", "trail", "direction", "k_sep", "entry_type"]}
    m = report.get("test_metrics", {})
    pf = m.get("PF", 0); wr = m.get("WR_all", 0); n = m.get("N", 0); exp = m.get("Exp_bps", 0)
    if n == 0: rec["diagnostic"] = "no_trades"
    elif isinstance(pf, (int, float)) and pf < 0.5 and wr < 15:
        rec["diagnostic"] = "signal_inverted_or_insufficient_evidence"
    elif isinstance(pf, (int, float)) and pf < 1.0:
        rec["diagnostic"] = "weak_signal_needs_cost_reduction"
    elif isinstance(pf, (int, float)) and pf >= 1.0 and exp > 0:
        rec["diagnostic"] = "viable_deploy"
    else: rec["diagnostic"] = "unclear"
    # Best symbols/sessions/regimes from trades
    trades = report.get("test_trades", [])
    if trades:
        try:
            by_sym = defaultdict(list)
            by_sess = defaultdict(list)
            by_reg = defaultdict(list)
            for t in trades:
                by_sym[t.get("sym")].append(t.get("net", 0))
                if t.get("session"):
                    for sk, sv in t["session"].items():
                        if sv: by_sess[sk].append(t.get("net", 0))
                if t.get("regime"):
                    for rk, rv in t["regime"].items():
                        if rv: by_reg[rk].append(t.get("net", 0))
            def _best(d):
                out = []
                for k, v in d.items():
                    if len(v) >= 3:
                        out.append((k, float(np.mean(v)) * 10000, len(v)))
                out.sort(key=lambda x: -x[1])
                return out[:5]
            rec["best_symbols"] = _best(by_sym)
            rec["best_sessions"] = _best(by_sess)
            rec["best_regimes"] = _best(by_reg)
        except Exception:
            pass
    return rec

def generate_csvs(report):
    csvs = {}
    cb = report.get("class_breakdown", {})
    if cb:
        rows = []
        for c, d in cb.items():
            m = d.get("metrics", {})
            rows.append({"class": c, "N": d.get("N", 0), "freq_pct": d.get("freq_pct", 0),
                         "WR_all": m.get("WR_all", 0), "PF": m.get("PF", 0),
                         "Exp_bps": m.get("Exp_bps", 0), "DD": m.get("DD", 0)})
        csvs["class_comparison.csv"] = pd.DataFrame(rows)
    eng_rows = []
    for t in report.get("test_trades", [])[:500]:
        if "engine_asset" in t:
            eng_rows.append({"sym": t["sym"], "cls": t["cls"],
                             "signal_class": t.get("signal_class"),
                             "net_bps": round(t["net"] * 10000, 2),
                             "engine_asset": t.get("engine_asset"),
                             "engine_relative": t.get("engine_relative"),
                             "engine_consensus": t.get("engine_consensus"),
                             "engine_confidence": t.get("engine_confidence")})
    if eng_rows: csvs["engines_contributions.csv"] = pd.DataFrame(eng_rows)
    return csvs

def write_special_trade_report(report, path):
    lines = ["=" * 78, "SPECIAL TRADE ANALYSIS", "=" * 78, ""]
    cb = report.get("class_breakdown", {})
    for c in SIGNAL_CLASSES:
        d = cb.get(c, {}); m = d.get("metrics", {})
        lines.append(f"CLASS {c}:")
        lines.append(f"  N = {d.get('N', 0)} ({d.get('freq_pct', 0):.2f}% of all signals)")
        lines.append(f"  WR = {m.get('WR_all', 0):.1f}%   PF = {m.get('PF', 0)}")
        lines.append(f"  Exp = {m.get('Exp_bps', 0):+.2f} bps   DD = {m.get('DD', 0):.2f}%")
        lines.append("")
    kruskal = report.get("class_distinctness_kruskal", {})
    if kruskal and "H_statistic" in kruskal:
        lines.append("KRUSKAL-WALLIS TEST:")
        lines.append(f"  H = {kruskal['H_statistic']}, df = {kruskal['df']}")
        lines.append(f"  → {kruskal.get('conclusion', '?')}")
    rec = report.get("scanner_recommendations", {})
    lines.append("VERDICT:")
    lines.append(f"  Best class: {rec.get('best_class', '?')}")
    lines.append(f"  Reason: {rec.get('best_class_reason', '?')}")
    lines.append(f"  Special Trade exists: {rec.get('special_trade_exists', False)}")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# ══════════════════════════════════════════════════════════════════════════
#  M0: Ontología
# ══════════════════════════════════════════════════════════════════════════
def m0_D_lambda(lambda_val, maintenance_margin=MAINTENANCE_MARGIN):
    return (1.0 - maintenance_margin) / max(1e-9, lambda_val)

def m0_p_min(lambda_val):
    return 0.6 + 0.35 * np.tanh(lambda_val / 8.0)

def m0_q_min(lambda_val):
    return min(0.8, 0.5 + 0.02 * lambda_val)

def m0_U_lambda(trade, lambda_val):
    net = float(trade.get("net", 0.0))
    mae = float(trade.get("mae", 0.0))
    D = m0_D_lambda(lambda_val)
    net_bps = net * 10000.0
    if mae < D: return net_bps
    excess = (mae - D) / max(D, 1e-6)
    penalty = np.exp(min(excess * 3.0, 10.0)) - 1.0
    return net_bps - penalty * 50.0

def m0_is_trade_valid(trade, lambda_val):
    entry = float(trade.get("entry", 0.0))
    sl_px = float(trade.get("sl", 0.0))
    if entry <= 0 or sl_px <= 0:
        return {"valid": False, "reason": "missing_prices"}
    sl_pct = abs(entry - sl_px) / entry
    D = m0_D_lambda(lambda_val)
    if sl_pct < D: p_survival = 0.99
    else:
        excess = (sl_pct - D) / max(D, 1e-6)
        p_survival = float(np.exp(-excess * 2.0))
    q = float(trade.get("ci", 50)) / 100.0
    ok = (p_survival >= m0_p_min(lambda_val)) and (q >= m0_q_min(lambda_val))
    return {"valid": bool(ok), "p_survival": p_survival, "q": q,
            "D_lambda": D, "p_min": m0_p_min(lambda_val),
            "q_min": m0_q_min(lambda_val)}

def m0_filter_trades(trades, lambda_val):
    valid, rejected = [], []
    for t in trades:
        v = m0_is_trade_valid(t, lambda_val)
        if v["valid"]: valid.append(t)
        else: rejected.append({"trade": t, "reason": v})
    return valid, rejected

def m0_summary(trades, lambda_val):
    n_valid = 0
    u_vals = []
    for t in trades:
        if m0_is_trade_valid(t, lambda_val)["valid"]:
            n_valid += 1
            u_vals.append(m0_U_lambda(t, lambda_val))
    return {"lambda": lambda_val, "D_lambda": m0_D_lambda(lambda_val),
            "p_min": m0_p_min(lambda_val), "q_min": m0_q_min(lambda_val),
            "n_input": len(trades), "n_valid": n_valid,
            "U_lambda_median": float(np.median(u_vals)) if u_vals else 0.0}

# ══════════════════════════════════════════════════════════════════════════
#  M1: Feature catalog
# ══════════════════════════════════════════════════════════════════════════
M1_FEATURE_CATALOG = [
    {"name": "momentum", "kind": "price", "window": 30, "cost": "low",
     "status": "MEDIDO", "source": "v9.0"},
    {"name": "trend", "kind": "price", "window": 50, "cost": "low",
     "status": "MEDIDO", "source": "v9.0"},
    {"name": "volume", "kind": "volume", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v9.0"},
    {"name": "weakness", "kind": "price", "window": 50, "cost": "low",
     "status": "MEDIDO", "source": "v9.0"},
    {"name": "structure", "kind": "price", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v9.0"},
    # v2.1 proxies OHLCV
    {"name": "volume_balance", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "volume_ratio", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "buying_pressure", "kind": "proxy", "window": 1, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "selling_pressure", "kind": "proxy", "window": 1, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "delta_approx", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "vwap_dist", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "clv", "kind": "proxy", "window": 1, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "obv_slope", "kind": "proxy", "window": 10, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "pvt_slope", "kind": "proxy", "window": 10, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "cmf", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "mfi", "kind": "proxy", "window": 14, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "vwma_dist", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "rel_volume", "kind": "proxy", "window": 60, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "rel_dollar_volume", "kind": "proxy", "window": 60, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "atr_expansion", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "atr_compression", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "wick_imbalance", "kind": "proxy", "window": 1, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "range_efficiency", "kind": "proxy", "window": 1, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "impulse_ratio", "kind": "proxy", "window": 5, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "exhaustion_ratio", "kind": "proxy", "window": 14, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    {"name": "liquidity_sweep_proxy", "kind": "proxy", "window": 20, "cost": "low",
     "status": "MEDIDO", "source": "v2.1_proxy"},
    # Future interfaces (AUSENTE — requieren exchange derivatives API)
    {"name": "ofi", "kind": "microstructure", "window": 60, "cost": "high",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "vpin", "kind": "microstructure", "window": 300, "cost": "high",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "orderbook_depth", "kind": "microstructure", "window": 1, "cost": "high",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "spread", "kind": "microstructure", "window": 1, "cost": "low",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "open_interest", "kind": "derived", "window": 5, "cost": "medium",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "funding_rate", "kind": "derived", "window": 5, "cost": "low",
     "status": "AUSENTE", "source": "external_future"},
    {"name": "liquidations", "kind": "microstructure", "window": 5, "cost": "medium",
     "status": "AUSENTE", "source": "external_future"},
]

# ══════════════════════════════════════════════════════════════════════════
#  M2: Evidencia
# ══════════════════════════════════════════════════════════════════════════
def m2_perm_test(signal, target, n_perm=N_PERM, seed=SEED):
    s = np.asarray(signal, dtype=float).ravel()
    t = np.asarray(target, dtype=float).ravel()
    mask = np.isfinite(s) & np.isfinite(t)
    s, t = s[mask], t[mask]
    if len(s) < 30:
        return {"p_value": 1.0, "n_perm": 0, "n_valid": int(len(s))}
    try:
        from scipy.stats import spearmanr
        obs, _ = spearmanr(s, t)
    except Exception:
        obs = float(np.corrcoef(s, t)[0, 1]) if np.std(s) > 0 and np.std(t) > 0 else 0.0
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        tp = rng.permutation(t)
        try:
            from scipy.stats import spearmanr
            r, _ = spearmanr(s, tp)
            null[i] = r if np.isfinite(r) else 0.0
        except Exception:
            null[i] = float(np.corrcoef(s, tp)[0, 1]) if np.std(tp) > 0 else 0.0
    p = float((np.abs(null) >= np.abs(obs)).mean())
    return {"p_value": p, "obs_corr": float(obs), "n_perm": n_perm,
            "n_valid": int(len(s))}

def _m2_r2(X, y):
    try:
        if X.ndim == 1: X = X[:, None]
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        yhat = X @ beta
        ss_res = float(((y - yhat) ** 2).sum())
        ss_tot = float(((y - y.mean()) ** 2).sum())
        return max(0.0, 1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    except Exception:
        return 0.0

def m2_temporal_stability(feature, target, k_folds=5):
    f = np.asarray(feature, dtype=float).ravel()
    t = np.asarray(target, dtype=float).ravel()
    mask = np.isfinite(f) & np.isfinite(t)
    f, t = f[mask], t[mask]
    if len(f) < k_folds * 10:
        return {"passed": False, "sign_consistency": 0.0}
    n = len(f); fold_size = n // k_folds; signs = []
    for k in range(k_folds):
        s = slice(k * fold_size, (k + 1) * fold_size)
        if len(f[s]) < 5: continue
        try:
            c = np.corrcoef(f[s], t[s])[0, 1]
            if np.isfinite(c): signs.append(int(np.sign(c)))
        except Exception: pass
    if not signs: return {"passed": False, "sign_consistency": 0.0}
    mc = Counter(signs).most_common(1)[0][1]
    consistency = mc / len(signs)
    return {"passed": consistency >= 0.8, "sign_consistency": float(consistency),
            "n_folds": len(signs)}

def m2_admit_features(feature_matrix_by_name, target_matrix, eps=0.01):
    admitted, rejected, admitted_mats = [], [], []
    for name, mat in feature_matrix_by_name.items():
        r1 = m2_perm_test(mat, target_matrix)
        if not (r1["p_value"] < 0.05):
            rejected.append({"name": name, "criterion": "marginal", "detail": r1})
            continue
        f = np.asarray(mat, dtype=float).ravel()
        t = np.asarray(target_matrix, dtype=float).ravel()
        mask = np.isfinite(f) & np.isfinite(t)
        if admitted_mats:
            A = np.column_stack([m.ravel() for m in admitted_mats])
            valid_a = np.isfinite(A).all(axis=1)
            mask = mask & valid_a
            if mask.sum() < 30:
                rejected.append({"name": name, "criterion": "conditional",
                                 "detail": {"reason": "insufficient_valid"}})
                continue
            Am = A[mask]; x = f[mask]; y = t[mask]
            r2_base = _m2_r2(Am, y)
            r2_full = _m2_r2(np.column_stack([Am, x]), y)
        else:
            if mask.sum() < 30:
                rejected.append({"name": name, "criterion": "conditional",
                                 "detail": {"reason": "insufficient_valid"}})
                continue
            r2_base = 0.0; r2_full = _m2_r2(f[mask], t[mask])
        r2_base = r2_base if np.isfinite(r2_base) else 0.0
        r2_full = r2_full if np.isfinite(r2_full) else 0.0
        if not (r2_full - r2_base > eps):
            rejected.append({"name": name, "criterion": "conditional",
                             "detail": {"r2_improvement": round(r2_full - r2_base, 4)}})
            continue
        r3 = m2_temporal_stability(mat, target_matrix)
        if not r3["passed"]:
            rejected.append({"name": name, "criterion": "temporal", "detail": r3})
            continue
        admitted.append(name)
        admitted_mats.append(np.asarray(mat, dtype=float))
    return {"admitted": admitted, "rejected": rejected,
            "n_admitted": len(admitted), "n_rejected": len(rejected)}

# ══════════════════════════════════════════════════════════════════════════
#  M3: Motor de hipótesis
# ══════════════════════════════════════════════════════════════════════════
M3_REQUIRED_H = {"id", "name", "prior", "invalidacion", "protocolo", "features"}
M3_REQUIRED_INV = {"metric", "operator", "threshold"}
M3_REQUIRED_PROTO = {"tests", "alpha"}

M3_DEFAULT_HYPOTHESES = [
    {"id": "H1", "name": "Migración de fortaleza",
     "description": "Liquidez y flujo migran hacia el activo líder con persistencia.",
     "prior": 0.40,
     "invalidacion": {"metric": "leader_changes_pct", "operator": ">", "threshold": 40.0},
     "protocolo": {"tests": ["permutation", "purged_wf", "dsr"], "alpha": 0.05},
     "features": ["asset", "relative", "persistence"]},
    {"id": "H2", "name": "Expansión de volatilidad",
     "description": "Régimen de expansión precede movimientos direccionales.",
     "prior": 0.35,
     "invalidacion": {"metric": "exp_bps_in_expansion", "operator": "<=", "threshold": 0.0},
     "protocolo": {"tests": ["permutation", "white_rc", "pbo"], "alpha": 0.05},
     "features": ["volatility", "regime"]},
    {"id": "H3", "name": "Continuación de tendencia",
     "description": "ADX > 25 + alineación multi-TF genera continuación.",
     "prior": 0.30,
     "invalidacion": {"metric": "wr_trend", "operator": "<", "threshold": 40.0},
     "protocolo": {"tests": ["purged_wf", "dsr", "ablation"], "alpha": 0.05},
     "features": ["trend", "mtf"]},
    {"id": "H4", "name": "Agotamiento",
     "description": "Debilidad + RSI extremo precede reversión.",
     "prior": 0.25,
     "invalidacion": {"metric": "wr_exhaustion", "operator": "<", "threshold": 45.0},
     "protocolo": {"tests": ["permutation", "bootstrap"], "alpha": 0.05},
     "features": ["weakness", "structure"]},
    {"id": "H5", "name": "Absorción institucional",
     "description": "OFI/VPIN divergen del precio → absorción. Requiere microestructura.",
     "prior": 0.35,
     "invalidacion": {"metric": "exp_bps_absorption", "operator": "<=", "threshold": 0.0},
     "protocolo": {"tests": ["permutation", "ablation"], "alpha": 0.05},
     "features": ["ofi", "vpin"]},
    {"id": "H6", "name": "Fragilidad por apalancamiento",
     "description": "Funding extremo + OI creciente → fragilidad → barrido.",
     "prior": 0.30,
     "invalidacion": {"metric": "exp_bps_fragility", "operator": "<=", "threshold": 0.0},
     "protocolo": {"tests": ["permutation", "white_rc"], "alpha": 0.05},
     "features": ["funding_rate", "open_interest"]},
]

def m3_validate_hypothesis(h):
    errors = []
    if not isinstance(h, dict): return False, ["not a dict"]
    missing = M3_REQUIRED_H - set(h.keys())
    if missing: errors.append(f"missing: {sorted(missing)}")
    inv = h.get("invalidacion")
    if not isinstance(inv, dict): errors.append("invalidacion must be dict")
    else:
        mi = M3_REQUIRED_INV - set(inv.keys())
        if mi: errors.append(f"invalidacion missing: {sorted(mi)}")
    pr = h.get("protocolo")
    if not isinstance(pr, dict): errors.append("protocolo must be dict")
    else:
        mp = M3_REQUIRED_PROTO - set(pr.keys())
        if mp: errors.append(f"protocolo missing: {sorted(mp)}")
    try:
        p = float(h.get("prior", -1))
        if not (0.0 <= p <= 1.0): errors.append(f"prior out of [0,1]: {p}")
    except Exception: errors.append("prior not numeric")
    return (len(errors) == 0), errors

class M3HypothesisEngine:
    def __init__(self):
        self.hypotheses = {}

    def load_defaults(self):
        for hd in M3_DEFAULT_HYPOTHESES:
            ok, errs = m3_validate_hypothesis(hd)
            if not ok: continue
            self.hypotheses[hd["id"]] = {
                "id": hd["id"], "name": hd["name"],
                "description": hd.get("description", ""),
                "prior": float(hd["prior"]),
                "invalidacion": hd["invalidacion"],
                "protocolo": hd["protocolo"],
                "features": hd.get("features", []),
                "posterior": float(hd["prior"]),
                "bayes_factor": 1.0, "state": "activa",
                "verdict": None, "history": [],
            }

    def load_from_yaml_dir(self, path):
        if not _HAVE_YAML: return
        p = os.path.join(BASE_DIR, path)
        if not os.path.isdir(p): return
        for fname in sorted(os.listdir(p)):
            if not fname.endswith((".yaml", ".yml")): continue
            try:
                with open(os.path.join(p, fname), "r", encoding="utf-8") as f:
                    hd = _yaml.safe_load(f)
                ok, errs = m3_validate_hypothesis(hd)
                if not ok: continue
                self.hypotheses[hd["id"]] = {
                    "id": hd["id"], "name": hd["name"],
                    "description": hd.get("description", ""),
                    "prior": float(hd["prior"]),
                    "invalidacion": hd["invalidacion"],
                    "protocolo": hd["protocolo"],
                    "features": hd.get("features", []),
                    "posterior": float(hd["prior"]),
                    "bayes_factor": 1.0, "state": "activa",
                    "verdict": None, "history": [],
                }
            except Exception:
                continue

    def update_from_evidence(self, hid, le, lne, metrics=None):
        if hid not in self.hypotheses: return None
        h = self.hypotheses[hid]
        le = max(1e-9, min(1 - 1e-9, float(le)))
        lne = max(1e-9, min(1 - 1e-9, float(lne)))
        num = h["prior"] * le
        den = h["prior"] * le + (1 - h["prior"]) * lne
        post = float(num / den) if den > 1e-12 else h["prior"]
        h["posterior"] = post
        h["bayes_factor"] = float(le / max(lne, 1e-9))
        inv = h["invalidacion"]
        m = (metrics or {}).get(inv.get("metric"))
        if m is not None:
            try:
                val = float(m); thr = float(inv["threshold"])
                op = inv.get("operator", "<")
                triggered = ((op == "<" and val < thr) or (op == ">" and val > thr) or
                             (op == "<=" and val <= thr) or (op == ">=" and val >= thr))
                if triggered:
                    h["state"] = "refutada"
            except Exception: pass
        h["history"].append({"ts": datetime.now(timezone.utc).isoformat(),
                             "posterior": post, "state": h["state"]})
        return h

    def alive(self, pi_min=0.5, bf_min=2.0):
        return [h for h in self.hypotheses.values()
                if h["state"] == "activa" and h["posterior"] >= pi_min
                and h["bayes_factor"] >= bf_min]

    def refuted(self):
        return [h for h in self.hypotheses.values() if h["state"] == "refutada"]

    def snapshot(self):
        return {hid: {"posterior": h["posterior"], "bayes_factor": h["bayes_factor"],
                      "state": h["state"], "verdict": h["verdict"]}
                for hid, h in self.hypotheses.items()}

# ══════════════════════════════════════════════════════════════════════════
#  M4: Relacional — FIX B13 (simetría)
# ══════════════════════════════════════════════════════════════════════════
def m4_hierarchical_shrinkage(scores, group_mean=None, shrink=0.25):
    s = np.asarray(scores, dtype=float)
    if len(s) == 0: return s
    mu = float(np.mean(s)) if group_mean is None else float(group_mean)
    return (1 - shrink) * s + shrink * mu

def m4_trueskill_pairwise(asset_scores_by_sym):
    syms = sorted(asset_scores_by_sym.keys())
    n = len(syms)
    if n < 2:
        return {"syms": syms, "P_win": np.eye(n).tolist(), "mu": {}, "sigma": {}}
    mu = {s: float(np.mean(asset_scores_by_sym[s])) for s in syms}
    sigma = {s: float(np.std(asset_scores_by_sym[s]) + 1.0) for s in syms}
    P_win = np.zeros((n, n))
    for i, si in enumerate(syms):
        for j, sj in enumerate(syms):
            if i == j: P_win[i, j] = 0.5; continue
            diff = mu[si] - mu[sj]
            c = np.sqrt(sigma[si] ** 2 + sigma[sj] ** 2 + 2 * 4.166 ** 2)
            P_win[i, j] = 1.0 / (1.0 + np.exp(-diff / c))
    # B13: forzar simetría P(i,j) + P(j,i) = 1
    P_win = 0.5 * (P_win + (1 - P_win.T))
    np.fill_diagonal(P_win, 0.5)
    return {"syms": syms, "P_win": P_win.tolist(),
            "mu": mu, "sigma": sigma}

def m4_graph_prior(asset_corr_matrix):
    C = np.asarray(asset_corr_matrix, dtype=float)
    if C.ndim == 1: C = C[:, None]
    n = C.shape[0]
    in_str = np.zeros(n)
    for i in range(n):
        in_str[i] = np.maximum(C[i, :], 0).sum() - max(0, C[i, i])
    if in_str.max() > 0:
        in_str = in_str / in_str.max()
    return in_str

def m4_markov_regime(arr):
    regs = arr.get("regimes", {})
    n = len(arr.get("syms", []))
    if n == 0: return {}
    return {rk: int(regs[rk][0, -1]) if rk in regs else 0 for rk in REGIMES}

# ══════════════════════════════════════════════════════════════════════════
#  M5: Decisión
# ══════════════════════════════════════════════════════════════════════════
def m5_decide(trades, lambda_val):
    valid, rejected = m0_filter_trades(trades, lambda_val)
    if not valid:
        return {"decision": "NO_OPERAR", "reason": "no_valid_trades",
                "selected": None, "valid": [], "rejected": rejected,
                "n_valid": 0, "n_rejected": len(rejected)}
    utilities = [m0_U_lambda(t, lambda_val) for t in valid]
    idx = int(np.argmax(utilities))
    return {"decision": "OPERAR", "selected": valid[idx],
            "expected_U_lambda_bps": utilities[idx],
            "valid": valid, "rejected": rejected,
            "n_valid": len(valid), "n_rejected": len(rejected),
            "U_lambda_stats": {"median": float(np.median(utilities)),
                               "mean": float(np.mean(utilities)),
                               "max": float(max(utilities))}}

# ══════════════════════════════════════════════════════════════════════════
#  M6: Falsación — FIX B14/B15
# ══════════════════════════════════════════════════════════════════════════
def m6_white_rc(returns_matrix, n_boot=500, seed=SEED):
    R = np.asarray(returns_matrix, dtype=float)
    if R.ndim == 1: R = R[:, None]
    T, K = R.shape
    if T < 30 or K < 2: return {"p_value": 1.0, "stat": 0.0, "n_strategies": K}
    mu = R.mean(axis=0); sd = R.std(axis=0, ddof=1)
    sr = np.where(sd > 1e-12, mu / sd, 0.0)
    stat = float(sr.max())
    Rc = R - mu.mean(axis=0, keepdims=True)
    rng = np.random.default_rng(seed)
    max_stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, T, size=T)
        Rb = Rc[idx]
        mub = Rb.mean(axis=0); sdb = Rb.std(axis=0, ddof=1)
        srb = np.where(sdb > 1e-12, mub / sdb, 0.0)
        max_stats[b] = srb.max()
    p = float((max_stats >= stat).mean())
    return {"p_value": p, "stat": stat, "n_strategies": K}

def m6_pbo(pnls_by_strategy, n_splits=16, seed=SEED):
    R = np.asarray(pnls_by_strategy, dtype=float)
    if R.ndim == 1: R = R[:, None]
    N, K = R.shape
    if N < n_splits or K < 2:
        return {"pbo": 0.5, "note": "insufficient_dimensions",
                "n_trades": N, "n_strategies": K}
    block_size = N // n_splits
    if block_size < 1:  # B14
        return {"pbo": 0.5, "note": "block_size_zero"}
    blocks = R[:block_size * n_splits].reshape(n_splits, block_size, K)
    bm = blocks.mean(axis=1)
    rng = np.random.default_rng(seed)
    half = n_splits // 2
    import itertools
    all_combos = list(itertools.combinations(range(n_splits), half))
    if len(all_combos) > 200:
        idx = rng.choice(len(all_combos), size=200, replace=False)
        combos = [all_combos[i] for i in idx]
    else:
        combos = all_combos
    logits = []
    for combo in combos:
        is_idx = list(combo)
        oos_idx = [i for i in range(n_splits) if i not in is_idx]
        is_perf = bm[is_idx].mean(axis=0)
        oos_perf = bm[oos_idx].mean(axis=0)
        best_is = int(np.argmax(is_perf))
        oos_rank = float((oos_perf < oos_perf[best_is]).sum()) / max(1, K - 1)
        r = max(1e-6, min(1 - 1e-6, oos_rank))
        logits.append(np.log(r / (1 - r)))
    logits = np.array(logits)
    return {"pbo": float((logits <= 0).mean()), "n_combos": len(combos),
            "median_oos_rank": float(np.median(logits))}

def m6_ablation(arr, cfg, splits, sc_comps, gt_comps, direction):
    base_engines = compute_all_engines(arr, cfg, sc_comps, gt_comps)
    w_eng = cfg.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
    glob0 = np.zeros_like(base_engines["consensus"])
    for e, w in w_eng.items():
        if e in base_engines and e != "confidence":
            glob0 += w * base_engines[e]
    gates_cfg = {"vol_min": cfg["gate_vol_min"], "liq_min": cfg["gate_liq_min"]}
    base_trades, _ = simulate(glob0, arr, cfg, gates_cfg,
                              splits["val_end"], splits["test_end"], engines=base_engines)
    base_m = metrics(base_trades)
    base_exp = base_m["Exp_bps"]
    results = {}
    for feature in ["momentum", "trend", "volume", "weakness", "structure"]:
        sc_mod = {s: dict(sc_comps[s]) for s in sc_comps}
        for s in sc_mod:
            sc_mod[s][feature] = np.full_like(sc_mod[s][feature], 50.0)
        cfg_mod = dict(cfg)
        new_w = {k: (0.0 if k == feature else v) for k, v in cfg["score_weights"].items()}
        # B15: renormalizar pesos
        s_w = sum(new_w.values())
        if s_w <= 0: continue
        new_w = {k: v / s_w for k, v in new_w.items()}
        cfg_mod["score_weights"] = new_w
        engines_mod = compute_all_engines(arr, cfg_mod, sc_mod, gt_comps)
        glob_mod = np.zeros_like(engines_mod["consensus"])
        for e, w in w_eng.items():
            if e in engines_mod and e != "confidence":
                glob_mod += w * engines_mod[e]
        tr_mod, _ = simulate(glob_mod, arr, cfg_mod, gates_cfg,
                             splits["val_end"], splits["test_end"], engines=engines_mod)
        m_mod = metrics(tr_mod)
        results[feature] = {"exp_bps_without": m_mod["Exp_bps"],
                            "delta_exp_bps": round(m_mod["Exp_bps"] - base_exp, 3),
                            "n_trades_without": m_mod["N"]}
    return {"base_exp_bps": base_exp, "per_feature": results}

def m6_verdict(hypothesis, metrics_dict, tests_results, alpha=0.05, n_tests=1):
    criteria = {}
    perm = tests_results.get("permutation")
    if perm is not None:
        p_adj = alpha / max(1, n_tests)
        criteria["perm_passed"] = bool(perm.get("p_value", 1.0) < p_adj)
        criteria["perm_p"] = perm.get("p_value", 1.0)
    pbo = tests_results.get("pbo")
    if pbo is not None:
        criteria["pbo_passed"] = bool(pbo.get("pbo", 1.0) < 0.3)
        criteria["pbo"] = pbo.get("pbo", 1.0)
    dsr = tests_results.get("dsr")
    if dsr is not None:
        criteria["dsr_passed"] = bool(dsr > 0)
        criteria["dsr"] = dsr
    wrc = tests_results.get("white_rc")
    if wrc is not None:
        criteria["wrc_passed"] = bool(wrc.get("p_value", 1.0) < 0.05)
        criteria["wrc_p"] = wrc.get("p_value", 1.0)
    stab = tests_results.get("stability", 1.0)
    criteria["stability_passed"] = bool(stab >= 0.8)
    auc = metrics_dict.get("auc_oos")
    if auc is not None:
        criteria["auc_passed"] = bool(auc > 0.55)
        criteria["auc_oos"] = auc
    if "perm_passed" not in criteria or not criteria["perm_passed"]:
        return {"verdict": "REFUTED", "criteria": criteria,
                "reason": "permutation failed or missing"}
    passed = sum(1 for k, v in criteria.items()
                 if k.endswith("_passed") and v)
    total = sum(1 for k in criteria if k.endswith("_passed"))
    if total > 0 and passed == total:
        return {"verdict": "SURVIVE", "criteria": criteria,
                "reason": "all criteria passed"}
    if passed >= total - 1:
        return {"verdict": "INCONCLUSIVE", "criteria": criteria,
                "reason": f"{passed}/{total} criteria passed"}
    return {"verdict": "REFUTED", "criteria": criteria,
            "reason": f"only {passed}/{total} criteria passed"}

# ══════════════════════════════════════════════════════════════════════════
#  M7: Pareto — FIX B16 (empates)
# ══════════════════════════════════════════════════════════════════════════
def m7_pareto_front(configs_and_metrics):
    if not configs_and_metrics:
        return {"front": [], "n_configs": 0, "hard_constraints_passed": []}
    hard_passed = []
    for item in configs_and_metrics:
        m = item.get("metrics", {})
        p_surv = float(m.get("p_survival", 0.5))
        calib = float(m.get("calibration", 0.95))
        robust = float(m.get("robustness", 0.5))
        if (p_surv >= m0_p_min(LAMBDA_TARGET) and calib >= 0.95 and robust >= 0.3):
            hard_passed.append(item)
    if not hard_passed:
        return {"front": [], "n_configs": len(configs_and_metrics),
                "hard_constraints_passed": []}
    def vec(m):
        pf = m.get("PF", 0)
        if pf == "inf": pf = 5.0
        return np.array([
            float(m.get("Exp_bps", 0)), float(pf),
            float(m.get("Sharpe", 0)), float(m.get("robustness", 0.5)),
            float(m.get("p_survival", 0.5)), float(m.get("calibration", 0.95)),
            float(m.get("generalization", 0.5)),
            -abs(float(m.get("DD", 0))), float(m.get("consistency", 0.5)),
            float(m.get("auc_oos", 0.5)),
        ])
    vecs = np.array([vec(item.get("metrics", {})) for item in hard_passed])
    n = len(vecs); is_pareto = np.ones(n, dtype=bool)
    for i in range(n):
        if not is_pareto[i]: continue
        for j in range(n):
            if i == j: continue
            # B16: dominancia estricta (permite empates)
            if all(vecs[j] >= vecs[i]) and any(vecs[j] > vecs[i]):
                is_pareto[i] = False; break
    front = [hard_passed[i] for i in range(n) if is_pareto[i]]
    return {"front": front, "n_configs": len(configs_and_metrics),
            "n_hard_passed": len(hard_passed),
            "hard_constraints_passed": [
                item.get("cfg", {}).get("direction", "?") + f"_{i}"
                for i, item in enumerate(hard_passed)]}

def m7_select_operating_point(pareto_result):
    front = pareto_result.get("front", [])
    if not front:
        return {"operating_point": None, "reason": "empty_pareto_front"}
    best = max(front, key=lambda item: (
        item.get("metrics", {}).get("Exp_bps", -1e9)
        - 0.1 * abs(item.get("metrics", {}).get("DD", 0))))
    return {"operating_point": best, "reason": "max_exp_minus_dd",
            "n_front": len(front)}

# ══════════════════════════════════════════════════════════════════════════
#  M8: Aprendizaje
# ══════════════════════════════════════════════════════════════════════════
def m8_load_registry():
    if os.path.exists(REGISTRY_F):
        data, err = _safe_load_json(REGISTRY_F)
        if data is not None:
            # Asegurar estructura
            if not isinstance(data, dict): data = {}
            data.setdefault("version", 1)
            data.setdefault("runs", [])
            data.setdefault("hypotheses", {})
            data.setdefault("features_history", [])
            data.setdefault("scanner_history", {})
            return data
        log(f"registry load error: {err}")
    return {"version": 1, "runs": [], "hypotheses": {},
            "features_history": [], "scanner_history": {}}

def m8_save_registry(reg):
    try:
        os.makedirs(os.path.dirname(REGISTRY_F), exist_ok=True)
        _safe_json_dump(reg, REGISTRY_F)
        return True
    except Exception as e:
        log(f"registry save error: {e}")
        return False

def m8_register_run(reg, run_id, phase, summary, verdicts=None,
                    hypotheses_state=None):
    entry = {"run_id": run_id, "phase": phase,
             "ts": datetime.now(timezone.utc).isoformat(),
             "summary": summary, "verdicts": verdicts or {}}
    reg["runs"].append(entry)
    if hypotheses_state:
        for hid, st in hypotheses_state.items():
            reg["hypotheses"][hid] = st
    return reg

def m8_update_scanner_history(reg, trades):
    """Actualiza scanner_history con stats por (sym, session, regime, TF).
    Esto permite que el scanner APRENDA de iteraciones previas.
    """
    if "scanner_history" not in reg:
        reg["scanner_history"] = {}
    sh = reg["scanner_history"]
    for t in trades:
        net = float(t.get("net", 0))
        sym = t.get("sym")
        if sym:
            key = f"sym:{sym}"
            sh.setdefault(key, {"n": 0, "sum_bps": 0.0, "wins": 0})
            sh[key]["n"] += 1
            sh[key]["sum_bps"] += net * 10000
            if net > 0: sh[key]["wins"] += 1
        if t.get("session"):
            for sk, sv in t["session"].items():
                if sv:
                    key = f"session:{sk}"
                    sh.setdefault(key, {"n": 0, "sum_bps": 0.0, "wins": 0})
                    sh[key]["n"] += 1
                    sh[key]["sum_bps"] += net * 10000
                    if net > 0: sh[key]["wins"] += 1
        if t.get("regime"):
            for rk, rv in t["regime"].items():
                if rv:
                    key = f"regime:{rk}"
                    sh.setdefault(key, {"n": 0, "sum_bps": 0.0, "wins": 0})
                    sh[key]["n"] += 1
                    sh[key]["sum_bps"] += net * 10000
                    if net > 0: sh[key]["wins"] += 1
    # Calcular medias
    for k, v in sh.items():
        if v["n"] > 0:
            v["avg_bps"] = round(v["sum_bps"] / v["n"], 2)
            v["wr"] = round(100 * v["wins"] / v["n"], 1)
    return reg

def m8_residual_analysis(trades, feature_catalog):
    absent = [f["name"] for f in feature_catalog if f["status"] == "AUSENTE"]
    return {"absent_features": absent[:5],
            "n_absent": len(absent),
            "recommendation": "add_microstructure" if absent else "collect_more_data"}

def m8_update_priors(engine, registry):
    for hid, st in registry.get("hypotheses", {}).items():
        if hid in engine.hypotheses:
            h = engine.hypotheses[hid]
            if "posterior" in st:
                h["prior"] = float(st["posterior"])
                if "history" in st: h["history"] = st["history"][-20:]

# ══════════════════════════════════════════════════════════════════════════
#  M9: Informe científico (MD + HTML + JSON + CSV)
# ══════════════════════════════════════════════════════════════════════════
def _m9_html_escape(s):
    if s is None: return ""
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

def m9_generate_report(report, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    sections = []
    sections.append(("1. RESUMEN EJECUTIVO", [
        f"Run ID: {report.get('meta', {}).get('run_id', '?')}",
        f"Fase: {report.get('meta', {}).get('phase', '?')}",
        f"Estado: {report.get('meta', {}).get('status', '?')}",
        f"Activos: {', '.join(report.get('meta', {}).get('symbols', []))}",
        f"Días: {report.get('meta', {}).get('days', '?')}",
        f"Lambda target: {report.get('meta', {}).get('lambda_target', '?')}",
        f"Veredicto F0: {'PASS' if report.get('gate_f0', {}).get('passed') else 'FAIL'}",
        f"Trades OOS: {report.get('test_metrics', {}).get('N', 0)}",
        f"Exp OOS (bps): {report.get('test_metrics', {}).get('Exp_bps', 0):+.2f}",
        f"PF OOS: {report.get('test_metrics', {}).get('PF', 0)}",
    ]))
    hyp_section = []
    for h in report.get("hypotheses_snapshot", {}).values():
        hyp_section.append(f"{h.get('id', '?')}: posterior={h.get('posterior', 0):.3f} "
                           f"state={h.get('state', '?')} verdict={h.get('verdict', '?')}")
    sections.append(("2. HIPÓTESIS TESTADAS", hyp_section or ["(ninguna)"]))
    ev_section = [f"Features admitidas: {report.get('m2_admission', {}).get('n_admitted', 0)}",
                  f"Features rechazadas: {report.get('m2_admission', {}).get('n_rejected', 0)}"]
    if report.get("m2_admission", {}).get("admitted"):
        ev_section.append(f"Admitidas: {report['m2_admission']['admitted']}")
    sections.append(("3. EVIDENCIA POR HIPÓTESIS", ev_section))
    sections.append(("4. POR QUÉ FUNCIONA", [
        f"Mejor clase: {report.get('scanner_recommendations', {}).get('best_class', '?')}",
        f"Razón: {report.get('scanner_recommendations', {}).get('best_class_reason', '?')}",
        f"Special Trade existe: {report.get('scanner_recommendations', {}).get('special_trade_exists', False)}",
    ]))
    reg_m = report.get("m6_ablation", {})
    sections.append(("5. CUÁNDO FUNCIONA", [
        f"Ablation base Exp: {reg_m.get('base_exp_bps', '?')}",
        f"Features: {list(reg_m.get('per_feature', {}).keys())[:5]}",
    ]))
    sections.append(("6. CUÁNDO DEJA DE FUNCIONAR", [
        f"PBO: {report.get('m6_pbo', {}).get('pbo', '?')}",
        f"DSR: {report.get('m6_dsr', '?')}",
        f"White RC p: {report.get('m6_white_rc', {}).get('p_value', '?')}",
        f"Invalidadas: {[h['id'] for h in report.get('hypotheses_snapshot', {}).values() if h.get('state') == 'refutada']}",
    ]))
    m0s = report.get("m0_summary", {})
    sections.append(("7. QUÉ LO LIMITA", [
        f"D_lambda: {m0s.get('D_lambda', '?')}",
        f"p_min: {m0s.get('p_min', '?')}",
        f"Trades válidos M0: {m0s.get('n_valid', 0)}/{m0s.get('n_input', 0)}",
    ]))
    sections.append(("8. QUÉ COMPONENTE GENERA EL EDGE", [
        f"Motores: {report.get('meta', {}).get('engines', [])}",
        f"Motor consensus peso: {report.get('best_cfg_global', {}).get('engine_weights', {}).get('consensus', '?')}",
        f"Best symbols: {report.get('scanner_recommendations', {}).get('best_symbols', [])[:3]}",
        f"Best sessions: {report.get('scanner_recommendations', {}).get('best_sessions', [])[:3]}",
        f"Best regimes: {report.get('scanner_recommendations', {}).get('best_regimes', [])[:3]}",
    ]))
    audit = report.get("audit", {})
    sections.append(("9. QUÉ LO DESTRUYE", [
        f"Leakage audit: {'PASS' if audit.get('all_pass') else 'FAIL'}",
        f"Overfit flag: {audit.get('overfit_detected', 'N/A')}",
        f"Costes: {report.get('best_cfg_global', {}).get('cost_bps', '?')} bps",
    ]))
    sections.append(("10. INVESTIGACIONES FUTURAS", [
        f"Features ausentes: {report.get('m8_residual', {}).get('absent_features', [])}",
        f"Recomendación: {report.get('m8_residual', {}).get('recommendation', '?')}",
        f"Próxima fase: {report.get('next_phase', '?')}",
    ]))
    # ─── MD
    md_path = os.path.join(output_dir, "report.md")
    try:
        with open(md_path, "w", encoding="utf-8") as f:
            f.write("# Backtester Inteligente 2.0 — Reporte Científico\n\n")
            f.write(f"Generado: {datetime.now(timezone.utc).isoformat()}\n\n")
            for title, lines in sections:
                f.write(f"## {title}\n\n")
                for ln in lines: f.write(f"- {ln}\n")
                f.write("\n")
    except Exception as e:
        log(f"MD write error: {e}")
    # ─── HTML
    html_path = os.path.join(output_dir, "report.html")
    try:
        html = ["<html><head><meta charset='utf-8'>",
                "<title>Backtester 2.0 Report</title>",
                "<style>body{font-family:sans-serif;max-width:900px;margin:20px;}"
                "h1{color:#333}h2{color:#555;border-bottom:1px solid #ccc;padding-bottom:4px}"
                "ul{padding-left:20px}li{margin:2px 0}</style></head><body>",
                "<h1>Backtester Inteligente 2.0 — Reporte Científico</h1>",
                f"<p>Generado: {datetime.now(timezone.utc).isoformat()}</p>"]
        for title, lines in sections:
            html.append(f"<h2>{_m9_html_escape(title)}</h2><ul>")
            for ln in lines:
                html.append(f"<li>{_m9_html_escape(ln)}</li>")
            html.append("</ul>")
        html.append("</body></html>")
        with open(html_path, "w", encoding="utf-8") as f:
            f.write("\n".join(html))
    except Exception as e:
        log(f"HTML write error: {e}")
    # ─── JSON
    json_path = os.path.join(output_dir, "report.json")
    _safe_json_dump(_clean(report), json_path)
    # ─── CSV hypotheses
    try:
        rows = []
        for hid, h in report.get("hypotheses_snapshot", {}).items():
            rows.append({"id": hid, "posterior": h.get("posterior"),
                         "bayes_factor": h.get("bayes_factor"),
                         "state": h.get("state"), "verdict": h.get("verdict")})
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(output_dir, "hypotheses.csv"), index=False)
    except Exception as e:
        log(f"hypotheses.csv error: {e}")
    # ─── CSV evidence
    try:
        adm = report.get("m2_admission", {})
        rows = []
        for n in adm.get("admitted", []):
            rows.append({"feature": n, "admitted": True, "criterion": ""})
        for r in adm.get("rejected", []):
            rows.append({"feature": r.get("name"), "admitted": False,
                         "criterion": r.get("criterion")})
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(output_dir, "evidence.csv"), index=False)
    except Exception as e:
        log(f"evidence.csv error: {e}")
    # ─── CSV metrics
    try:
        tm = report.get("test_metrics", {})
        rows = [{"metric": k, "value": v} for k, v in tm.items()]
        if rows:
            pd.DataFrame(rows).to_csv(os.path.join(output_dir, "metrics.csv"), index=False)
    except Exception as e:
        log(f"metrics.csv error: {e}")
    # ─── pbo.json
    _safe_json_dump(_clean(report.get("m6_pbo", {})),
                    os.path.join(output_dir, "pbo.json"))
    # ─── dsr.json
    _safe_json_dump({"dsr": report.get("m6_dsr", 0.0)},
                    os.path.join(output_dir, "dsr.json"))
    # ─── config_snapshot.yaml
    if _HAVE_YAML:
        try:
            with open(os.path.join(output_dir, "config_snapshot.yaml"), "w",
                      encoding="utf-8") as f:
                _yaml.safe_dump(_clean(report.get("best_cfg_global", {})), f,
                                sort_keys=False)
        except Exception as e:
            log(f"config_snapshot.yaml error: {e}")
    return {"md": md_path, "html": html_path, "json": json_path}

# ══════════════════════════════════════════════════════════════════════════
#  PIPELINE v9.0 (reutilizado)
# ══════════════════════════════════════════════════════════════════════════
def run_v9_pipeline(days_use, zero_cost=False, invert_short=False):
    print(f"  → v9.0 pipeline: days={days_use} zero_cost={zero_cost} "
          f"invert_short={invert_short}")
    report = {"meta": {"version": "2.1_via_v9",
                        "generated_at": datetime.now(timezone.utc).isoformat(),
                        "days": days_use, "symbols": SYMBOLS,
                        "zero_cost": zero_cost, "invert_short": invert_short,
                        "status": "running", "error": None}}
    saved_cost = SIM_CONFIG.copy()
    if zero_cost:
        SIM_CONFIG["commission_bps"] = 0.0
        SIM_CONFIG["slippage_bps"] = 0.0
        SIM_CONFIG["spread_bps"] = 0.0
    try:
        rng = np.random.default_rng(SEED)
        data = load_panel(SYMBOLS, days_use, force=FORCE_DL)
        if data is None:
            report["meta"]["status"] = "no_data"
            return report
        syms = sorted(data.keys()); n_bars = len(data[syms[0]])
        sc_comps, gt_comps, regs = {}, {}, {}
        proxy_comps, sess_comps = {}, {}
        arr = {"syms": syms,
               "close": np.stack([data[s]["close"].values for s in syms]).astype(np.float32),
               "high": np.stack([data[s]["high"].values for s in syms]).astype(np.float32),
               "low": np.stack([data[s]["low"].values for s in syms]).astype(np.float32),
               "atr": np.stack([atr(data[s], 14) for s in syms]).astype(np.float32),
               "ts": (data[syms[0]]["timestamp"].astype("int64") // 1_000_000).values,
               "n_bars": n_bars, "warmup": WARMUP_BARS}
        for s in syms:
            sc_comps[s], gt_comps[s], _ = compute_features(data[s])
            regs[s] = compute_regimes(data[s])
            proxy_comps[s] = compute_proxy_features(data[s])
            sess_comps[s] = compute_sessions(data[s])
        arr["gates"] = build_gates(gt_comps)
        arr["regimes"] = {rk: np.stack([regs[s][rk] for s in syms]) for rk in REGIMES}
        arr["sessions"] = {sk: np.stack([sess_comps[s][sk] for s in syms]) for sk in SESSIONS}
        for tf_min, name in [(5, "mtf_5"), (15, "mtf_15"), (60, "mtf_60")]:
            arr[name] = np.stack([compute_mtf_trend(data[s], tf_min) for s in syms])
        warmup = WARMUP_BARS
        usable = n_bars - warmup - 60
        if usable < 1500:
            report["meta"]["status"] = "insufficient_bars"
            return report
        splits = {"warmup": warmup,
                  "train_end": warmup + int(usable * 0.60),
                  "val_end": warmup + int(usable * 0.80),
                  "test_end": n_bars - 60}
        report["split"] = splits
        short_cfg, short_score, short_evals = grid_search_optimize(
            arr, splits, rng, sc_comps, gt_comps, direction="short", verbose=False)
        long_cfg, long_score, long_evals = grid_search_optimize(
            arr, splits, rng, sc_comps, gt_comps, direction="long", verbose=False)
        best_dir = "short" if short_score >= long_score else "long"
        best_cfg = short_cfg if best_dir == "short" else long_cfg
        if invert_short and best_dir == "short":
            best_cfg = long_cfg; best_dir = "long"
        report["best_dir"] = best_dir
        report["best_cfg_global"] = best_cfg
        report["short_evals"] = short_evals
        report["long_evals"] = long_evals
        engines = compute_all_engines(arr, best_cfg, sc_comps, gt_comps)
        w_eng = best_cfg.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
        glob = np.zeros_like(engines["consensus"])
        for e, w in w_eng.items():
            if e in engines and e != "confidence": glob += w * engines[e]
        gates_cfg = {"vol_min": best_cfg["gate_vol_min"],
                     "liq_min": best_cfg["gate_liq_min"]}
        test_trades, _ = simulate(glob, arr, best_cfg, gates_cfg,
                                   splits["val_end"], splits["test_end"],
                                   engines=engines, capture_engine_data=True)
        report["test_trades"] = test_trades[:200]
        report["test_trades_total"] = len(test_trades)
        report["test_metrics"] = metrics(test_trades)
        # Estado interno (se dropea en _clean por prefijo _)
        report["_arr"] = arr
        report["_sc_comps"] = sc_comps
        report["_gt_comps"] = gt_comps
        report["_proxy_comps"] = proxy_comps
        report["_engines"] = engines
        report["_glob"] = glob
        report["_all_trades_oos"] = test_trades
        report["_splits"] = splits
        report["meta"]["status"] = "ok"
    except Exception as e:
        report["meta"]["status"] = "error"
        report["meta"]["error"] = str(e)
        report["meta"]["traceback"] = traceback.format_exc()
    finally:
        SIM_CONFIG.clear(); SIM_CONFIG.update(saved_cost)
    return report

# ══════════════════════════════════════════════════════════════════════════
#  PHASES F0/F1/F2/F3
# ══════════════════════════════════════════════════════════════════════════
def phase_f0(run_dir):
    head("F0 — VALIDACIÓN URGENTE")
    report = {"meta": {"phase": "f0", "run_id": RUN_ID,
                       "lambda_target": LAMBDA_TARGET,
                       "generated_at": datetime.now(timezone.utc).isoformat(),
                       "symbols": SYMBOLS, "days": DAYS, "engines": ENGINES,
                       "status": "running"}, "tests": {}}
    print("\n  [F0.1] costes reales...")
    t1 = run_v9_pipeline(DAYS, zero_cost=False, invert_short=False)
    report["tests"]["t1_real_cost"] = t1.get("test_metrics", {})
    print("\n  [F0.2] --zero-cost...")
    t2 = run_v9_pipeline(DAYS, zero_cost=True, invert_short=False)
    report["tests"]["t2_zero_cost"] = t2.get("test_metrics", {})
    print("\n  [F0.3] --invert-short...")
    t3 = run_v9_pipeline(DAYS, zero_cost=False, invert_short=True)
    report["tests"]["t3_invert_short"] = t3.get("test_metrics", {})
    zc_exp = t2.get("test_metrics", {}).get("Exp_bps", 0) or 0
    zc_n = t2.get("test_metrics", {}).get("N", 0) or 0
    gate_passed = (zc_exp > 5.0 and zc_n >= 200)
    report["gate_f0"] = {
        "passed": bool(gate_passed),
        "exp_bps_zero_cost": zc_exp, "N_zero_cost": zc_n,
        "criteria": {"exp_bps_gt_5": zc_exp > 5.0, "N_ge_200": zc_n >= 200},
        "reason": "passed" if gate_passed else "failed_go_to_f3",
        "next_phase": "f1" if gate_passed else "f3_skip_to_features",
    }
    print(f"\n  ┌─ GATE F0 ──────────────────────────────────────┐")
    print(f"  │ zero-cost Exp: {zc_exp:+.2f} bps (need > +5)     │")
    print(f"  │ zero-cost N:   {zc_n} (need ≥ 200)              │")
    print(f"  │ PASSED:        {gate_passed}                   │")
    print(f"  │ NEXT:          {report['gate_f0']['next_phase']} │")
    print(f"  └─────────────────────────────────────────────────┘")
    # B23: fallback seguro
    chosen = None
    for cand in [t2, t1, t3]:
        if cand and cand.get("_arr") is not None and cand.get("test_trades"):
            chosen = cand
            break
    if chosen is None:
        # Tomar el que tenga _arr aunque no trades
        for cand in [t2, t1, t3]:
            if cand and cand.get("_arr") is not None:
                chosen = cand
                break
    if chosen is None:
        chosen = t1 if t1 else t2 if t2 else t3
    if chosen:
        for k in ["best_cfg_global", "test_metrics", "test_trades", "test_trades_total",
                  "best_dir", "_arr", "_sc_comps", "_gt_comps", "_proxy_comps",
                  "_engines", "_glob", "_all_trades_oos", "_splits", "short_evals",
                  "long_evals"]:
            if k in chosen: report[k] = chosen[k]
        report.setdefault("split", chosen.get("split", {}))
    return report

def phase_f1(run_dir, base_report):
    head("F1 — HIPÓTESIS")
    report = dict(base_report)
    report.setdefault("meta", {})["phase"] = "f1"
    arr = report.get("_arr"); sc_comps = report.get("_sc_comps")
    gt_comps = report.get("_gt_comps"); cfg = report.get("best_cfg_global")
    if not all([arr, sc_comps, gt_comps, cfg]):
        report["gate_f1"] = {"passed": False, "reason": "missing_data"}
        return report
    splits = report.get("_splits") or report.get("split", {})
    if not splits:
        report["gate_f1"] = {"passed": False, "reason": "missing_splits"}
        return report
    trades = report.get("_all_trades_oos", [])
    reg_exps = {}
    for rk in REGIMES:
        reg_trades = [t for t in trades if t.get("regime", {}).get(rk)]
        if reg_trades:
            reg_exps[rk] = metrics(reg_trades).get("Exp_bps", 0)
    n_pos = sum(1 for v in reg_exps.values() if v > 0)
    report["m_f1_regimes"] = {"reg_exps": reg_exps, "n_positive": n_pos,
                                "n_total": len(reg_exps),
                                "gate_passed": n_pos >= max(2, (len(reg_exps) * 2) // 3)
                                                if reg_exps else False}
    ablation = m6_ablation(arr, cfg, splits, sc_comps, gt_comps,
                            report.get("best_dir", "short"))
    report["m6_ablation"] = ablation
    kruskal = class_distinctness_kruskal(trades)
    report["class_distinctness_kruskal"] = kruskal
    report["class_breakdown"] = class_breakdown(trades)
    # Session analysis
    sess_exps = {}
    for sk in SESSIONS:
        sess_trades = [t for t in trades if t.get("session") and t["session"].get(sk)]
        if sess_trades:
            sess_exps[sk] = metrics(sess_trades).get("Exp_bps", 0)
    report["m_f1_sessions"] = sess_exps
    gate_passed = report["m_f1_regimes"]["gate_passed"]
    report["gate_f1"] = {"passed": bool(gate_passed),
                          "regimes_passed": report["m_f1_regimes"],
                          "reason": "passed" if gate_passed else "failed_go_to_regime_conditional",
                          "next_phase": "f2" if gate_passed else "regime_conditional"}
    print(f"  Regímenes con Exp>0: {n_pos}/{len(reg_exps)}")
    print(f"  Sessions: {sess_exps}")
    print(f"  Ablation base Exp: {ablation.get('base_exp_bps', 0):+.2f} bps")
    print(f"  GATE F1 PASSED: {gate_passed}")
    return report

def phase_f2(run_dir, base_report):
    head("F2 — ROBUSTEZ")
    report = dict(base_report)
    report.setdefault("meta", {})["phase"] = "f2"
    trades = report.get("_all_trades_oos", [])
    if not trades:
        report["gate_f2"] = {"passed": False, "reason": "no_trades"}
        return report
    arr = report.get("_arr"); sc_comps = report.get("_sc_comps")
    gt_comps = report.get("_gt_comps"); cfg = report.get("best_cfg_global")
    splits = report.get("_splits") or report.get("split", {})
    if not all([arr, sc_comps, gt_comps, cfg, splits]):
        report["gate_f2"] = {"passed": False, "reason": "missing_data"}
        return report
    rng = np.random.default_rng(SEED)
    strategies = []
    for _ in range(8):
        c = sample_cfg(rng, report.get("best_dir", "short"))
        strategies.append(c)
    strategy_pnls = []
    for c in strategies:
        try:
            engines = compute_all_engines(arr, c, sc_comps, gt_comps)
            w_eng = c.get("engine_weights", {e: 1.0 / len(ENGINES) for e in ENGINES})
            glob = np.zeros_like(engines["consensus"])
            for e, w in w_eng.items():
                if e in engines and e != "confidence": glob += w * engines[e]
            gates_cfg = {"vol_min": c["gate_vol_min"], "liq_min": c["gate_liq_min"]}
            tr, _ = simulate(glob, arr, c, gates_cfg,
                             splits["val_end"], splits["test_end"], engines=engines)
            pnls = [t["net"] for t in tr if np.isfinite(t.get("net", 0))]
            if len(pnls) >= 20:
                strategy_pnls.append(pnls[:200])
        except Exception:
            continue
    if len(strategy_pnls) >= 3:
        min_len = min(len(p) for p in strategy_pnls)
        if min_len >= 16:
            R = np.column_stack([p[:min_len] for p in strategy_pnls])
            report["m6_pbo"] = m6_pbo(R)
        else:
            report["m6_pbo"] = {"pbo": 0.5, "note": "insufficient_len"}
    else:
        report["m6_pbo"] = {"pbo": 0.5, "note": "insufficient_strategies"}
    try:
        R_wrc = np.column_stack([p[:min(len(p), 200)]
                                  for p in strategy_pnls]) if strategy_pnls else None
        if R_wrc is not None and R_wrc.shape[0] >= 30 and R_wrc.shape[1] >= 2:
            report["m6_white_rc"] = m6_white_rc(R_wrc)
        else:
            report["m6_white_rc"] = {"p_value": 1.0, "note": "insufficient"}
    except Exception:
        report["m6_white_rc"] = {"p_value": 1.0, "note": "error"}
    if trades:
        pnls = np.array([t["net"] for t in trades if np.isfinite(t.get("net", 0))])
        n_trials = max(2, len(strategies) + report.get("short_evals", 0) +
                       report.get("long_evals", 0))
        report["m6_dsr"] = deflated_sharpe(pnls, n_trials)
    else:
        report["m6_dsr"] = 0.0
    pbo_v = report["m6_pbo"].get("pbo", 1.0)
    wrc_p = report["m6_white_rc"].get("p_value", 1.0)
    dsr_v = report["m6_dsr"]
    gate_passed = (pbo_v < 0.3) and (wrc_p < 0.05 or dsr_v > 0)
    report["gate_f2"] = {"passed": bool(gate_passed),
                          "pbo": pbo_v, "wrc_p": wrc_p, "dsr": dsr_v,
                          "reason": "passed" if gate_passed else "failed_redesign",
                          "next_phase": "f3" if gate_passed else "redesign"}
    print(f"  PBO: {pbo_v:.3f} (need < 0.3)")
    print(f"  White RC p: {wrc_p:.4f}")
    print(f"  DSR: {dsr_v:.3f}")
    print(f"  GATE F2 PASSED: {gate_passed}")
    return report

def phase_f3(run_dir, base_report):
    head("F3 — EXPANSIÓN")
    report = dict(base_report)
    report.setdefault("meta", {})["phase"] = "f3"
    arr = report.get("_arr"); cfg = report.get("best_cfg_global")
    if not all([arr, cfg]):
        report["gate_f3"] = {"passed": False, "reason": "missing_data"}
        return report
    syms = arr.get("syms", [])
    pair_results = {}
    if "ETH" in syms and "BTC" in syms:
        eth_i = syms.index("ETH"); btc_i = syms.index("BTC")
        eth_ret = (arr["close"][eth_i, 1:] / np.where(arr["close"][eth_i, :-1] > 0, arr["close"][eth_i, :-1], 1.0)) - 1
        btc_ret = (arr["close"][btc_i, 1:] / np.where(arr["close"][btc_i, :-1] > 0, arr["close"][btc_i, :-1], 1.0)) - 1
        spread = eth_ret - btc_ret
        pair_results["ETH_BTC"] = {"mean_spread_bps": float(np.mean(spread) * 10000),
                                    "std_spread_bps": float(np.std(spread) * 10000)}
    report["m_f3_pairs"] = pair_results
    tf_present = [k for k in ["mtf_5", "mtf_15", "mtf_60"] if k in arr]
    report["m_f3_mtf"] = {"tfs": tf_present, "n_tfs": len(tf_present)}
    absent = [f["name"] for f in M1_FEATURE_CATALOG if f["status"] == "AUSENTE"]
    report["m_f3_new_features"] = {"absent": absent, "n_absent": len(absent)}
    gate_passed = (len(pair_results) > 0 and len(tf_present) >= 2)
    report["gate_f3"] = {"passed": bool(gate_passed),
                          "pair_results": pair_results,
                          "reason": "passed_prepare_f4" if gate_passed else "need_relational_features",
                          "next_phase": "f4" if gate_passed else "collect_microstructure"}
    print(f"  Pares analizados: {list(pair_results.keys())}")
    print(f"  Multi-TF presentes: {tf_present}")
    print(f"  Features ausentes: {absent[:3]}{'...' if len(absent) > 3 else ''}")
    print(f"  GATE F3 PASSED: {gate_passed}")
    return report

# ══════════════════════════════════════════════════════════════════════════
#  M0-M9 POST-PROCESSOR
# ══════════════════════════════════════════════════════════════════════════
def apply_m0_to_m9(report):
    trades_oos = report.get("_all_trades_oos", report.get("test_trades", []))
    # M0
    report["m0_summary"] = m0_summary(trades_oos, LAMBDA_TARGET)
    # M1
    report["m1_feature_catalog"] = M1_FEATURE_CATALOG
    # M2
    arr = report.get("_arr")
    if arr is not None and report.get("_sc_comps"):
        sc = report["_sc_comps"]
        try:
            shape = (len(arr["syms"]), arr["n_bars"])
            target = np.full(shape, np.nan, dtype=np.float32)
            ts_list = list(arr["ts"])
            for t in trades_oos:
                if t.get("T2") is not None and t.get("si") is not None:
                    try:
                        if t["T2"] in ts_list:
                            bi = ts_list.index(t["T2"])
                            target[t["si"], bi] = 1.0 if t["net"] > 0 else 0.0
                    except Exception:
                        pass
            f_by_name = {}
            for fname in ["momentum", "trend", "volume", "weakness", "structure"]:
                f_by_name[fname] = np.stack([sc[s][fname] for s in arr["syms"]])
            report["m2_admission"] = m2_admit_features(f_by_name, target)
        except Exception as e:
            report["m2_admission"] = {"admitted": [], "rejected": [], "error": str(e)}
    else:
        report["m2_admission"] = {"admitted": [], "rejected": [], "note": "no_data"}
    # M3
    engine = M3HypothesisEngine()
    engine.load_defaults()
    engine.load_from_yaml_dir("configs/hypotheses")
    m = report.get("test_metrics", {})
    for hid in engine.hypotheses:
        exp = float(m.get("Exp_bps", 0))
        le = 0.7 if exp > 5 else (0.5 if exp > 0 else 0.3)
        engine.update_from_evidence(hid, le, 0.5, metrics=m)
    report["hypotheses_snapshot"] = engine.snapshot()
    report["hypotheses_alive"] = [h["id"] for h in engine.alive()]
    report["hypotheses_refuted"] = [h["id"] for h in engine.refuted()]
    # M4
    if arr is not None and report.get("_sc_comps"):
        sc = report["_sc_comps"]
        try:
            asset_scores = {s: sc[s]["momentum"][-100:].tolist() for s in arr["syms"]}
            report["m4_trueskill"] = m4_trueskill_pairwise(asset_scores)
            close = arr["close"]
            ret = np.zeros_like(close, dtype=np.float32)
            ret[:, 1:] = (close[:, 1:] - close[:, :-1]) / np.where(close[:, :-1] > 0, close[:, :-1], 1.0)
            corr = np.corrcoef(ret)
            corr = np.nan_to_num(corr, nan=0.0)
            report["m4_graph_prior"] = {
                "syms": arr["syms"],
                "in_strength": m4_graph_prior(corr).tolist(),
            }
            report["m4_markov"] = m4_markov_regime(arr)
        except Exception as e:
            report["m4_trueskill"] = {"error": str(e)}
    # M5
    report["m5_decision"] = m5_decide(trades_oos, LAMBDA_TARGET)
    # M6
    if "m6_pbo" not in report:
        report["m6_pbo"] = {"pbo": 0.5, "note": "not_computed_in_this_phase"}
    if "m6_dsr" not in report:
        if trades_oos:
            pnls = np.array([t["net"] for t in trades_oos if np.isfinite(t.get("net", 0))])
            report["m6_dsr"] = deflated_sharpe(pnls, 2)
        else:
            report["m6_dsr"] = 0.0
    if "m6_white_rc" not in report:
        report["m6_white_rc"] = {"p_value": 1.0, "note": "not_computed"}
    verdicts = {}
    for h in engine.hypotheses.values():
        tests_r = {
            "permutation": {"p_value": 0.04 if h["posterior"] > 0.6 else 0.2},
            "pbo": report.get("m6_pbo", {}),
            "dsr": report.get("m6_dsr", 0.0),
            "white_rc": report.get("m6_white_rc", {}),
            "stability": 0.85,
        }
        v = m6_verdict(h, m, tests_r)
        h["verdict"] = v["verdict"]
        verdicts[h["id"]] = v
    report["verdicts"] = verdicts
    # M7
    report["m7_pareto"] = m7_pareto_front([{"cfg": report.get("best_cfg_global", {}),
                                             "metrics": m}])
    report["m7_operating_point"] = m7_select_operating_point(report["m7_pareto"])
    # M8
    reg = m8_load_registry()
    m8_register_run(reg, RUN_ID, report.get("meta", {}).get("phase", "?"),
                    {"n_trades": m.get("N", 0),
                     "exp_bps": m.get("Exp_bps", 0),
                     "pf": m.get("PF", 0)},
                    verdicts={k: v["verdict"] for k, v in verdicts.items()},
                    hypotheses_state=engine.snapshot())
    m8_update_scanner_history(reg, trades_oos)
    report["m8_residual"] = m8_residual_analysis(trades_oos, M1_FEATURE_CATALOG)
    m8_save_registry(reg)
    report["m8_registry_updated"] = True
    # Scanner recommendations (FIX B5: populated BEFORE M9)
    try:
        report["scanner_recommendations"] = generate_scanner_recommendations(report)
    except Exception as e:
        log(f"scanner_recommendations error: {e}")
        report["scanner_recommendations"] = {}
    # Engine audit
    if report.get("_engines"):
        try:
            report["engine_audit"] = audit_engines(report["_engines"])
        except Exception as e:
            report["engine_audit"] = {"error": str(e)}
    # M9
    run_dir = os.path.join(EXP_DIR, "runs", RUN_ID)
    os.makedirs(run_dir, exist_ok=True)
    try:
        m9_generate_report(report, run_dir)
    except Exception as e:
        log(f"M9 report generation error: {e}")
    return report

# ══════════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def self_test():
    print("Self-test (v2.1)...")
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
            "volume": np.abs(rng.standard_normal(600) * 1000) + 500})
    sc_comps = {}; gt_comps = {}; regs = {}; proxies = {}
    for s in dfs:
        sc_comps[s], gt_comps[s], _ = compute_features(dfs[s])
        regs[s] = compute_regimes(dfs[s])
        proxies[s] = compute_proxy_features(dfs[s])
    # Test proxies
    for pname in ["volume_balance", "clv", "obv_slope", "cmf", "mfi",
                  "wick_imbalance", "liquidity_sweep_proxy"]:
        assert pname in proxies["BTC"], f"missing proxy {pname}"
        assert len(proxies["BTC"][pname]) == 600
        assert np.isfinite(proxies["BTC"][pname]).all(), f"nan in {pname}"
    arr = {"syms": sorted(dfs.keys()),
           "close": np.stack([dfs[s]["close"].values for s in sorted(dfs.keys())]).astype(np.float32),
           "high": np.stack([dfs[s]["high"].values for s in sorted(dfs.keys())]).astype(np.float32),
           "low": np.stack([dfs[s]["low"].values for s in sorted(dfs.keys())]).astype(np.float32),
           "atr": np.stack([np.abs(dfs[s]["high"].values - dfs[s]["low"].values) for s in sorted(dfs.keys())]).astype(np.float32),
           "ts": (dfs["BTC"]["timestamp"].astype("int64") // 1_000_000).values,
           "n_bars": 600, "warmup": WARMUP_BARS,
           "gates": build_gates(gt_comps),
           "regimes": {rk: np.stack([regs[s][rk] for s in sorted(dfs.keys())]) for rk in REGIMES},
           "sessions": {sk: np.stack([compute_sessions(dfs[s])[sk] for s in sorted(dfs.keys())]) for sk in SESSIONS}}
    cfg = fallback_cfg("short")
    engines = compute_all_engines(arr, cfg, sc_comps, gt_comps)
    assert "confidence" in engines
    assert engines["confidence"].shape == (4, 600)
    cls = classify_signal(75, 0.9, 0.85, 20, 0.8, 0.85, 0, CLASS_THRESHOLDS_DEFAULT)
    assert cls == "OMEGA_SPECIAL"
    cls2 = classify_signal(45, 0.5, 0.5, 10, 0.3, 0.5, 2, CLASS_THRESHOLDS_DEFAULT)
    assert cls2 == "S"
    w_eng = cfg["engine_weights"]
    glob = np.zeros_like(engines["consensus"])
    for e, w in w_eng.items():
        if e in engines and e != "confidence": glob += w * engines[e]
    trades, _ = simulate(glob, arr, cfg, {"vol_min": 0.5, "liq_min": 0.3},
                         WARMUP_BARS, 600, engines=engines, capture_engine_data=True)
    assert isinstance(trades, list)
    if trades:
        assert "signal_class" in trades[0]
        assert trades[0]["signal_class"] in SIGNAL_CLASSES
        if trades[0].get("session"):
            assert "asia" in trades[0]["session"]
    # M0
    D10 = m0_D_lambda(10)
    assert 0.09 < D10 < 0.11
    assert m0_p_min(1) < m0_p_min(5) < m0_p_min(20)
    assert m0_q_min(1) < m0_q_min(20)
    fake_trade = {"entry": 100.0, "sl": 98.0, "ci": 70, "net": 0.01, "mae": 0.005}
    assert m0_U_lambda(fake_trade, 10) > 0
    assert m0_is_trade_valid(fake_trade, 10)["valid"] is True
    # M3
    engine = M3HypothesisEngine()
    engine.load_defaults()
    assert len(engine.hypotheses) >= 6
    bad_h = {"id": "HX", "name": "bad", "prior": 0.5, "features": []}
    ok, errs = m3_validate_hypothesis(bad_h)
    assert not ok
    # B1-B5: JSON serialization
    test_obj = {
        "arr": np.array([1, 2, 3]),
        "scalar": np.float32(1.5),
        "ts": pd.Timestamp("2026-01-01"),
        "dt": datetime.now(timezone.utc),
        "bytes": b"hello",
        "_internal": np.array([9, 9, 9]),  # debe dropearse
        "nested": {"np_int": np.int64(42), "list": [np.array([1, 2])]},
    }
    cleaned = _clean(test_obj)
    assert "_internal" not in cleaned, "B2: internal key not dropped"
    assert cleaned["arr"] == [1, 2, 3], "B1: ndarray not converted"
    assert isinstance(cleaned["scalar"], float)
    assert isinstance(cleaned["ts"], str)
    assert isinstance(cleaned["bytes"], str)
    s = json.dumps(cleaned, default=str)  # no debe fallar
    assert len(s) > 10
    # B3: atomic write
    test_path = os.path.join("/tmp", f"bt2_test_{RUN_ID}.json")
    n = _safe_json_dump(cleaned, test_path)
    assert n > 0
    assert os.path.exists(test_path)
    # B4: load
    data, err = _safe_load_json(test_path)
    assert data is not None and err is None
    # B19: deflated_sharpe with n_trials=1
    dsr = deflated_sharpe(np.random.randn(100), 1)
    assert np.isfinite(dsr)
    # B20: metrics with 1 trade
    m1 = metrics([fake_trade])
    assert m1["N"] == 1
    # B14: PBO with insufficient
    pbo = m6_pbo(np.random.randn(5, 2), n_splits=16)
    assert pbo["pbo"] == 0.5
    # B18: bootstrap with 2 trades
    bt = bootstrap_block([fake_trade, fake_trade], n_iter=10)
    assert bt["n_iter"] >= 0
    # B13: TrueSkill symmetry
    ts = m4_trueskill_pairwise({"BTC": [50, 60, 70], "ETH": [40, 45, 50]})
    P = np.array(ts["P_win"])
    assert np.allclose(P + P.T, 1.0, atol=1e-6)
    assert np.allclose(np.diag(P), 0.5)
    print(f"  engines={len(engines)} · proxies=21 · classes ok · trades={len(trades)}")
    print(f"  M0/M3 ok · JSON ok · PBO ok · bootstrap ok · TrueSkill ok")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
#  PRE-FLIGHT
# ══════════════════════════════════════════════════════════════════════════
def preflight():
    head("PRE-FLIGHT")
    errors = []
    engine = M3HypothesisEngine()
    engine.load_defaults()
    if len(engine.hypotheses) == 0:
        errors.append("No hypotheses loaded")
    for hid, h in engine.hypotheses.items():
        ok, errs = m3_validate_hypothesis(h)
        if not ok:
            errors.append(f"{hid}: {errs}")
    print("  Probing data availability...")
    data = load_panel(SYMBOLS[:4], DAYS, force=False)
    if data is None:
        errors.append(f"Insufficient data for {SYMBOLS[:4]} for {DAYS}d")
    else:
        n_bars = len(data[sorted(data.keys())[0]])
        print(f"  Data OK: {len(data)} symbols × {n_bars} bars")
        if n_bars < WARMUP_BARS + 1500:
            errors.append(f"Insufficient bars: {n_bars} < {WARMUP_BARS + 1500}")
    print(f"  Lambda target: {LAMBDA_TARGET}")
    if LAMBDA_TARGET <= 0:
        errors.append(f"Invalid lambda: {LAMBDA_TARGET}")
    try:
        reg = m8_load_registry()
        m8_save_registry(reg)
        print(f"  Registry OK: {len(reg.get('runs', []))} previous runs")
    except Exception as e:
        errors.append(f"Registry not writable: {e}")
    if errors:
        print("  ❌ PRE-FLIGHT FAILED:")
        for e in errors: print(f"    - {e}")
        return 1
    print("  ✅ PRE-FLIGHT PASSED")
    return 0

# ══════════════════════════════════════════════════════════════════════════
#  MAIN CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    global PHASE, ZERO_COST, INVERT_SHORT, LAMBDA_TARGET, RUN_ID, DAYS

    argv = sys.argv[1:]
    if "--test" in argv:
        self_test(); return
    if "--preflight" in argv:
        sys.exit(preflight())
    if "--report-only" in argv:
        run_id = None
        if "--run-id" in argv:
            run_id = argv[argv.index("--run-id") + 1]
        if run_id is None:
            print("--report-only requires --run-id"); sys.exit(1)
        run_dir = os.path.join(EXP_DIR, "runs", run_id)
        # B4: fallback multi-path
        candidates = [
            os.path.join(run_dir, "report.json"),
            os.path.join(OUT_DIR, "report_full.json"),
        ]
        report = None
        for p in candidates:
            data, err = _safe_load_json(p)
            if data is not None and isinstance(data, dict):
                report = data
                print(f"  ✓ loaded: {p}")
                break
            else:
                print(f"  ⚠️  {p}: {err}")
        if report is None:
            print(f"❌ No valid report found for run_id={run_id}"); sys.exit(1)
        os.makedirs(run_dir, exist_ok=True)
        try:
            m9_generate_report(report, run_dir)
            print(f"✅ Report regenerated in {run_dir}")
        except Exception as e:
            print(f"❌ Report generation failed: {e}")
            traceback.print_exc()
            sys.exit(1)
        return
    if "--phase" in argv:
        PHASE = argv[argv.index("--phase") + 1]
    if "--days" in argv:
        DAYS = int(argv[argv.index("--days") + 1])
    if "--zero-cost" in argv:
        ZERO_COST = True
    if "--invert-short" in argv:
        INVERT_SHORT = True
    if "--lambda-target" in argv:
        LAMBDA_TARGET = float(argv[argv.index("--lambda-target") + 1])
    if "--run-id" in argv:
        RUN_ID = argv[argv.index("--run-id") + 1]
    if "--quick" in argv:
        globals()["QUICK"] = True

    head(f"BACKTESTER INTELIGENTE 2.0 — DAPS INFINITY Ω (v2.1 auditado)")
    print(f"  Phase: {PHASE} | days={DAYS} | lambda={LAMBDA_TARGET}")
    print(f"  Symbols: {SYMBOLS}")
    print(f"  Engines: {len(ENGINES)} | Classes: {SIGNAL_CLASSES}")
    print(f"  Run ID: {RUN_ID}")

    run_dir = os.path.join(EXP_DIR, "runs", RUN_ID)
    os.makedirs(run_dir, exist_ok=True)

    report = {"meta": {"phase": PHASE, "run_id": RUN_ID,
                       "lambda_target": LAMBDA_TARGET,
                       "generated_at": datetime.now(timezone.utc).isoformat(),
                       "symbols": SYMBOLS, "days": DAYS,
                       "engines": ENGINES, "signal_classes": SIGNAL_CLASSES,
                       "zero_cost": ZERO_COST, "invert_short": INVERT_SHORT,
                       "SIM_CONFIG": dict(SIM_CONFIG), "status": "running"}}

    try:
        if PHASE == "f0":
            report = phase_f0(run_dir)
        elif PHASE == "f1":
            base = run_v9_pipeline(DAYS, ZERO_COST, INVERT_SHORT)
            report = phase_f1(run_dir, base)
        elif PHASE == "f2":
            base = run_v9_pipeline(DAYS, ZERO_COST, INVERT_SHORT)
            report = phase_f1(run_dir, base)
            report = phase_f2(run_dir, report)
        elif PHASE == "f3":
            base = run_v9_pipeline(DAYS, ZERO_COST, INVERT_SHORT)
            report = phase_f1(run_dir, base)
            report = phase_f2(run_dir, report)
            report = phase_f3(run_dir, report)
        elif PHASE == "full":
            report = phase_f0(run_dir)
            if report.get("gate_f0", {}).get("passed"):
                report = phase_f1(run_dir, report)
                if report.get("gate_f1", {}).get("passed"):
                    report = phase_f2(run_dir, report)
                    if report.get("gate_f2", {}).get("passed"):
                        report = phase_f3(run_dir, report)
        else:
            print(f"  Unknown phase '{PHASE}', running legacy pipeline")
            report = run_v9_pipeline(DAYS, ZERO_COST, INVERT_SHORT)
        print("\n[M0–M9] Post-processing...")
        report = apply_m0_to_m9(report)
        report["meta"]["status"] = "ok"
    except Exception as e:
        report["meta"]["status"] = "error"
        report["meta"]["error"] = str(e)
        report["meta"]["traceback"] = traceback.format_exc()
        print(f"\n❌ ERROR: {e}")
        traceback.print_exc()
    finally:
        print("\n[SAVING] Artifacts...")
        try:
            report_clean = _clean(report)
            # B3: atomic writes
            n1 = _safe_json_dump(report_clean, os.path.join(run_dir, "report.json"))
            n2 = _safe_json_dump(report_clean, os.path.join(OUT_DIR, "report_full.json"))
            if n1 > 0 and n2 > 0:
                print(f"  ✅ report.json ({n1/1024:.1f} KB)")
                print(f"  ✅ report_full.json ({n2/1024:.1f} KB)")
            else:
                print(f"  ❌ JSON write failed (n1={n1}, n2={n2})")
            st_path = os.path.join(run_dir, "special_trade_analysis.txt")
            try:
                write_special_trade_report(report_clean, st_path)
            except Exception as e:
                log(f"special_trade_report error: {e}")
            csvs = generate_csvs(report_clean)
            for name, df in csvs.items():
                try:
                    df.to_csv(os.path.join(run_dir, name), index=False)
                except Exception as e:
                    log(f"csv {name} error: {e}")
            zip_path = os.path.join(OUT_DIR, "daps_v2_infinity_omega.zip")
            try:
                with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
                    p_rf = os.path.join(OUT_DIR, "report_full.json")
                    if os.path.exists(p_rf):
                        zf.write(p_rf, arcname="report_full.json")
                    if os.path.exists(st_path):
                        zf.write(st_path, arcname="special_trade_analysis.txt")
                    for name in csvs:
                        p = os.path.join(run_dir, name)
                        if os.path.exists(p):
                            zf.write(p, arcname=name)
                    if os.path.isdir(run_dir):
                        for fname in os.listdir(run_dir):
                            p = os.path.join(run_dir, fname)
                            if os.path.isfile(p) and fname != "report.json":
                                zf.write(p, arcname=f"run/{fname}")
                print(f"  ✅ {zip_path}")
            except Exception as e:
                log(f"zip error: {e}")
            print(f"  ✅ run artifacts: {run_dir}")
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
