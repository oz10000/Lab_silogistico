#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
daps_golden_doge_scanner.py — GOLDEN DOGE INDICATOR BASED
==========================================================
Scanner SHORT multi-activo con motor DAPS Ω Infinity.

Base: THOR EL VIKINGO ARGENTINO v2.0 (fetch, UI, error-handling intactos)
Motor: DOG Indicator + configuración certificada DAPS Ω
Referencia: DOGE (GOLD) como gold standard

Modos:
  --rank              Ranking global por oportunidad (default)
  --pair A,B          Duelo específico A vs B (DOG-based)
  --pair-all          Matriz de todos los pares
  --rank --pair A,B   Ranking + duelo específico

Columnas nuevas:
  ETA Trade — minutos estimados hasta próxima señal (score velocity)
  Ranking — por calidad de oportunidad
  Probabilidad estimada
  Score actual / Score objetivo / Distancia
  PF / WR / Exp históricos (de DAPS certification)

Uso:
  python daps_golden_doge_scanner.py --rank
  python daps_golden_doge_scanner.py --pair DOGE,XRP
  python daps_golden_doge_scanner.py --rank --pair DOGE,XRP
  python daps_golden_doge_scanner.py --pair-all
  python daps_golden_doge_scanner.py --watch 300
  python daps_golden_doge_scanner.py --config-table
  python daps_golden_doge_scanner.py --test

Pydroid:
  Auto-detecta pantalla chica y usa output compacto (80 cols).
  Forzar: --narrow / --wide
"""

import os, sys, json, time, warnings, argparse, shutil
from datetime import datetime, timezone

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=RuntimeWarning)
np.seterr(divide="ignore", invalid="ignore", over="ignore")

try:
    import requests as _rq
    _HAVE_RQ = True
except ImportError:
    _HAVE_RQ = False
    import urllib.request, urllib.parse

# ══════════════════════════════════════════════════════════════════════════
# CONFIG — PRESERVADO DE THOR
# ══════════════════════════════════════════════════════════════════════════
BASE_DIR  = os.path.dirname(os.path.abspath(__file__)) if "__file__" in dir() else os.getcwd()
CACHE_DIR = os.path.join(BASE_DIR, "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

DEFAULT_SYMBOLS = "BTC,ETH,SOL,XRP,DOGE,ADA,AVAX,LINK,BNB,LTC"
WARMUP_BARS     = 250
MIN_BARS_DOG    = 500        # DOG necesita warmup para z-score estable

# ── Colores ──
RESET = "\033[0m"; BOLD = "\033[1m"
GREEN = "\033[92m"; RED = "\033[91m"; YELLOW = "\033[93m"
CYAN  = "\033[96m"; GRAY = "\033[90m"; MAGENTA = "\033[95m"

def _col(s, st):
    return {
        "LISTO": GREEN + BOLD,
        "PREPARANDO": YELLOW,
        "ESPERANDO": GRAY,
        "GATE": RED,
        "RECHAZADO": RED,
        "SIN_CONFIG": GRAY,
    }.get(st, "") + s + RESET

# ══════════════════════════════════════════════════════════════════════════
# DAPS Ω INFINITY — CONFIGURACIÓN CERTIFICADA POR ACTIVO
# (frozen · from Infinity Lab · DOGE = GOLD reference)
# ══════════════════════════════════════════════════════════════════════════
DAPS_ASSETS = {
    # ─── GOLD (operar full confianza) ───────────────────────────────────
    "DOGE": {
        "cert": "GOLD", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["EU", "USA"], "days": [0, 1, 2, 3, 4],
        "pf": 1.926, "exp": 16.64, "wr": 64.29, "n": 14, "dd": -1.40,
        "lev": 10, "conf": 80, "thr": 20.0,
    },
    "XRP": {
        "cert": "GOLD", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 2.5, "be_s": 0.25,
        "sess": ["EU", "USA"], "days": [1, 3, 4],
        "pf": 1.914, "exp": 13.08, "wr": 43.48, "n": 23, "dd": -1.20,
        "lev": 10, "conf": 71, "thr": 20.0,
    },
    # ─── SILVER ─────────────────────────────────────────────────────────
    "BTC": {
        "cert": "SILVER", "sl_m": "dyn", "sl_v": 4.0, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["EU", "USA"], "days": [1, 4],
        "pf": 1.066, "exp": 1.12, "wr": 51.85, "n": 27, "dd": -1.26,
        "lev": 15, "conf": 62, "thr": 20.0,
    },
    "SOL": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 1.5, "be_s": 0.25,
        "sess": ["EU"], "days": [0, 4],
        "pf": 1.151, "exp": 2.60, "wr": 53.85, "n": 26, "dd": -1.71,
        "lev": 7, "conf": 61, "thr": 20.0,
    },
    "LINK": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 2.5, "be_s": 0.20,
        "sess": ["EU"], "days": [3, 4],
        "pf": 1.658, "exp": 12.06, "wr": 47.06, "n": 17, "dd": -1.57,
        "lev": 7, "conf": 70, "thr": 20.0,
    },
    "HYPE": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["EU", "USA"], "days": [1, 4, 6],
        "pf": 2.119, "exp": 32.51, "wr": 57.89, "n": 19, "dd": -2.22,
        "lev": 10, "conf": 78, "thr": 20.0,
    },
    "YFI": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 2.0, "be_s": 0.25,
        "sess": ["EU"], "days": [0, 4],
        "pf": 3.874, "exp": 36.79, "wr": 50.00, "n": 14, "dd": -0.86,
        "lev": 10, "conf": 79, "thr": 20.0,
    },
    "AAVE": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 2.5, "be_s": 0.25,
        "sess": ["EU"], "days": [0, 5],
        "pf": 2.380, "exp": 32.76, "wr": 53.33, "n": 15, "dd": -1.23,
        "lev": 10, "conf": 76, "thr": 20.0,
    },
    "XSKHY": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": 1.5, "be_s": 0.25,
        "sess": ["EU"], "days": [2, 3],
        "pf": 4.816, "exp": 38.75, "wr": 38.46, "n": 13, "dd": -0.67,
        "lev": 10, "conf": 77, "thr": 20.0,
    },
    "XSOXL": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["EU"], "days": [1, 2],
        "pf": 3.878, "exp": 76.44, "wr": 38.46, "n": 13, "dd": -2.59,
        "lev": 5, "conf": 72, "thr": 20.0,
    },
    "XTSM": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["EU"], "days": [1, 2],
        "pf": 2.495, "exp": 23.57, "wr": 60.00, "n": 15, "dd": -1.51,
        "lev": 10, "conf": 76, "thr": 20.0,
    },
    "XMRVL": {
        "cert": "SILVER", "sl_m": "atr", "sl_v": 2.5, "tp_m": "rr", "tp_v": 2.5,
        "be_t": None, "be_s": 0.0,
        "sess": ["USA"], "days": [0],
        "pf": 2.790, "exp": 63.35, "wr": 60.00, "n": 10, "dd": -1.77,
        "lev": 7, "conf": 74, "thr": 20.0,
    },
    # ─── REJECTED (visibles pero NO operables) ──────────────────────────
    "ETH": {"cert": "REJECTED", "pf": 0.696, "exp": -3.41, "wr": 52.94,
            "n": 17, "dd": -0.83, "conf": 8, "thr": 20.0,
            "sess": [], "days": [], "lev": 0, "sl_m": None, "sl_v": None,
            "tp_m": None, "tp_v": None, "be_t": None, "be_s": 0.0},
    "BNB": {"cert": "REJECTED", "pf": 0.893, "exp": -1.96, "wr": 18.52,
            "n": 27, "dd": -3.18, "conf": 12, "thr": 20.0,
            "sess": [], "days": [], "lev": 0, "sl_m": None, "sl_v": None,
            "tp_m": None, "tp_v": None, "be_t": None, "be_s": 0.0},
    "LTC": {"cert": "REJECTED", "pf": 1.141, "exp": 3.75, "wr": 50.00,
            "n": 20, "dd": -2.78, "conf": 30, "thr": 20.0,
            "sess": [], "days": [], "lev": 0, "sl_m": None, "sl_v": None,
            "tp_m": None, "tp_v": None, "be_t": None, "be_s": 0.0},
}

# ══════════════════════════════════════════════════════════════════════════
# UTILS — PRESERVADO DE THOR
# ══════════════════════════════════════════════════════════════════════════
def _safe_tanh(x, clip=10.0):
    is_series = isinstance(x, pd.Series)
    a = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0,
                      posinf=clip, neginf=-clip)
    out = np.tanh(np.clip(a, -clip, clip))
    return pd.Series(out, index=x.index) if is_series else out

def _to_score(raw, w=500, min_periods=100, sd_floor=1e-6):
    """DOG z-score → 0..100 · w=500, min_periods=100 (DOG signature)."""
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

def _session_of(hour_utc):
    if 0 <= hour_utc < 8:  return "ASIA"
    if 8 <= hour_utc < 16: return "EU"
    return "USA"

# ══════════════════════════════════════════════════════════════════════════
# HTTP + FALLBACKS — PRESERVADO DE THOR
# ══════════════════════════════════════════════════════════════════════════
def _http_json(url, params=None, timeout=20, retries=3):
    for attempt in range(retries):
        try:
            if _HAVE_RQ:
                r = _rq.get(url, params=params or {}, timeout=timeout,
                            headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 ** attempt)
                    continue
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
    if df is None or df.empty:
        return None
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "timestamp" not in df.columns:
        return None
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
    if not rows:
        return None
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

def fetch_recent(symbol, bars, offline=False):
    days_needed = max(1, int(bars / 1440) + 1)
    min_accept = int(bars * 0.5)
    cache_f = os.path.join(CACHE_DIR, f"{symbol}_recent.csv")

    if offline and os.path.exists(cache_f):
        try:
            df = _normalize(pd.read_csv(cache_f))
            return df.tail(bars).reset_index(drop=True) if df is not None else None
        except Exception:
            return None

    for name in EXCHAIN:
        try:
            df = FETCHERS[name](symbol, days_needed)
            if df is not None and len(df) >= min_accept:
                tail = df.tail(bars).reset_index(drop=True)
                try: tail.to_csv(cache_f, index=False)
                except Exception: pass
                print(f"    [{symbol}] ✅ {name}: {len(tail)} velas")
                return tail
        except Exception as e:
            print(f"    [{symbol}] ❌ {name}: {type(e).__name__}")
    print(f"    [{symbol}] 🔴 todos los fallbacks fallaron")
    return None

# ══════════════════════════════════════════════════════════════════════════
# INDICADORES — PRESERVADO DE THOR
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

def adx(df, p=14):
    n = len(df)
    if n < 2: return np.full(n, np.nan, dtype=np.float32)
    h, l, c = (df["high"].astype(float).values,
               df["low"].astype(float).values,
               df["close"].astype(float).values)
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
# DOG INDICATOR SCORE — FROZEN COEFFICIENTS
# ══════════════════════════════════════════════════════════════════════════
def compute_dog_score(df):
    """
    DOG Indicator scoring — coefficients frozen.
    Returns (score_series[float], atr_series[float], components_dict).
    All internal coefficients match the DAPS Infinity reference exactly.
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
    comps = {
        "momentum": sc_m, "trend": sc_t, "volume": sc_v,
        "weakness": sc_w, "structure": sc_s,
    }
    return score, atr_series, comps

# ══════════════════════════════════════════════════════════════════════════
# ETA TRADE — TIME TO NEXT SIGNAL (score velocity based)
# ══════════════════════════════════════════════════════════════════════════
def compute_eta(score_series, threshold, minutes_per_bar=1):
    """
    Estimate minutes until score crosses below threshold.
    Uses linear regression on last 30 score values to compute velocity.
    Returns dict with status, eta_min, distance, velocity.
    """
    if len(score_series) < 30:
        cur = float(score_series[-1]) if len(score_series) else 50.0
        return {"status": "SIN_SEÑAL", "eta_min": None,
                "distance": cur - threshold, "velocity": 0.0}

    current = float(score_series[-1])
    distance = current - threshold

    if distance <= 0:
        return {"status": "ACTIVO", "eta_min": 0.0,
                "distance": distance, "velocity": 0.0}

    # Velocity via linear fit on last 30 values
    x = np.arange(30, dtype=float)
    y = np.asarray(score_series[-30:], dtype=float)
    try:
        velocity = float(np.polyfit(x, y, 1)[0])  # points per bar
    except Exception:
        velocity = 0.0

    # Only "approaching" if velocity is negative (score dropping toward trigger)
    if velocity >= -0.001:
        return {"status": "SIN_SEÑAL", "eta_min": None,
                "distance": distance, "velocity": velocity}

    bars_to = distance / abs(velocity)
    eta_min = bars_to * minutes_per_bar
    return {"status": "APROXIMANDO", "eta_min": eta_min,
            "distance": distance, "velocity": velocity}

def format_eta(eta_result):
    """Format ETA dict to human-readable string (fits 9 chars)."""
    if eta_result is None:
        return "sin cfg"
    st = eta_result["status"]
    if st == "ACTIVO":
        return "NOW"
    if st == "SIN_SEÑAL":
        return "sin señal"
    eta = eta_result.get("eta_min")
    if eta is None:
        return "sin señal"
    if eta < 1:
        return "ahora"
    if eta < 60:
        return f"≈{int(round(eta))}min"
    if eta < 120:
        return "≈1h"
    if eta < 1440:
        return f"≈{int(round(eta / 60))}h"
    return f"≈{int(round(eta / 1440))}d"

# ══════════════════════════════════════════════════════════════════════════
# OPPORTUNITY SCORING — RANKING QUALITY
# ══════════════════════════════════════════════════════════════════════════
def _opportunity_score(cur_score, thr, cfg, sess_ok, day_ok, distance):
    """
    Composite opportunity score (0-100). Higher = better short opportunity.
    Factors: proximity to trigger, historical quality, filters, confidence.
    """
    if cfg is None or cfg["cert"] == "REJECTED":
        return 0.0

    # Base: proximity to trigger (lower distance = better)
    if distance is not None and distance <= 0:
        prox = 40.0   # already triggered
    elif distance is not None and distance < 15:
        prox = 30.0 - distance * 1.5   # approaching
    else:
        prox = max(0.0, 20.0 - (distance or 20) * 0.5)

    # Historical quality
    hist = (min(15, cfg["pf"] * 3) +
            min(15, max(0, cfg["exp"]) / 3.0) +
            cfg["wr"] * 0.15)

    # Filters
    filt = (5.0 if sess_ok else 0.0) + (5.0 if day_ok else 0.0)

    # Cert tier bonus
    tier = {"GOLD": 15.0, "SILVER": 5.0, "REJECTED": 0.0}.get(cfg["cert"], 0.0)

    # Confidence
    conf = cfg["conf"] * 0.15

    return prox + hist + filt + tier + conf

def estimate_probability(cur_score, thr, cfg, sess_ok, day_ok):
    """Estimate success probability % based on historical WR × filters."""
    if cfg is None or cfg["cert"] == "REJECTED":
        return 0.0
    p = cfg["wr"]
    p *= 1.10 if sess_ok else 0.70
    p *= 1.05 if day_ok else 0.75
    if cur_score is not None and cur_score < thr:
        p *= 1.15  # active signal bonus
    return min(95.0, max(0.0, p))

def determine_state(cur_score, thr, cfg, sess_ok, day_ok):
    """Determine operational state."""
    if cfg is None:
        return "SIN_CONFIG"
    if cfg["cert"] == "REJECTED":
        return "RECHAZADO"
    if cur_score is not None and cur_score < thr:
        if sess_ok and day_ok:
            return "LISTO"
        else:
            return "GATE"
    if cur_score is not None and cur_score < thr + 5:
        return "PREPARANDO"
    return "ESPERANDO"

# ══════════════════════════════════════════════════════════════════════════
# RANKING ENGINE — DAPS DOG-BASED
# ══════════════════════════════════════════════════════════════════════════
def rank_daps_candidates(data):
    """Rank all assets by opportunity quality using DOG Indicator."""
    now = datetime.now(timezone.utc)
    cur_hour = now.hour
    cur_dow = now.weekday()
    cur_sess = _session_of(cur_hour)

    results = []
    for sym, df in data.items():
        if df is None or len(df) < MIN_BARS_DOG:
            continue
        try:
            score_series, atr_series, _ = compute_dog_score(df)
            cur_score = float(score_series[-1])
            cur_price = float(df["close"].values[-1])
            cur_atr = float(atr_series[-1]) if np.isfinite(atr_series[-1]) else 0.0
        except Exception as e:
            print(f"    [{sym}] error score: {e}")
            continue

        cfg = DAPS_ASSETS.get(sym)
        thr = cfg["thr"] if cfg else 20.0
        distance = cur_score - thr

        # Session/day filters
        sess_ok = (cur_sess in cfg["sess"]) if (cfg and cfg["sess"]) else True
        day_ok = (cur_dow in cfg["days"]) if (cfg and cfg["days"]) else True

        # ETA
        eta = compute_eta(score_series, thr)
        eta_str = format_eta(eta)

        # State
        state = determine_state(cur_score, thr, cfg, sess_ok, day_ok)

        # Probability
        prob = estimate_probability(cur_score, thr, cfg, sess_ok, day_ok)

        # Opportunity score
        opp = _opportunity_score(cur_score, thr, cfg, sess_ok, day_ok, distance)

        # Historical data (if config)
        hist_pf = cfg["pf"] if cfg else 0.0
        hist_wr = cfg["wr"] if cfg else 0.0
        hist_exp = cfg["exp"] if cfg else 0.0
        cert = cfg["cert"] if cfg else "SIN_CONFIG"

        results.append({
            "asset": sym,
            "cert": cert,
            "state": state,
            "score": round(cur_score, 2),
            "target": thr,
            "distance": round(distance, 2),
            "eta_str": eta_str,
            "eta_result": eta,
            "opportunity": round(opp, 1),
            "probability": round(prob, 1),
            "hist_pf": round(hist_pf, 2),
            "hist_wr": round(hist_wr, 1),
            "hist_exp": round(hist_exp, 1),
            "sess_ok": sess_ok,
            "day_ok": day_ok,
            "price": round(cur_price, 6),
            "atr": round(cur_atr, 6),
        })

    # Sort by opportunity (descending)
    results.sort(key=lambda r: -r["opportunity"])
    for i, r in enumerate(results):
        r["rank"] = i + 1
    return results

# ══════════════════════════════════════════════════════════════════════════
# RENDER RANKING — NARROW (Pydroid) / WIDE
# ══════════════════════════════════════════════════════════════════════════
def _detect_narrow():
    try:
        return shutil.get_terminal_size((80, 24)).columns < 100
    except Exception:
        return True

def render_ranking(results, narrow=None):
    if narrow is None:
        narrow = _detect_narrow()
    if narrow:
        _render_ranking_narrow(results)
    else:
        _render_ranking_wide(results)

def _render_ranking_narrow(results):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("─" * 78)
    print(f" ⚡ GOLDEN DOGE SCANNER  ·  {ts}")
    print(f"   Reference: DOGE (GOLD) · DOG Indicator · DAPS Ω Infinity")
    print("─" * 78)
    print(f" {'#':>2} {'SYM':6s} {'CERT':4s} {'STATE':10s} "
          f"{'SCORE':>5s} {'TGT':>4s} {'DIST':>6s} "
          f"{'ETA':9s} {'PROB':>4s} {'PF':>4s} {'WR':>5s} {'EXP':>6s}")
    print(" " + "─" * 76)

    for r in results:
        state_col = _col(r["state"], r["state"])
        # Truncate state to 10 chars for narrow
        st_disp = r["state"][:10]
        prob_s = f"{int(r['probability'])}%"
        print(f" {r['rank']:>2} {r['asset']:6s} {r['cert'][:4]:4s} "
              f"{_col(st_disp, r['state']):10s} "
              f"{r['score']:>5.1f} {r['target']:>4.0f} "
              f"{r['distance']:>+6.1f} {r['eta_str']:9s} "
              f"{prob_s:>4s} {r['hist_pf']:>4.2f} "
              f"{r['hist_wr']:>4.1f}% {r['hist_exp']:>+6.1f}")

    # Summary
    listos = [r for r in results if r["state"] == "LISTO"]
    prep = [r for r in results if r["state"] == "PREPARANDO"]
    esper = [r for r in results if r["state"] == "ESPERANDO"]
    sin_cfg = [r for r in results if r["state"] in ("SIN_CONFIG", "RECHAZADO")]

    print()
    print(f" {GREEN}{BOLD}⚡ LISTOS: {len(listos)}{RESET}  "
          f"·  🟡 PREPARANDO: {len(prep)}  "
          f"·  ⚪ ESPERANDO: {len(esper)}  "
          f"·  ⛔ SIN/CONFIG: {len(sin_cfg)}")

    if listos:
        print(f"\n {GREEN}{BOLD}🎯 TOP OPORTUNIDADES AHORA:{RESET}")
        for r in listos[:3]:
            print(f"   → SHORT {r['asset']}  "
                  f"score={r['score']}  dist={r['distance']:+.1f}  "
                  f"conf={int(r['probability'])}%")
            if r["cert"] in ("GOLD", "SILVER"):
                cfg = DAPS_ASSETS.get(r["asset"], {})
                sl_price = r["price"] * (1 + (cfg.get("sl_v", 2.5) *
                                              r["atr"] / r["price"]))
                print(f"      entry={r['price']}  SL≈{sl_price:.6f}  "
                      f"lev≤{cfg.get('lev', 1)}x")
    print()

def _render_ranking_wide(results):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("═" * 128)
    print(f"  ⚡ GOLDEN DOGE SCANNER  ·  {ts}")
    print(f"  Reference: DOGE (GOLD) · DOG Indicator · DAPS Ω Infinity · "
          f"{len(results)} assets")
    print("═" * 128)
    print(f"  {'#':>2}  {'SYM':7s}  {'CERT':7s}  {'STATE':12s}  "
          f"{'SCORE':>6s}  {'TARGET':>6s}  {'DIST':>7s}  "
          f"{'ETA':>9s}  {'RANK':>5s}  {'PROB':>5s}  "
          f"{'PF':>6s}  {'WR':>6s}  {'EXP':>7s}  "
          f"{'SESS':>3s}  {'DAY':>3s}")
    print("  " + "─" * 124)

    for r in results:
        s_ok = "✓" if r["sess_ok"] else "·"
        d_ok = "✓" if r["day_ok"] else "·"
        prob_s = f"{int(r['probability'])}%"
        print(f"  {r['rank']:>2}  {r['asset']:7s}  {r['cert']:7s}  "
              f"{_col(r['state'], r['state']):12s}  "
              f"{r['score']:>6.2f}  {r['target']:>6.0f}  "
              f"{r['distance']:>+7.2f}  {r['eta_str']:>9s}  "
              f"{r['opportunity']:>5.1f}  {prob_s:>5s}  "
              f"{r['hist_pf']:>6.2f}  {r['hist_wr']:>5.1f}%  "
              f"{r['hist_exp']:>+7.1f}  "
              f"{s_ok:>3s}  {d_ok:>3s}")

    listos = [r for r in results if r["state"] == "LISTO"]
    if listos:
        print()
        print(f"  {GREEN}{BOLD}🎯 {len(listos)} LISTO(S) AHORA:{RESET}")
        for r in listos[:5]:
            print(f"    → SHORT {r['asset']}  "
                  f"score={r['score']}  target={r['target']}  "
                  f"prob={r['probability']}%")
    print()

# ══════════════════════════════════════════════════════════════════════════
# DUEL ANALYSIS — DAPS DOG-BASED
# ══════════════════════════════════════════════════════════════════════════
def analyze_duel_daps(sym_a, sym_b, data):
    """Compare two assets for short opportunity using DOG scores."""
    ca = DAPS_ASSETS.get(sym_a)
    cb = DAPS_ASSETS.get(sym_b)

    if sym_a not in data or sym_b not in data:
        return {"error": "missing_data", "pair": (sym_a, sym_b)}

    df_a = data[sym_a]; df_b = data[sym_b]
    if len(df_a) < MIN_BARS_DOG or len(df_b) < MIN_BARS_DOG:
        return {"error": "insufficient_data", "pair": (sym_a, sym_b)}

    try:
        score_a, atr_a, _ = compute_dog_score(df_a)
        score_b, atr_b, _ = compute_dog_score(df_b)
    except Exception as e:
        return {"error": f"score_failed: {e}", "pair": (sym_a, sym_b)}

    cur_a = float(score_a[-1]); cur_b = float(score_b[-1])
    price_a = float(df_a["close"].values[-1])
    price_b = float(df_b["close"].values[-1])
    atr_va = float(atr_a[-1]) if np.isfinite(atr_a[-1]) else 0.0
    atr_vb = float(atr_b[-1]) if np.isfinite(atr_b[-1]) else 0.0

    thr_a = ca["thr"] if ca else 20.0
    thr_b = cb["thr"] if cb else 20.0
    dist_a = cur_a - thr_a
    dist_b = cur_b - thr_b

    eta_a = compute_eta(score_a, thr_a)
    eta_b = compute_eta(score_b, thr_b)

    now = datetime.now(timezone.utc)
    cur_hour = now.hour; cur_dow = now.weekday()
    cur_sess = _session_of(cur_hour)

    sess_ok_a = (cur_sess in ca["sess"]) if (ca and ca["sess"]) else True
    day_ok_a = (cur_dow in ca["days"]) if (ca and ca["days"]) else True
    sess_ok_b = (cur_sess in cb["sess"]) if (cb and cb["sess"]) else True
    day_ok_b = (cur_dow in cb["days"]) if (cb and cb["days"]) else True

    opp_a = _opportunity_score(cur_a, thr_a, ca, sess_ok_a, day_ok_a, dist_a)
    opp_b = _opportunity_score(cur_b, thr_b, cb, sess_ok_b, day_ok_b, dist_b)

    prob_a = estimate_probability(cur_a, thr_a, ca, sess_ok_a, day_ok_a)
    prob_b = estimate_probability(cur_b, thr_b, cb, sess_ok_b, day_ok_b)

    # Verdict
    if abs(opp_a - opp_b) < 5.0:
        verdict = "TIE"
    elif opp_a > opp_b:
        verdict = sym_a
    else:
        verdict = sym_b

    confidence = min(1.0, abs(opp_a - opp_b) / 100.0)

    # Reasons
    reasons = []
    if verdict != "TIE":
        w = verdict
        l = sym_b if w == sym_a else sym_a
        w_cfg = ca if w == sym_a else cb
        l_cfg = cb if w == sym_a else ca
        w_opp = opp_a if w == sym_a else opp_b
        l_opp = opp_b if w == sym_a else opp_a
        w_score = cur_a if w == sym_a else cur_b
        l_score = cur_b if w == sym_a else cur_a

        reasons.append(f"✓ {w} mayor oportunidad ({w_opp:.1f} vs {l_opp:.1f})")

        if w_score < l_score:
            reasons.append(f"✓ {w} más extremo ({w_score:.1f} vs {l_score:.1f})")

        if w_cfg and l_cfg:
            if w_cfg["pf"] > l_cfg["pf"]:
                reasons.append(f"✓ {w} mejor PF ({w_cfg['pf']:.2f} vs {l_cfg['pf']:.2f})")
            if w_cfg["exp"] > l_cfg["exp"]:
                reasons.append(f"✓ {w} mejor Exp ({w_cfg['exp']:+.1f} vs {l_cfg['exp']:+.1f} bps)")
            if w_cfg["wr"] > l_cfg["wr"]:
                reasons.append(f"✓ {w} mejor WR ({w_cfg['wr']:.1f}% vs {l_cfg['wr']:.1f}%)")

        w_cert = w_cfg["cert"] if w_cfg else "SIN_CONFIG"
        l_cert = l_cfg["cert"] if l_cfg else "SIN_CONFIG"
        if w_cert != l_cert:
            reasons.append(f"✓ {w} cert={w_cert} vs {l} cert={l_cert}")

    # Suggestion
    if verdict == sym_a and ca and ca["cert"] in ("GOLD", "SILVER"):
        entry, atr_w = price_a, atr_va
        cfg_w = ca
    elif verdict == sym_b and cb and cb["cert"] in ("GOLD", "SILVER"):
        entry, atr_w = price_b, atr_vb
        cfg_w = cb
    else:
        entry, atr_w, cfg_w = None, None, None

    suggestion = None
    if entry and atr_w and cfg_w:
        sl_val = cfg_w["sl_v"]
        tp_val = cfg_w["tp_v"]
        sl_mode = cfg_w["sl_m"]
        if sl_mode == "atr":
            sl_p = entry + sl_val * atr_w
        else:
            sl_p = entry * 1.02
        sl_dist = (sl_p - entry) / entry
        tp_p = entry * (1 - sl_dist * tp_val)
        suggestion = {
            "asset": verdict,
            "entry": entry,
            "sl": sl_p,
            "tp": tp_p,
            "atr": atr_w,
            "lev": cfg_w["lev"],
            "cert": cfg_w["cert"],
        }

    return {
        "pair": (sym_a, sym_b),
        "verdict": verdict,
        "confidence": round(confidence, 2),
        "score_a": round(cur_a, 2), "score_b": round(cur_b, 2),
        "thr_a": thr_a, "thr_b": thr_b,
        "dist_a": round(dist_a, 2), "dist_b": round(dist_b, 2),
        "eta_a": eta_a, "eta_b": eta_b,
        "opp_a": round(opp_a, 1), "opp_b": round(opp_b, 1),
        "prob_a": round(prob_a, 1), "prob_b": round(prob_b, 1),
        "gate_a": sess_ok_a and day_ok_a,
        "gate_b": sess_ok_b and day_ok_b,
        "cfg_a": ca, "cfg_b": cb,
        "reasons": reasons,
        "suggestion": suggestion,
    }

def render_pair_duel(r, narrow=None):
    if narrow is None:
        narrow = _detect_narrow()
    if narrow:
        _render_pair_duel_narrow(r)
    else:
        _render_pair_duel_wide(r)

def _render_pair_duel_wide(r):
    if "error" in r:
        print(f"  ❌ Duelo error: {r['error']} {r.get('pair')}")
        return
    a, b = r["pair"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("═" * 92)
    print(f"  ⚔️  DUELO DOG: {a} vs {b}   ·   {ts}")
    print("═" * 92)

    v = r["verdict"]
    if v == "TIE":
        print(f"  {YELLOW}⚖️  EMPATE técnico "
              f"(opp diff={abs(r['opp_a']-r['opp_b']):.1f}){RESET}")
    else:
        print(f"  {GREEN}{BOLD}🎯 SHORT {v}{RESET}  "
              f"(confianza {r['confidence']:.2f})")

    print()
    print(f"  {'DIMENSIÓN':16s}  {a:>12s}  {b:>12s}  {'GANADOR':>10s}")
    print("  " + "─" * 60)

    def row(name, va, vb, fmt="{:.2f}", higher_better=True):
        if higher_better:
            w = a if va > vb + 0.01 else (b if vb > va + 0.01 else "-")
        else:
            w = a if va < vb - 0.01 else (b if vb < va - 0.01 else "-")
        print(f"  {name:16s}  {fmt.format(va):>12s}  {fmt.format(vb):>12s}  {w:>10s}")

    row("Score actual", r["score_a"], r["score_b"])
    row("Score objetivo", r["thr_a"], r["thr_b"], "{:.0f}")
    row("Distancia", r["dist_a"], r["dist_b"], "{:+.1f}", higher_better=False)
    print(f"  {'ETA':16s}  {format_eta(r['eta_a']):>12s}  "
          f"{format_eta(r['eta_b']):>12s}")
    print("  " + "─" * 60)
    row("Oportunidad", r["opp_a"], r["opp_b"], "{:.1f}")
    row("Probabilidad %", r["prob_a"], r["prob_b"], "{:.1f}")
    print("  " + "─" * 60)
    if r["cfg_a"]:
        ca = r["cfg_a"]
        print(f"  {'Certificación':16s}  {ca['cert']:>12s}", end="")
    else:
        print(f"  {'Certificación':16s}  {'SIN CONFIG':>12s}", end="")
    if r["cfg_b"]:
        cb = r["cfg_b"]
        print(f"  {cb['cert']:>12s}")
    else:
        print(f"  {'SIN CONFIG':>12s}")

    if r["cfg_a"] and r["cfg_b"]:
        row("PF histórico", r["cfg_a"]["pf"], r["cfg_b"]["pf"])
        row("WR histórico %", r["cfg_a"]["wr"], r["cfg_b"]["wr"], "{:.1f}")
        row("Expectancy bps", r["cfg_a"]["exp"], r["cfg_b"]["exp"], "{:+.1f}")
        row("Drawdown %", r["cfg_a"]["dd"], r["cfg_b"]["dd"], "{:+.2f}",
            higher_better=True)
        row("Confianza hist", r["cfg_a"]["conf"], r["cfg_b"]["conf"], "{:.0f}")

    ga = "✓" if r["gate_a"] else "✗"
    gb = "✓" if r["gate_b"] else "✗"
    print(f"\n  Gates {a}: {ga}    |    {b}: {gb}")

    if r["reasons"]:
        print()
        print(f"  {BOLD}📊 Razones:{RESET}")
        for reason in r["reasons"]:
            print(f"    {reason}")

    s = r.get("suggestion")
    if s:
        print()
        print(f"  {BOLD}🔧 Sugerencia operativa:{RESET}")
        print(f"    SHORT {s['asset']}  (cert {s['cert']})")
        print(f"    entry = {s['entry']}")
        print(f"    SL    = {s['sl']:.6f}")
        print(f"    TP    = {s['tp']:.6f}")
        print(f"    lev≤  = {s['lev']}x")
    print()

def _render_pair_duel_narrow(r):
    if "error" in r:
        print(f" ❌ Duelo error: {r['error']}")
        return
    a, b = r["pair"]
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("─" * 78)
    print(f" ⚔️  DUELO DOG: {a} vs {b}")
    print(f" {ts}")
    print("─" * 78)

    v = r["verdict"]
    if v == "TIE":
        print(f" {YELLOW}⚖️  EMPATE (opp diff="
              f"{abs(r['opp_a']-r['opp_b']):.1f}){RESET}")
    else:
        print(f" {GREEN}{BOLD}🎯 SHORT {v}{RESET}  "
              f"(conf={r['confidence']:.2f})")

    print()
    print(f" {'DIM':14s}  {a:>10s}  {b:>10s}  {'+':>3s}")
    print(" " + "─" * 44)

    def row(name, va, vb, fmt="{:.2f}", higher=True):
        if higher:
            w = "+" if va > vb + 0.01 else ("-" if vb > va + 0.01 else "=")
        else:
            w = "+" if va < vb - 0.01 else ("-" if vb < va - 0.01 else "=")
        print(f" {name:14s}  {fmt.format(va):>10s}  "
              f"{fmt.format(vb):>10s}  {w:>3s}")

    row("Score", r["score_a"], r["score_b"])
    row("Target", r["thr_a"], r["thr_b"], "{:.0f}")
    row("Distancia", r["dist_a"], r["dist_b"], "{:+.1f}", higher=False)

    print(f" {'ETA':14s}  {format_eta(r['eta_a']):>10s}  "
          f"{format_eta(r['eta_b']):>10s}")

    print(" " + "─" * 44)
    row("Oportunidad", r["opp_a"], r["opp_b"], "{:.1f}")
    row("Prob %", r["prob_a"], r["prob_b"], "{:.1f}")

    if r["cfg_a"] and r["cfg_b"]:
        print(" " + "─" * 44)
        row("PF", r["cfg_a"]["pf"], r["cfg_b"]["pf"])
        row("WR %", r["cfg_a"]["wr"], r["cfg_b"]["wr"], "{:.1f}")
        row("Exp bps", r["cfg_a"]["exp"], r["cfg_b"]["exp"], "{:+.1f}")

    ga = "✓" if r["gate_a"] else "✗"
    gb = "✓" if r["gate_b"] else "✗"
    print(f"\n Gates: {a}={ga} | {b}={gb}")

    if r["reasons"]:
        print(f"\n {BOLD}Razones:{RESET}")
        for reason in r["reasons"][:6]:
            print(f"   {reason}")

    s = r.get("suggestion")
    if s:
        print(f"\n {GREEN}SHORT {s['asset']} ({s['cert']}){RESET}")
        print(f"   entry = {s['entry']}")
        print(f"   SL    = {s['sl']:.6f}")
        print(f"   TP    = {s['tp']:.6f}")
        print(f"   lev≤  = {s['lev']}x")
    print()

# ══════════════════════════════════════════════════════════════════════════
# DUEL MATRIX — DAPS DOG-BASED
# ══════════════════════════════════════════════════════════════════════════
def render_duel_matrix(pairs_results, syms, narrow=None):
    if narrow is None:
        narrow = _detect_narrow()

    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("─" * 78)
    print(f" ⚔️  MATRIZ DE OPORTUNIDAD  ·  {ts}")
    print(f"     (+) = row mejor short   (-) = col mejor short")
    print("─" * 78)

    diffs = {}
    for r in pairs_results:
        if "error" in r: continue
        a, b = r["pair"]
        d = r["opp_a"] - r["opp_b"]
        diffs[(a, b)] = d
        diffs[(b, a)] = -d

    print(f"  {'':8s}", end="")
    for s in syms:
        print(f" {s[:5]:>6s}", end="")
    print()
    print("  " + "-" * (8 + 7 * len(syms)))

    for a in syms:
        print(f"  {a:8s}", end="")
        for b in syms:
            if a == b:
                print(f" {'─':>6s}", end="")
            elif (a, b) in diffs:
                d = diffs[(a, b)]
                if d > 5.0: color = GREEN
                elif d < -5.0: color = RED
                else: color = GRAY
                print(f" {color}{d:>+6.1f}{RESET}", end="")
            else:
                print(f" {'?':>6s}", end="")
        print()
    print()

    valid = [r for r in pairs_results if "error" not in r]
    top = sorted(valid, key=lambda r: abs(r["opp_a"]-r["opp_b"]),
                 reverse=True)[:5]
    if top:
        print(f"  {BOLD}🔥 Top 5 duelos más claros:{RESET}")
        for r in top:
            a, b = r["pair"]
            v = r["verdict"]
            v_disp = f"SHORT {v}" if v != "TIE" else "TIE"
            print(f"    {a:6s} vs {b:6s}  →  "
                  f"{GREEN if v != 'TIE' else GRAY}{v_disp:12s}{RESET}  "
                  f"(opp {r['opp_a']:.0f} vs {r['opp_b']:.0f}, "
                  f"conf {r['confidence']:.2f})")
    print()

# ══════════════════════════════════════════════════════════════════════════
# BANNER
# ══════════════════════════════════════════════════════════════════════════
def print_banner():
    print()
    print("  ╔═══════════════════════════════════════════════════════════╗")
    print("  ║  🐕 GOLDEN DOGE INDICATOR BASED  ·  DAPS Ω INFINITY      ║")
    print("  ║  Scanner SHORT multi-activo · Duelos DOG-based           ║")
    print("  ╚═══════════════════════════════════════════════════════════╝")

# ══════════════════════════════════════════════════════════════════════════
# CONFIG TABLE (nueva utilidad)
# ══════════════════════════════════════════════════════════════════════════
def print_config_table():
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print()
    print("─" * 78)
    print(f" 📋 DAPS Ω CONFIG TABLE  ·  {ts}")
    print("─" * 78)
    print(f" {'SYM':6s} {'CERT':8s} {'PF':>5s} {'WR':>6s} {'EXP':>7s} "
          f"{'DD':>6s} {'N':>3s} {'LEV':>4s} {'SESS':10s} {'THR':>4s}")
    print(" " + "─" * 76)

    syms = sorted(DAPS_ASSETS.keys(),
                  key=lambda s: -DAPS_ASSETS[s].get("conf", 0))
    for sym in syms:
        c = DAPS_ASSETS[sym]
        sess_s = ",".join(c.get("sess", []))[:10] or "ANY"
        print(f" {sym:6s} {c['cert'][:8]:8s} {c.get('pf',0):>5.2f} "
              f"{c.get('wr',0):>5.1f}% {c.get('exp',0):>+7.1f} "
              f"{c.get('dd',0):>+6.2f} {c.get('n',0):>3d} "
              f"{c.get('lev',0):>3d}x {sess_s:10s} "
              f"{c.get('thr',20):>4.0f}")
    print()

# ══════════════════════════════════════════════════════════════════════════
# SELF-TEST
# ══════════════════════════════════════════════════════════════════════════
def _self_test():
    print("Self-test (sin red)...")
    np.random.seed(42)
    t0 = pd.Timestamp("2026-12-14 12:00:00")
    dfs = {}
    for sym, seed in [("DOGE", 1), ("XRP", 2), ("HYPE", 3), ("BTC", 4)]:
        rng = np.random.default_rng(seed)
        base = 100 + np.cumsum(rng.standard_normal(700) * 0.3)
        dfs[sym] = pd.DataFrame({
            "timestamp": pd.date_range(start=t0, periods=700, freq="1min"),
            "open": base, "high": base + 0.5, "low": base - 0.5,
            "close": base, "volume": np.abs(rng.standard_normal(700)) * 1000 + 500,
        })

    # Test DOG score
    score, atr_v, comps = compute_dog_score(dfs["DOGE"])
    assert len(score) == 700, f"len score {len(score)}"
    assert np.all(score >= 0) and np.all(score <= 100), \
        f"score range {score.min()}..{score.max()}"
    assert np.all(np.isfinite(score)), "score NaN"

    # Test ETA
    eta = compute_eta(score, 20.0)
    assert eta["status"] in ("ACTIVO", "APROXIMANDO", "SIN_SEÑAL")

    # Test ranking
    res = rank_daps_candidates({k: v.copy() for k, v in dfs.items()})
    assert res and len(res) == 4, f"ranking len {len(res)}"
    assert all("opportunity" in r for r in res)
    assert all("eta_str" in r for r in res)

    # Test duel
    duel = analyze_duel_daps("DOGE", "XRP",
                              {k: v.copy() for k, v in dfs.items()})
    assert "error" not in duel, f"duel error: {duel.get('error')}"
    assert duel["verdict"] in ("DOGE", "XRP", "TIE")
    assert 0 <= duel["confidence"] <= 1

    print(f"  → DOG score: [{score.min():.1f}, {score.max():.1f}]")
    print(f"  → ETA DOGE: {eta['status']} · {format_eta(eta)}")
    print(f"  → Ranking: {len(res)} assets, top={res[0]['asset']}")
    print(f"  → Duel DOGE vs XRP: {duel['verdict']} "
          f"(conf={duel['confidence']:.2f})")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser(description="Golden Doge Indicator Scanner")
    ap.add_argument("--bars", type=int, default=800)
    ap.add_argument("--light", action="store_true")
    ap.add_argument("--symbols", type=str, default=None)
    ap.add_argument("--pair", type=str, default=None,
                    help="A,B para duelo específico (ej: DOGE,XRP)")
    ap.add_argument("--pair-all", action="store_true",
                    help="Matriz de todos los pares")
    ap.add_argument("--rank", action="store_true",
                    help="Forzar ranking (default si no hay otro modo)")
    ap.add_argument("--config-table", action="store_true",
                    help="Mostrar tabla de configuración DAPS")
    ap.add_argument("--narrow", action="store_true", help="Output 80 cols")
    ap.add_argument("--wide", action="store_true", help="Output 128 cols")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--watch", type=int, default=None)
    args = ap.parse_args()

    if args.test:
        _self_test()
        return

    if args.config_table:
        print_banner()
        print_config_table()
        return

    print_banner()

    syms = ([s.strip().upper() for s in args.symbols.split(",") if s.strip()]
            if args.symbols else DEFAULT_SYMBOLS.split(","))
    if args.pair:
        try:
            pa, pb = [x.strip().upper() for x in args.pair.split(",")]
            for p in (pa, pb):
                if p not in syms:
                    syms.append(p)
        except Exception:
            print("❌ --pair debe ser 'A,B' (ej: DOGE,XRP)")
            sys.exit(1)

    bars = 500 if args.light else args.bars
    narrow = True if args.narrow else (False if args.wide else None)

    if bars < MIN_BARS_DOG:
        print(f"  ⚠️  bars={bars} < {MIN_BARS_DOG} — DOG score puede ser inexacto")

    mode_rank = args.rank or (not args.pair and not args.pair_all)
    mode_pair = args.pair is not None
    mode_pair_all = args.pair_all

    while True:
        t0 = time.time()
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] "
              f"Descargando {len(syms)} símbolos × {bars} velas...")

        data = {}
        for s in syms:
            try:
                df = fetch_recent(s, bars, offline=args.offline)
                if df is not None and len(df) >= WARMUP_BARS:
                    data[s] = df
            except Exception as e:
                print(f"    [{s}] error: {e}")

        if len(data) < 1:
            print(f"  ❌ Sin datos suficientes")
            if args.watch is None: return
            time.sleep(args.watch); continue

        # ── MODO RANKING ──
        if mode_rank:
            results = rank_daps_candidates(data)
            if results:
                render_ranking(results, narrow=narrow)
            else:
                print("  ❌ No se pudo calcular el ranking")

        # ── MODO PAIR ──
        if mode_pair:
            try:
                pa, pb = [x.strip().upper() for x in args.pair.split(",")]
                pr = analyze_duel_daps(pa, pb, data)
                if pr:
                    render_pair_duel(pr, narrow=narrow)
                else:
                    print(f"  ❌ No se pudo analizar {pa} vs {pb}")
            except Exception as e:
                print(f"  ❌ Error en --pair: {e}")

        # ── MODO PAIR-ALL ──
        if mode_pair_all:
            data_syms = sorted(data.keys())
            pairs = []
            for i in range(len(data_syms)):
                for j in range(i + 1, len(data_syms)):
                    pr = analyze_duel_daps(data_syms[i], data_syms[j], data)
                    if pr and "error" not in pr:
                        pairs.append(pr)
            if pairs:
                render_duel_matrix(pairs, data_syms, narrow=narrow)
            else:
                print("  ❌ No se pudo calcular matriz")

        if args.watch is None:
            print(f"  Tiempo: {time.time() - t0:.1f}s")
            return
        print(f"  Próximo en {args.watch}s...")
        time.sleep(max(1, args.watch - int(time.time() - t0)))

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nDetenido.")
    except Exception:
        import traceback
        traceback.print_exc()
