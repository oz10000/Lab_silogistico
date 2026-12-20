#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest Afinado para Señales Premium Gold
==========================================
DAPS-audited (10 iterations).

Purpose: find and certify the BEST configuration for producing
Premium Gold Signals, prioritizing:
  · GOLD-tier assets
  · Trade A quality
  · Break-even Friendly behavior
  · Timer as strategic decision tool
  · Multiple operating modes

Reference backtester: daps_infinity_lab.py (functional baseline).

USAGE:
  python backtest_premium_gold.py --config backtest_premium_gold.yml
  python backtest_premium_gold.py --symbols BTC,ETH,DOGE --days 90
  python backtest_premium_gold.py --gold-only --gold-file gold_symbols.txt
  python backtest_premium_gold.py --interactive
  python backtest_premium_gold.py --test
"""
import os, sys, json, time, argparse, traceback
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
    import yaml; HAVE_YAML = True
except ImportError: HAVE_YAML = False

try:
    import requests; HAVE_RQ = True
except ImportError:
    HAVE_RQ = False
    import urllib.request, urllib.parse

try:
    from scipy.stats import spearmanr as _sp; HAVE_SCIPY = True
except ImportError: HAVE_SCIPY = False

SEED = 42
np.random.seed(SEED)

PROJECT_NAME = "Backtest Afinado para Señales Premium Gold"

# ══════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════
def emit(msg): print(f"  {msg}", flush=True)

def banner(title, width=78):
    print("=" * width)
    print(title.center(width))
    print("=" * width)

def sanitize(obj, depth=0):
    if depth > 60: return None
    if obj is None: return None
    if isinstance(obj, dict):
        return {str(k): sanitize(v, depth+1) for k, v in obj.items()
                if not str(k).startswith("_")}
    if isinstance(obj, (list, tuple)): return [sanitize(v, depth+1) for v in obj]
    if isinstance(obj, np.ndarray):
        try: return sanitize(obj.tolist(), depth+1)
        except: return None
    if isinstance(obj, np.floating):
        try: return float(obj) if np.isfinite(obj) else None
        except: return None
    if isinstance(obj, np.integer): return int(obj)
    if isinstance(obj, np.bool_): return bool(obj)
    if isinstance(obj, (pd.Timestamp, datetime)):
        try: return obj.isoformat()
        except: return str(obj)
    if isinstance(obj, bytes):
        try: return obj.decode('utf-8')
        except: return None
    if isinstance(obj, float): return obj if np.isfinite(obj) else None
    if isinstance(obj, (int, str, bool)): return obj
    try: return str(obj)
    except: return None

def write_json(obj, path):
    s = json.dumps(obj, indent=2, default=str)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f: f.write(s)
    os.replace(tmp, path)

def rank_corr(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10: return 0.0
    if HAVE_SCIPY:
        r, _ = _sp(x, y)
        return float(r) if np.isfinite(r) else 0.0
    rx = pd.Series(x).rank().values; ry = pd.Series(y).rank().values
    if np.std(rx) < 1e-9 or np.std(ry) < 1e-9: return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])

def pearson_corr(x, y):
    x = np.asarray(x, dtype=float); y = np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    x, y = x[m], y[m]
    if len(x) < 10: return 0.0
    if np.std(x) < 1e-9 or np.std(y) < 1e-9: return 0.0
    return float(np.corrcoef(x, y)[0, 1])

# ─── Symbol handling ──────────────────────────────────────────────────
QUOTE_SUFFIXES = ("USDT", "USDC", "BUSD", "FDUSD", "PYUSD", "TUSD", "DAI")

def normalize_symbol(s):
    s = s.strip().upper()
    for sep in ("/", "-", "_"):
        if sep in s: s = s.split(sep)[0]
    for q in QUOTE_SUFFIXES:
        if s.endswith(q) and len(s) > len(q): return s[:-len(q)]
    if s.endswith("USD") and len(s) > 3: return s[:-3]
    return s.strip()

def parse_symbols_arg(arg):
    if not arg: return []
    out = []
    for s in arg.split(","):
        s = s.strip()
        if s and not s.startswith("#"):
            n = normalize_symbol(s)
            if n: out.append(n)
    return out

def read_symbols_file(path):
    if not path: return []
    p = Path(path)
    if not p.exists() or not p.is_file():
        emit(f"⚠ Symbols file not found: {path}")
        return []
    out = []
    try:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"): continue
                for s in line.split(","):
                    s = s.strip()
                    if s and not s.startswith("#"):
                        n = normalize_symbol(s)
                        if n: out.append(n)
    except Exception as e:
        emit(f"⚠ Symbols file read error: {e}")
        return []
    return out

def is_interactive():
    try: return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception: return False

# ══════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════
def load_config(path):
    if not HAVE_YAML: raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f: return yaml.safe_load(f) or {}

def validate_config(cfg):
    """DAPS-audit: guard against bad config values."""
    errors = []
    if "score_grid" in cfg:
        sg = cfg["score_grid"]
        if sg.get("step", 1) <= 0:
            errors.append("score_grid.step must be > 0")
        if sg.get("min", 55) >= sg.get("max", 100):
            errors.append("score_grid.min must be < max")
    if "exit_grid" in cfg:
        eg = cfg["exit_grid"]
        be = eg.get("breakeven", {})
        if be.get("trigger_step", 0.25) <= 0:
            errors.append("breakeven.trigger_step must be > 0")
        if be.get("shift_step", 0.1) <= 0:
            errors.append("breakeven.shift_step must be > 0")
    if "costs" in cfg:
        c = cfg["costs"]
        for k in ("commission_bps", "slippage_bps", "spread_bps"):
            if c.get(k, 0) < 0:
                errors.append(f"costs.{k} must be >= 0")
    if errors:
        emit(f"⚠ Config validation warnings: {errors}")
    return errors

# ══════════════════════════════════════════════════════════════════════
#  DATA LAYER
# ══════════════════════════════════════════════════════════════════════
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
OKX = "https://www.okx.com"
KRAKEN = "https://api.kraken.com"
BINANCE = "https://api.binance.com"
STABLES = {"USDC","USDT","DAI","USDP","TUSD","BUSD","FDUSD","PYUSD","USDD","GUSD"}
LEVERAGED = {"3L","3S","5L","5S","UP","DOWN","BULL","BEAR"}

def http_get(url, params=None, timeout=25, retries=3):
    if HAVE_RQ:
        for i in range(retries):
            try:
                r = requests.get(url, params=params, timeout=timeout)
                if r.status_code == 429:
                    time.sleep(2 + i); continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if i == retries - 1: raise
                time.sleep(1 + i)
    else:
        qs = urllib.parse.urlencode(params or {})
        req = urllib.request.Request(f"{url}?{qs}" if qs else url,
                                     headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    return None

def discover_okx_top(n=200):
    pairs = []
    try:
        r = http_get(OKX + "/api/v5/market/tickers", {"instType": "SPOT"}, timeout=30)
        if r and r.get("code") == "0":
            for row in r.get("data", []):
                inst = row.get("instId", "")
                if not inst.endswith("-USDT"): continue
                sym = inst.replace("-USDT", "")
                if sym in STABLES or any(t in sym for t in LEVERAGED): continue
                try:
                    vol = float(row.get("volCcy24h", 0)) * float(row.get("last", 0))
                    if vol > 0: pairs.append((sym, vol))
                except: continue
    except Exception as e:
        emit(f"OKX discovery: {e}")
    pairs.sort(key=lambda x: -x[1])
    return [s for s, _ in pairs[:n]]

def discover_kraken_top(n=200):
    pairs = []
    try:
        r = http_get(KRAKEN + "/0/public/AssetPairs", timeout=30)
        asset_pairs = r.get("result", {}) if r else {}
        try:
            tick = http_get(KRAKEN + "/0/public/Ticker", timeout=30)
            tickers = tick.get("result", {}) if tick else {}
        except Exception:
            tickers = {}
        for key, info in asset_pairs.items():
            pair = info.get("altname", "")
            if not pair.endswith("USDT") and "/USDT" not in pair: continue
            base = info.get("base", "")
            if base.startswith("X") and base[1:] not in STABLES: base = base[1:]
            if base.endswith("USDT") or base in STABLES: continue
            if any(t in base for t in LEVERAGED): continue
            try:
                tk = tickers.get(key, {})
                vol = float(tk.get("v", [0, 0])[1]) * float(tk.get("c", [0])[0])
                if vol > 0: pairs.append((base, vol))
            except: continue
    except Exception as e:
        emit(f"Kraken discovery: {e}")
    pairs.sort(key=lambda x: -x[1])
    return [s for s, _ in pairs[:n]]

def discover_universe(cfg):
    n_okx = cfg["universe"]["discover_okx_top"]
    n_krk = cfg["universe"]["discover_kraken_top"]
    emit(f"Discovering OKX top {n_okx}...")
    okx = discover_okx_top(n_okx)
    emit(f"  → {len(okx)} OKX")
    emit(f"Discovering Kraken top {n_krk}...")
    krk = discover_kraken_top(n_krk)
    emit(f"  → {len(krk)} Kraken")
    unified = sorted(set(okx) | set(krk))
    emit(f"Unified: {len(unified)} unique symbols")
    return unified

def fetch_binance(symbol, days):
    end = int(datetime.now(timezone.utc).timestamp() * 1000)
    start = end - days * 86400 * 1000
    rows, cur = [], start
    while cur < end:
        try:
            batch = http_get(f"{BINANCE}/api/v3/klines",
                             {"symbol": f"{symbol}USDT", "interval": "1m",
                              "startTime": cur, "endTime": end, "limit": 1000})
            if not batch: break
            for k in batch:
                rows.append({"timestamp": int(k[0]), "open": float(k[1]),
                             "high": float(k[2]), "low": float(k[3]),
                             "close": float(k[4]), "volume": float(k[5])})
            cur = int(batch[-1][0]) + 60000
            if len(batch) < 1000: break
        except: break
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)

def fetch_okx(symbol, days):
    inst = f"{symbol}-USDT"
    need = days * 1440 + 100
    rows, after = [], None
    for _ in range((need // 300) + 10):
        p = {"instId": inst, "bar": "1m", "limit": "300"}
        if after: p["after"] = str(after)
        try:
            j = http_get(OKX + "/api/v5/market/history-candles", p)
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
        except: break
    if not rows: return None
    return pd.DataFrame(rows).drop_duplicates("timestamp").sort_values("timestamp").tail(need).reset_index(drop=True)

def normalize(df):
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce")
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return (df.dropna(subset=["timestamp","open","high","low","close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))

def load_one(symbol, days, force=False):
    cache_f = CACHE / f"{symbol}_{days}d.csv"
    min_rows = max(500, int(days * 1440 * 0.30))
    if not force and cache_f.exists():
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows: return normalize(df)
        except: pass
    df = fetch_binance(symbol, days)
    if df is None or df.empty: df = fetch_okx(symbol, days)
    if df is None or df.empty: return None
    df = normalize(df)
    try: df.to_csv(cache_f, index=False)
    except: pass
    return df

def load_universe(symbols, days, min_bars, force=False, workers=6):
    out = {}
    total = len(symbols)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_one, s, days, force): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                df = fut.result()
                if df is None or df.empty:
                    emit(f"⏭  {s}: SKIPPED (no data)")
                    continue
                if len(df) < min_bars:
                    emit(f"⏭  {s}: SKIPPED ({len(df)} bars < {min_bars})")
                    continue
                out[s] = df
                emit(f"✅ {s}: {len(df)} bars")
            except Exception as e:
                emit(f"⏭  {s}: SKIPPED (error: {e})")
    emit(f"Loaded {len(out)}/{total} assets")
    return out if out else None

# ══════════════════════════════════════════════════════════════════════
#  INDICATOR PRIMITIVES
# ══════════════════════════════════════════════════════════════════════
def ema(s, span): return pd.Series(s).ewm(span=span, adjust=False).mean().values
def sma(s, w): return pd.Series(s).rolling(w, min_periods=max(1,w//2)).mean().values

def rma(s, p):
    a = np.asarray(s, dtype=float); o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return o
    o[p-1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al*a[i] + (1-al)*o[i-1]
    return o

def atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h-l, np.abs(h-pc), np.abs(l-pc)])
    tr[0] = h[0]-l[0]
    return rma(tr, p)

def rsi(close, p=14):
    c = np.asarray(close, dtype=float)
    d = np.diff(c, prepend=c[0])
    g = np.where(d > 0, d, 0.0); ls = np.where(d < 0, -d, 0.0)
    ag = rma(g, p); al = rma(ls, p)
    rs = ag / np.where(al > 0, al, np.nan)
    o = 100 - 100 / (1 + rs); o[~np.isfinite(o)] = 50.0
    return o

def macd_hist(close, f=12, sl=26, sig=9):
    c = np.asarray(close, dtype=float)
    ema_f = ema(c, f); ema_s = ema(c, sl)
    m = ema_f - ema_s
    s = ema(m, sig)
    return m - s

def roc(close, p):
    c = np.asarray(close, dtype=float)
    sh = np.roll(c, p)
    return (c - sh) / np.where(sh > 0, sh, 1.0)

def rolling_high(s, w): return pd.Series(s).rolling(w, min_periods=max(1,w//2)).max().values
def rolling_low(s, w): return pd.Series(s).rolling(w, min_periods=max(1,w//2)).min().values

def rolling_vwap(close, vol, w):
    pv = pd.Series(close*vol).rolling(w, min_periods=max(1,w//2)).sum()
    v = pd.Series(vol).rolling(w, min_periods=max(1,w//2)).sum()
    return (pv / v.replace(0, np.nan)).values

def adx(high, low, close, p=14):
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = atr(high, low, close, p)
    plus_di = 100 * rma(plus_dm, p) / np.where(tr > 0, tr, np.nan)
    minus_di = 100 * rma(minus_dm, p) / np.where(tr > 0, tr, np.nan)
    dx = 100 * np.abs(plus_di - minus_di) / np.where((plus_di + minus_di) > 0, plus_di + minus_di, np.nan)
    adx_v = rma(dx, p)
    return np.nan_to_num(adx_v, 0, 0, 0)

def momentum(close, p=10):
    c = np.asarray(close, dtype=float)
    sh = np.roll(c, p)
    return c - sh

def supertrend_basic(high, low, close, period=10, mult=3.0):
    """Returns direction: +1 for uptrend, -1 for downtrend."""
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    atr_v = atr(h, l, c, period)
    hl2 = (h + l) / 2
    upper = hl2 + mult * atr_v
    lower = hl2 - mult * atr_v
    direction = np.zeros(len(c))
    st = np.zeros(len(c))
    for i in range(1, len(c)):
        if np.isnan(upper[i]): continue
        if c[i] > (st[i-1] if not np.isnan(st[i-1]) else 0):
            direction[i] = 1
            st[i] = max(lower[i], st[i-1] if direction[i-1] == 1 else lower[i])
        else:
            direction[i] = -1
            st[i] = min(upper[i], st[i-1] if direction[i-1] == -1 else upper[i])
    return direction

# ══════════════════════════════════════════════════════════════════════
#  OSCILLATOR LIBRARY
# ══════════════════════════════════════════════════════════════════════
def osc_rsi(close, p=14): return rsi(close, p)

def osc_stoch(high, low, close, k=14, dk=3, dd=3):
    h_n = rolling_high(high, k); l_n = rolling_low(low, k)
    rsv = (close - l_n) / np.where(h_n - l_n > 0, h_n - l_n, 1e-9) * 100
    kk = pd.Series(rsv).ewm(alpha=1/dk, adjust=False).mean().values
    dd_line = pd.Series(kk).ewm(alpha=1/dd, adjust=False).mean().values
    return kk, dd_line

def osc_cci(high, low, close, p=14):
    tp = (high + low + close) / 3.0
    ma = pd.Series(tp).rolling(p, min_periods=max(1,p//2)).mean().values
    md = pd.Series(tp).rolling(p, min_periods=max(1,p//2)).apply(
        lambda x: np.mean(np.abs(x - x.mean())), raw=True).values
    return (tp - ma) / np.where(md > 0, 0.015*md, 1e-9)

def osc_williams_r(high, low, close, p=14):
    h_n = rolling_high(high, p); l_n = rolling_low(low, p)
    return (h_n - close) / np.where(h_n - l_n > 0, h_n - l_n, 1e-9) * -100

def osc_mfi(high, low, close, volume, p=14):
    tp = (high + low + close) / 3.0
    mf = tp * volume
    d = np.diff(tp, prepend=tp[0])
    pos = np.where(d > 0, mf, 0.0)
    neg = np.where(d < 0, mf, 0.0)
    p_sum = pd.Series(pos).rolling(p, min_periods=max(1,p//2)).sum().values
    n_sum = pd.Series(neg).rolling(p, min_periods=max(1,p//2)).sum().values
    mr = p_sum / np.where(n_sum > 0, n_sum, np.nan)
    o = 100 - 100/(1+mr); o[~np.isfinite(o)] = 50.0
    return o

def osc_tsi(close, long_p=25, short_p=13):
    c = np.asarray(close, dtype=float)
    m = np.diff(c, prepend=c[0])
    e1 = pd.Series(m).ewm(span=long_p, adjust=False).mean().values
    e2 = pd.Series(e1).ewm(span=short_p, adjust=False).mean().values
    a1 = pd.Series(np.abs(m)).ewm(span=long_p, adjust=False).mean().values
    a2 = pd.Series(a1).ewm(span=short_p, adjust=False).mean().values
    return 100 * e2 / np.where(a2 > 0, a2, 1e-9)

def osc_ultimate(high, low, close, p=(7, 14, 28)):
    c = np.asarray(close, dtype=float)
    prev_c = np.roll(c, 1); prev_c[0] = c[0]
    bp = c - np.minimum(low, prev_c)
    tr = np.maximum(high, prev_c) - np.minimum(low, prev_c)
    tr[0] = high[0] - low[0]
    avgs = []
    for w in p:
        s1 = pd.Series(bp).rolling(w, min_periods=max(1,w//2)).sum().values
        s2 = pd.Series(tr).rolling(w, min_periods=max(1,w//2)).sum().values
        avgs.append(s1 / np.where(s2 > 0, s2, 1e-9))
    return 100 * (4*avgs[0] + 2*avgs[1] + avgs[2]) / 7

# ══════════════════════════════════════════════════════════════════════
#  DOG INDICATOR (frozen scoring — reference core)
# ══════════════════════════════════════════════════════════════════════
def compute_dog_score(df, cfg):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    open_ = df["open"].values.astype(float)
    vol = df["volume"].values.astype(float)
    if n < 100: return np.full(n, 50.0)

    lb = cfg["base_indicator"]["score_lookbacks"]
    nm = cfg["base_indicator"]["score_norm"]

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

    momentum_raw = (-30*roc5 - 15*roc15 - 5*roc30 - 20*(macd/atr_safe) + 0.5*(50-rsi14)/50)
    momentum_raw = np.nan_to_num(momentum_raw, 0, 0, 0)

    trend = -(ema9-ema21)/atr_safe - 0.5*(close-ema50)/atr_safe
    trend = np.nan_to_num(trend, 0, 0, 0)

    vm = pd.Series(vol).rolling(lb["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bma = pd.Series(bull).rolling(lb["volume_ma"], min_periods=10).mean().values
    bema = pd.Series(bear).rolling(lb["volume_ma"], min_periods=10).mean().values
    volume_raw = (bma - bema) / np.where(vm > 0, vm, 1e-9)
    volume_raw = np.nan_to_num(volume_raw, 0, 0, 0)

    rh = rolling_high(high, lb["high_low"])
    dd = (close - rh) / np.where(rh > 0, rh, 1e-9)
    weakness = np.nan_to_num(dd*20, 0, 0, 0)

    broke_low = (close < np.roll(low, 1)).astype(float); broke_low[0] = 0.0
    vwap = rolling_vwap(close, vol, lb["vwap_ma"])
    below_vwap = (close < vwap).astype(float)
    below_ema21 = (close < ema21).astype(float)
    structure = np.nan_to_num((broke_low + below_vwap + below_ema21)/3.0, 0, 0, 0)

    def norm(x):
        s = pd.Series(x)
        mu = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).mean()
        sd = s.rolling(nm["zscore_window"], min_periods=nm["zscore_min_periods"]).std()
        z = ((s - mu) / (sd + 1e-9)).fillna(0.0).values
        return 50 + 50*np.tanh(np.clip(z*nm["tanh_scale"], -10, 10))

    sc = np.stack([norm(momentum_raw), norm(trend), norm(volume_raw), norm(weakness), norm(structure)])
    w = cfg["base_indicator"]["score_weights"]
    final = (w["momentum"]*sc[0] + w["trend"]*sc[1] + w["volume"]*sc[2] +
             w["weakness"]*sc[3] + w["structure"]*sc[4])
    return final

# ══════════════════════════════════════════════════════════════════════
#  SIGNAL EMISSION
# ══════════════════════════════════════════════════════════════════════
def emit_signals(score, threshold, direction="short"):
    n = len(score)
    sig = np.zeros(n, dtype=int)
    if direction in ("short", "both"):
        sig[score < (100 - threshold)] = -1
    if direction in ("long", "both"):
        sig[score > threshold] = 1
    return sig

# ══════════════════════════════════════════════════════════════════════
#  SIMULATION ENGINE
# ══════════════════════════════════════════════════════════════════════
def simulate(score, df, signals, cfg, exit_plan, ind_cache=None):
    n = len(score)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    vol = df["volume"].values.astype(float)
    ts = df["timestamp"].values
    if ind_cache is None:
        ind_cache = {
            "atr": atr(high, low, close, cfg["base_indicator"]["score_lookbacks"]["atr"]),
            "rsi": rsi(close, cfg["base_indicator"]["score_lookbacks"]["rsi"]),
            "vol_ma": pd.Series(vol).rolling(20, min_periods=10).mean().values,
        }
    atr_a = ind_cache["atr"]; rsi_a = ind_cache["rsi"]; vma = ind_cache["vol_ma"]

    c = cfg["costs"]
    cf = (c["commission_bps"] + c["slippage_bps"] + c["spread_bps"]) / 10000.0

    slm = exit_plan.get("sl_mode", "atr"); slv = exit_plan.get("sl_val", 2.5)
    tpm = exit_plan.get("tp_mode", "rr"); tpv = exit_plan.get("tp_val", 2.5)
    bet = exit_plan.get("be_trigger"); bes = exit_plan.get("be_shift", 0.0) or 0.0
    trt = exit_plan.get("trail_trigger"); trg = exit_plan.get("trail_gap")
    prr = exit_plan.get("partial_rr"); pfrac = exit_plan.get("partial_frac", 0.5)
    max_h = exit_plan.get("max_hold_bars", 60)

    trades = []; pos = None
    for i in range(n):
        if pos is not None:
            d = pos["d"]; e = pos["e"]; ea = pos["ea"]
            xp = None; xr = None
            if d > 0:
                if high[i] > pos["mfe"]: pos["mfe"] = high[i]
                if low[i] < pos["mae"]: pos["mae"] = low[i]
            else:
                if low[i] < pos["mfe"]: pos["mfe"] = low[i]
                if high[i] > pos["mae"]: pos["mae"] = high[i]

            if trt is not None and trg is not None:
                if not pos["tra"]:
                    if (d > 0 and high[i] >= e + trt*ea) or (d < 0 and low[i] <= e - trt*ea):
                        pos["tra"] = True
                if pos["tra"]:
                    if d > 0:
                        ns = high[i] - trg*ea
                        if ns > pos["sl"]: pos["sl"] = ns
                    else:
                        ns = low[i] + trg*ea
                        if ns < pos["sl"]: pos["sl"] = ns

            if bet is not None and not pos["be"]:
                if (d > 0 and high[i] >= e + bet*ea) or (d < 0 and low[i] <= e - bet*ea):
                    pos["be"] = True
                    cand = e + (bes*ea if d > 0 else -bes*ea)
                    if d > 0 and cand > pos["sl"]: pos["sl"] = cand
                    elif d < 0 and cand < pos["sl"]: pos["sl"] = cand

            if prr is not None and not pos.get("part"):
                sld = abs(e - pos["isl"]) / e if pos["isl"] > 0 else 0.01
                tgt = e + d*sld*prr
                if (d > 0 and high[i] >= tgt) or (d < 0 and low[i] <= tgt):
                    pos["part"] = True
                    pos["ppnl"] = (tgt - e)/e * d * pfrac
                    if d > 0: pos["sl"] = max(pos["sl"], e)
                    else: pos["sl"] = min(pos["sl"], e)

            if xp is None:
                if tpm == "rr":
                    sld = abs(e - pos["isl"])/e if pos["isl"] > 0 else 0.01
                    t = e * (1 + d*sld*tpv)
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, ("TP_FINAL" if pos.get("part") else "TP")
                elif tpm == "atr":
                    t = e + d*tpv*ea
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"
                elif tpm == "pct":
                    t = e * (1 + d*tpv/100.0)
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"
                elif tpm == "score_reversal":
                    if (pos["se"] > 50 and score[i] < pos["se"] - tpv) or (pos["se"] < 50 and score[i] > pos["se"] + tpv):
                        xp, xr = close[i], "SCORE_REV"
                elif tpm == "score_opposite":
                    if (pos["se"] > 50 and score[i] < 50 - tpv/2) or (pos["se"] < 50 and score[i] > 50 + tpv/2):
                        xp, xr = close[i], "SCORE_OPP"

            if xp is None and pos["sl"] > 0:
                if (d > 0 and low[i] <= pos["sl"]) or (d < 0 and high[i] >= pos["sl"]):
                    xp = pos["sl"]
                    xr = "BE" if pos["be"] else ("TRAIL" if pos["tra"] else "SL")

            if xp is None and max_h and (i - pos["eb"]) >= max_h:
                xp, xr = close[i], "TIME_STOP"

            if xp is not None:
                rem = 1.0 - (pfrac if pos.get("part") else 0.0)
                g = (xp - e)/e * d * rem
                if pos.get("part"): g += pos.get("ppnl", 0)
                net = g - cf
                te = pd.Timestamp(ts[pos["eb"]]); tx = pd.Timestamp(ts[i])
                trades.append({
                    "entry_iso": te.isoformat(), "exit_iso": tx.isoformat(),
                    "entry_bar": int(pos["eb"]), "exit_bar": int(i),
                    "bars": int(i - pos["eb"]),
                    "hour": int(te.hour), "dow": int(te.dayofweek),
                    "dir": int(d), "entry": float(e), "exit": float(xp),
                    "sl_i": float(pos["isl"]), "sl_f": float(pos["sl"]),
                    "be": bool(pos["be"]), "trail": bool(pos["tra"]),
                    "partial": bool(pos.get("part")),
                    "mfe_pct": round((pos["mfe"]-e)/e*d*100, 4) if e > 0 else 0,
                    "mae_pct": round((pos["mae"]-e)/e*d*100, 4) if e > 0 else 0,
                    "se": float(pos["se"]), "sx": float(score[i]),
                    "atr_e": float(ea), "atr_pct_e": round(ea/e*100, 4) if e > 0 else 0,
                    "rsi_e": round(float(rsi_a[pos["eb"]]), 2),
                    "vma_e": float(vma[pos["eb"]]) if vma is not None else 0,
                    "vr_e": round(float(vol[pos["eb"]]/vma[pos["eb"]]), 3) if vma is not None and vma[pos["eb"]] > 0 else 0,
                    "gross": float(g), "net": float(net), "win": bool(net > 0),
                    "reason": xr,
                })
                pos = None

        if pos is None and signals[i] != 0:
            d = int(signals[i])
            ea = float(atr_a[i]) if np.isfinite(atr_a[i]) and atr_a[i] > 0 else 0.0
            if ea <= 0: continue
            e = close[i]
            if slm == "atr": slp = e - d*slv*ea
            elif slm == "pct": slp = e*(1 - d*slv/100)
            elif slm == "swing":
                lb = int(slv)
                slp = (low[i-lb:i].min() if d > 0 else high[i-lb:i].max()) if i >= lb > 0 else e - d*1.5*ea
            elif slm == "fixed_pct": slp = e*(1 - d*slv/100)
            elif slm == "dynamic":
                vm = min(2.0, max(0.5, vol[i]/vma[i])) if vma is not None and vma[i] > 0 else 1.0
                slp = e - d*slv*ea*vm
            else: slp = e - d*1.5*ea
            if d > 0 and slp >= e: slp = e*0.99
            elif d < 0 and slp <= e: slp = e*1.01
            pos = {"e": float(e), "eb": int(i), "d": d, "se": float(score[i]),
                   "ea": ea, "sl": slp, "isl": slp, "be": False, "tra": False,
                   "part": False, "mfe": float(e), "mae": float(e)}

    if pos is not None:
        d = pos["d"]
        rem = 1.0 - (pfrac if pos.get("part") else 0.0)
        g = (close[-1] - pos["e"])/pos["e"] * d * rem
        if pos.get("part"): g += pos.get("ppnl", 0)
        net = g - cf
        te = pd.Timestamp(ts[pos["eb"]]); tx = pd.Timestamp(ts[-1])
        trades.append({
            "entry_iso": te.isoformat(), "exit_iso": tx.isoformat(),
            "entry_bar": int(pos["eb"]), "exit_bar": int(n-1),
            "bars": int(n-1-pos["eb"]),
            "hour": int(te.hour), "dow": int(te.dayofweek),
            "dir": int(d), "entry": float(pos["e"]), "exit": float(close[-1]),
            "sl_i": float(pos["isl"]), "sl_f": float(pos["sl"]),
            "be": bool(pos["be"]), "trail": bool(pos["tra"]),
            "partial": bool(pos.get("part")),
            "mfe_pct": round((pos["mfe"]-pos["e"])/pos["e"]*d*100, 4) if pos["e"] > 0 else 0,
            "mae_pct": round((pos["mae"]-pos["e"])/pos["e"]*d*100, 4) if pos["e"] > 0 else 0,
            "se": float(pos["se"]), "sx": float(score[-1]),
            "atr_e": float(pos["ea"]), "atr_pct_e": round(pos["ea"]/pos["e"]*100, 4) if pos["e"] > 0 else 0,
            "rsi_e": round(float(rsi_a[pos["eb"]]), 2),
            "vma_e": float(vma[pos["eb"]]) if vma is not None else 0,
            "vr_e": round(float(vol[pos["eb"]]/vma[pos["eb"]]), 3) if vma is not None and vma[pos["eb"]] > 0 else 0,
            "gross": float(g), "net": float(net), "win": bool(net > 0),
            "reason": "END",
        })
    return trades

# ══════════════════════════════════════════════════════════════════════
#  TRADE QUALITY CLASSIFICATION (Trade A / Trade B)
# ══════════════════════════════════════════════════════════════════════
def classify_trade(t):
    """
    Deterministic Trade A / Trade B classification.
    Trade A: high quality winner (strong, clean, BE-protected, or good R/R).
    Trade B: secondary quality (small win or loss).
    """
    net = t.get("net", 0)
    mfe = t.get("mfe_pct", 0)
    mae = t.get("mae_pct", 0)
    be = t.get("be", False)

    # Path 1: strong winner with clean execution
    if net > 0.005 and abs(mae) < 0.5:
        return "A"
    # Path 2: very strong winner regardless
    if net > 0.015:
        return "A"
    # Path 3: BE-protected winner
    if be and net >= 0:
        return "A"
    # Path 4: winner with good MFE/MAE ratio
    if net > 0 and mfe > 0.5 and abs(mae) < abs(mfe) * 0.5:
        return "A"
    return "B"

def classify_trades(trades):
    """Add 'quality' field to all trades."""
    if not trades: return trades
    for t in trades:
        t["quality"] = classify_trade(t)
    return trades

def trade_a_percentage(trades):
    if not trades: return 0.0
    a = sum(1 for t in trades if t.get("quality") == "A")
    return round(100.0 * a / len(trades), 2)

# ══════════════════════════════════════════════════════════════════════
#  BREAK-EVEN FRIENDLY CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def be_friendly_score(trades):
    if not trades:
        return {"score": 0.0, "label": "No data",
                "be_hit_rate": 0.0, "be_win_rate": 0.0, "be_hit_count": 0,
                "be_saved": 0, "be_killed_winners": 0}
    n = len(trades)
    be_hit = [t for t in trades if t.get("be", False)]
    be_hit_count = len(be_hit)
    be_hit_rate = 100.0 * be_hit_count / n if n > 0 else 0.0

    be_winners = [t for t in be_hit if t.get("net", 0) >= 0]
    be_win_rate = 100.0 * len(be_winners) / max(be_hit_count, 1)

    # BE saved: trade hit BE and ended with reason == BE or small net loss > -0.001
    be_saved = sum(1 for t in be_hit if t.get("reason") == "BE" and t.get("net", 0) >= -0.001)
    # BE killed: winner reached BE but exited with small net (potential winner lost)
    be_killed = sum(1 for t in be_hit if t.get("mfe_pct", 0) > 50 and t.get("net", 0) < 0.005)

    score = (be_hit_rate * 0.5) + (be_win_rate * 0.5)
    # Penalty for killed winners
    score -= (100.0 * be_killed / n) * 0.3 if n > 0 else 0
    score = max(0.0, min(100.0, score))

    if score >= 60: label = "Excelente"
    elif score >= 45: label = "Bueno"
    elif score >= 30: label = "Malo"
    else: label = "No recomendable"

    return {
        "score": round(score, 2),
        "label": label,
        "be_hit_rate": round(be_hit_rate, 2),
        "be_win_rate": round(be_win_rate, 2),
        "be_hit_count": be_hit_count,
        "be_saved": be_saved,
        "be_killed_winners": be_killed,
    }

# ══════════════════════════════════════════════════════════════════════
#  TIMER ANALYSIS (strategic decision tool)
# ══════════════════════════════════════════════════════════════════════
def timer_analysis(trades, total_bars):
    if len(trades) < 2:
        return {"n_signals": len(trades), "note": "insufficient_trades"}
    entry_bars = sorted([t.get("entry_bar", 0) for t in trades])
    gaps = [entry_bars[i+1] - entry_bars[i] for i in range(len(entry_bars)-1)]
    if not gaps:
        return {"n_signals": len(trades), "note": "single_trade"}
    mean_g = float(np.mean(gaps))
    std_g = float(np.std(gaps))
    return {
        "n_signals": len(trades),
        "avg_gap_bars": round(mean_g, 1),
        "median_gap_bars": round(float(np.median(gaps)), 1),
        "p90_gap_bars": round(float(np.percentile(gaps, 90)), 1),
        "min_gap_bars": int(np.min(gaps)),
        "max_gap_bars": int(np.max(gaps)),
        "std_gap_bars": round(std_g, 1),
        "regularity": round(1.0 - std_g / (mean_g + 1e-9), 3),
        "signals_per_day": round(len(trades) / max(total_bars / 1440.0, 1e-9), 2),
        "avg_minutes_between": round(mean_g, 1),
        "stability": "ESTABLE" if std_g / (mean_g + 1e-9) < 0.5 else "IRREGULAR",
    }

# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(trades):
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0,
                "trade_a_pct": 0.0, "be_hit_rate": 0.0, "be_win_rate": 0.0,
                "be_score": 0.0, "stability": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0,
                "trade_a_pct": 0.0, "be_hit_rate": 0.0, "be_win_rate": 0.0,
                "be_score": 0.0, "stability": 0.0}
    wins = nets[nets > 0]; losses = nets[nets < 0]
    wr = 100.0 * len(wins) / len(nets)
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp/gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp = float(nets.mean() * 10000)
    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq/peak - 1).min() * 100) if len(eq) else 0.0
    if len(eq) >= 2:
        rets = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        sh = float(np.mean(rets)/(np.std(rets)+1e-9)*np.sqrt(365))
        dn = rets[rets < 0]
        so = float(np.mean(rets)/(np.std(dn)+1e-9)*np.sqrt(365)) if len(dn) > 1 and np.std(dn) > 1e-9 else 0.0
    else:
        sh = so = 0.0

    # Trade A %
    trade_a_pct = trade_a_percentage(trades)
    # BE metrics
    be = be_friendly_score(trades)
    # Stability: relative dispersion of winners vs losers
    stdev_nets = float(np.std(nets))
    stability = round(max(0.0, min(1.0, 1.0 - stdev_nets / (abs(nets.mean()) + 1e-9) * 0.1)), 3)

    return {
        "N": len(nets), "WR": round(wr, 2),
        "PF": round(pf, 3) if np.isfinite(pf) else "inf",
        "Exp_bps": round(exp, 3), "Sharpe": round(sh, 3),
        "Sortino": round(so, 3), "DD": round(dd, 2),
        "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "trade_a_pct": trade_a_pct,
        "be_hit_rate": be["be_hit_rate"],
        "be_win_rate": be["be_win_rate"],
        "be_score": be["score"],
        "stability": stability,
    }

def compute_ic(score, close, h=1):
    n = len(score) - h
    if n < 30: return 0.0
    rets = (close[h:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return rank_corr(score[:n], rets)

# ══════════════════════════════════════════════════════════════════════
#  MODES (multi-objective optimization)
# ══════════════════════════════════════════════════════════════════════
def _pf_num(m):
    pf = m.get("PF", 0)
    return pf if isinstance(pf, (int, float)) else 99.0

MODES = {
    "max_quality": {
        "label": "Máxima Calidad",
        "picker": lambda r: (
            0.35 * min(_pf_num(r), 5.0) +
            0.25 * min(r.get("WR", 0), 100) / 100 +
            0.20 * r.get("trade_a_pct", 0) / 100 +
            0.20 * max(0, r.get("Exp_bps", 0)) / 20
        ),
    },
    "max_robustness": {
        "label": "Máxima Robustez",
        "picker": lambda r: r.get("Sharpe", 0) + 0.5 * r.get("Sortino", 0) + r.get("stability", 0),
    },
    "max_frequency": {
        "label": "Máxima Frecuencia",
        "picker": lambda r: r.get("N", 0) if r.get("Exp_bps", 0) > 0 else 0,
    },
    "max_expectancy": {
        "label": "Máxima Expectancy",
        "picker": lambda r: r.get("Exp_bps", -1e9),
    },
    "max_profit_factor": {
        "label": "Máximo Profit Factor",
        "picker": lambda r: _pf_num(r),
    },
    "min_drawdown": {
        "label": "Mínimo Drawdown",
        "picker": lambda r: -abs(r.get("DD", -100)) if r.get("N", 0) >= 5 else -1e9,
    },
    "best_rr": {
        "label": "Mejor R/R",
        "picker": lambda r: r.get("Exp_bps", 0) / max(abs(r.get("DD", 1)), 0.01)
                            if r.get("N", 0) >= 5 else -1e9,
    },
    "best_be": {
        "label": "Mejor Break-even",
        "picker": lambda r: r.get("be_score", 0) if r.get("N", 0) >= 5 else -1e9,
    },
    "best_premium": {
        "label": "Mejor Señal Premium",
        "picker": lambda r: (
            0.30 * min(_pf_num(r), 5.0) +
            0.20 * r.get("trade_a_pct", 0) / 100 +
            0.15 * r.get("Sharpe", 0) +
            0.15 * r.get("be_score", 0) / 100 +
            0.20 * max(0, r.get("Exp_bps", 0)) / 20
        ) if r.get("N", 0) >= 5 else -1e9,
    },
}

def optimize_all_modes(candidates):
    """Given a pool of {config, metrics}, pick optimal per mode."""
    if not candidates:
        return {}
    results = {}
    for mode_name, mode_def in MODES.items():
        picker = mode_def["picker"]
        try:
            winner = max(candidates, key=picker)
            results[mode_name] = {
                "label": mode_def["label"],
                "config": winner.get("config", {}),
                "metrics": winner.get("metrics", {}),
                "mode_score": round(float(picker(winner)), 4),
            }
        except Exception as e:
            results[mode_name] = {"label": mode_def["label"], "error": str(e)}
    return results

# ══════════════════════════════════════════════════════════════════════
#  GRID SEARCHES (each returns both best AND full candidate pool)
# ══════════════════════════════════════════════════════════════════════
def score_grid_search(score, df, cfg, base_exit, ind_cache, candidate_pool):
    sg = cfg["score_grid"]
    levels = list(range(sg["min"], sg["max"]+1, max(1, sg["step"])))
    results = []
    for lvl in levels:
        sig = emit_signals(score, lvl, "short")
        trades = classify_trades(simulate(score, df, sig, cfg, base_exit, ind_cache))
        if len(trades) < 3: continue
        m = calc_metrics(trades)
        m["level"] = lvl
        results.append(m)
        candidate_pool.append({
            "config": {**base_exit, "score_level": lvl},
            "metrics": m,
            "source": "score_grid",
        })

    if not results:
        return {"results": [], "best": None, "balanced": None,
                "conservative": None, "aggressive": None, "n_levels_tested": len(levels)}

    valid = [r for r in results if r["N"] >= 5]

    def pick(key_fn):
        return max(valid, key=key_fn) if valid else None

    best = pick(lambda r: r.get("Exp_bps", -1e9))
    balanced = pick(lambda r: (r.get("Exp_bps", -1e9) * (max(r["N"], 1) ** 0.3)))
    cons_cand = [r for r in valid if r["level"] >= 75]
    conservative = (max(cons_cand, key=lambda r: _pf_num(r)) if cons_cand else best)
    aggr_cand = [r for r in valid if r.get("Exp_bps", 0) > 0]
    aggressive = (max(aggr_cand, key=lambda r: r["N"]) if aggr_cand else best)

    return {"results": results[:30], "best": best, "balanced": balanced,
            "conservative": conservative, "aggressive": aggressive,
            "n_levels_tested": len(levels)}

def be_grid_search(score, df, sig, cfg, base_exit, ind_cache, candidate_pool):
    be = cfg["exit_grid"]["breakeven"]
    triggers = np.arange(be["trigger_start"], be["trigger_end"]+0.001,
                         max(0.01, be["trigger_step"]))
    shifts = np.arange(be["shift_start"], be["shift_end"]+0.001,
                       max(0.01, be["shift_step"]))

    base_trades = classify_trades(simulate(score, df, sig, cfg, base_exit, ind_cache))
    base_m = calc_metrics(base_trades)
    results = [{"be_trigger": None, "be_shift": 0.0, **base_m,
                "trades_saved": 0, "trades_lost": 0, "winners_killed": 0}]

    for trig in triggers:
        for sh in shifts:
            plan = {**base_exit, "be_trigger": float(trig), "be_shift": float(sh)}
            tr = classify_trades(simulate(score, df, sig, cfg, plan, ind_cache))
            if len(tr) < 5: continue
            m = calc_metrics(tr)
            be_hit = [t for t in tr if t.get("be", False)]
            saved = sum(1 for t in be_hit if t.get("net", 0) >= 0)
            lost = sum(1 for t in be_hit if t.get("mfe_pct", 0) > 50)
            killed = sum(1 for t in be_hit if t.get("net", 0) < 0.005)
            row = {"be_trigger": float(trig), "be_shift": float(sh), **m,
                   "trades_saved": saved, "trades_lost": lost,
                   "winners_killed": killed}
            results.append(row)
            candidate_pool.append({
                "config": plan, "metrics": m, "source": "be_grid",
            })

    valid = [r for r in results if r["N"] >= 5]
    best = max(valid, key=lambda r: r.get("Exp_bps", -1e9)) if valid else results[0]
    return {"results": results, "best": best,
            "n_combos": len(triggers)*len(shifts), "baseline": base_m}

def slltp_grid_search(score, df, sig, cfg, base_exit, ind_cache, candidate_pool):
    """Exhaustive SL mode × SL val × TP mode × TP val."""
    sltp_cfg = cfg.get("exit_grid", {}).get("sl_tp", {})
    sl_modes = sltp_cfg.get("sl_modes", ["atr", "pct"])
    sl_vals = sltp_cfg.get("sl_vals", [1.5, 2.0, 2.5, 3.0])
    tp_modes = sltp_cfg.get("tp_modes", ["rr", "atr"])
    tp_vals = sltp_cfg.get("tp_vals", [1.5, 2.0, 2.5, 3.0])

    results = []
    for sm in sl_modes:
        for sv in sl_vals:
            for tm in tp_modes:
                for tv in tp_vals:
                    plan = {**base_exit, "sl_mode": sm, "sl_val": sv,
                            "tp_mode": tm, "tp_val": tv}
                    tr = classify_trades(simulate(score, df, sig, cfg, plan, ind_cache))
                    if len(tr) < 5: continue
                    m = calc_metrics(tr)
                    row = {"sl_mode": sm, "sl_val": sv, "tp_mode": tm, "tp_val": tv, **m}
                    results.append(row)
                    candidate_pool.append({"config": plan, "metrics": m, "source": "sltp_grid"})

    best = max(results, key=lambda r: r.get("Exp_bps", -1e9)) if results else None
    return {"results": results, "best": best, "n_combos": len(results)}

def trailing_grid_search(score, df, sig, cfg, base_exit, ind_cache, candidate_pool):
    tc = cfg["exit_grid"]["trailing"]
    results = []
    for trig in tc["trigger"]:
        for gap in tc["gap"]:
            plan = {**base_exit, "trail_trigger": trig, "trail_gap": gap}
            tr = classify_trades(simulate(score, df, sig, cfg, plan, ind_cache))
            if len(tr) < 5: continue
            m = calc_metrics(tr)
            row = {"trail_trigger": trig, "trail_gap": gap, **m}
            results.append(row)
            candidate_pool.append({"config": plan, "metrics": m, "source": "trailing_grid"})

    best = (max([r for r in results if r["N"] >= 5],
                key=lambda r: r.get("Exp_bps", -1e9))
            if results else None)
    return {"results": results, "best": best}

def indicator_grid_search(score, df, sig, cfg, base_exit, ind_cache,
                          base_metrics, candidate_pool):
    """RSI, MACD, ADX, EMA, SMA, ATR, ROC, Momentum, Supertrend, etc."""
    ol = cfg.get("indicator_lab", cfg.get("oscillator_lab", {}))
    if not ol.get("enabled"): return {"note": "disabled"}

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    vol = df["volume"].values.astype(float)

    ind_values = {}
    # RSI
    for p in ol.get("periods", {}).get("rsi", [14]):
        ind_values[f"rsi_{p}"] = rsi(close, p)
    # Stoch
    for params in ol.get("periods", {}).get("stoch", [[14, 3, 3]]):
        k, d = osc_stoch(high, low, close, *params)
        ind_values[f"stoch_{params[0]}k"] = k
    # CCI
    for p in ol.get("periods", {}).get("cci", [14]):
        ind_values[f"cci_{p}"] = osc_cci(high, low, close, p)
    # Williams
    for p in ol.get("periods", {}).get("williams_r", [14]):
        ind_values[f"wr_{p}"] = osc_williams_r(high, low, close, p)
    # MFI
    for p in ol.get("periods", {}).get("mfi", [14]):
        ind_values[f"mfi_{p}"] = osc_mfi(high, low, close, vol, p)
    # TSI
    for params in ol.get("periods", {}).get("tsi", [[25, 13]]):
        ind_values[f"tsi_{params[0]}_{params[1]}"] = osc_tsi(close, *params)
    # Ultimate
    for params in ol.get("periods", {}).get("ultimate", [[7, 14, 28]]):
        ind_values[f"ult_{params[0]}"] = osc_ultimate(high, low, close, tuple(params))
    # MACD
    for params in ol.get("periods", {}).get("macd", [[12, 26, 9]]):
        ind_values[f"macd_{params[0]}_{params[1]}_{params[2]}"] = macd_hist(close, *params)
    # ADX
    for p in ol.get("periods", {}).get("adx", [14]):
        ind_values[f"adx_{p}"] = adx(high, low, close, p)
    # EMA
    for p in ol.get("periods", {}).get("ema", [20, 50]):
        ind_values[f"ema_{p}"] = ema(close, p)
    # SMA
    for p in ol.get("periods", {}).get("sma", [20, 50]):
        ind_values[f"sma_{p}"] = sma(close, p)
    # ROC
    for p in ol.get("periods", {}).get("roc", [10, 20]):
        ind_values[f"roc_{p}"] = roc(close, p)
    # Momentum
    for p in ol.get("periods", {}).get("momentum", [10, 20]):
        ind_values[f"mom_{p}"] = momentum(close, p)
    # Supertrend direction
    for params in ol.get("periods", {}).get("supertrend", [[10, 3.0]]):
        ind_values[f"st_{params[0]}_{params[1]}"] = supertrend_basic(high, low, close, *params)

    results = []
    ac = ol.get("acceptance_criteria", {})
    min_trades = ac.get("min_trades", 20)

    for name, osc in ind_values.items():
        for filter_mode in ["confirm", "exclude"]:
            if filter_mode == "confirm":
                # For short: signal only if oscillator confirms (e.g. RSI < 70)
                if "rsi" in name or "stoch" in name:
                    filtered = sig * (osc < 70)
                elif "wr" in name:
                    filtered = sig * (osc < -20)
                elif "mfi" in name:
                    filtered = sig * (osc < 80)
                elif "st_" in name:
                    filtered = sig * (osc == -1)
                elif "ema" in name or "sma" in name:
                    filtered = sig * (close < osc)
                elif "adx" in name:
                    filtered = sig * (osc > 20)
                else:
                    filtered = sig * (osc < np.percentile(osc, 80))
            else:  # exclude
                if "rsi" in name or "stoch" in name:
                    filtered = sig * (osc > 30)
                elif "wr" in name:
                    filtered = sig * (osc > -80)
                elif "mfi" in name:
                    filtered = sig * (osc > 20)
                else:
                    filtered = sig * (osc > np.percentile(osc, 20))

            tr = classify_trades(simulate(score, df, filtered, cfg, base_exit, ind_cache))
            if len(tr) < min_trades: continue
            m = calc_metrics(tr)

            base_pf = _pf_num(base_metrics)
            cur_pf = _pf_num(m)
            improvements = {
                "pf": cur_pf - base_pf,
                "exp": m.get("Exp_bps", 0) - base_metrics.get("Exp_bps", 0),
                "dd": base_metrics.get("DD", 0) - m.get("DD", 0),
                "sharpe": m.get("Sharpe", 0) - base_metrics.get("Sharpe", 0),
            }
            accepted = (
                improvements["pf"] >= ac.get("min_pf_improvement", 0.10) or
                improvements["exp"] >= ac.get("min_expectancy_improvement", 2.0) or
                (improvements["dd"] >= ac.get("min_dd_improvement", 2.0) and
                 improvements["sharpe"] >= ac.get("min_sharpe_improvement", 0.15))
            )
            row = {"indicator": name, "filter": filter_mode, **m,
                   "improvement_pf": round(improvements["pf"], 3),
                   "improvement_exp": round(improvements["exp"], 3),
                   "improvement_dd": round(improvements["dd"], 3),
                   "improvement_sharpe": round(improvements["sharpe"], 3),
                   "accepted": accepted}
            results.append(row)
            if accepted:
                candidate_pool.append({
                    "config": {**base_exit, "indicator": name, "filter_mode": filter_mode},
                    "metrics": m, "source": "indicator_lab",
                })

    results.sort(key=lambda r: -r.get("improvement_exp", -1e9))
    return {"results": results[:30], "accepted": [r for r in results if r.get("accepted")],
            "n_candidates": len(ind_values) * 2}

# ══════════════════════════════════════════════════════════════════════
#  ANALYTICS (unchanged)
# ══════════════════════════════════════════════════════════════════════
def by_hour(trades):
    g = defaultdict(list)
    for t in trades: g[t.get("hour", 0)].append(t)
    return {f"{h:02d}": {**calc_metrics(ts), "n": len(ts)}
            for h, ts in sorted(g.items())}

def by_session(trades):
    b = {"ASIA": [], "EUROPE": [], "USA": []}
    for t in trades:
        h = t.get("hour", 0)
        if 0 <= h < 8: b["ASIA"].append(t)
        elif 8 <= h < 16: b["EUROPE"].append(t)
        else: b["USA"].append(t)
    return {k: {**calc_metrics(v), "n": len(v)} for k, v in b.items()}

def by_weekday(trades):
    names = ["MON","TUE","WED","THU","FRI","SAT","SUN"]
    g = defaultdict(list)
    for t in trades: g[t.get("dow", 0)].append(t)
    return {names[d]: {**calc_metrics(ts), "n": len(ts)}
            for d, ts in sorted(g.items())}

def by_volume(trades):
    vols = [t.get("vr_e", 0) for t in trades if t.get("vr_e", 0) > 0]
    if len(vols) < 5: return {}
    q25, q75 = np.percentile(vols, [25, 75])
    b = {"LOW": [], "MEDIUM": [], "HIGH": [], "EXPLOSIVE": []}
    for t in trades:
        v = t.get("vr_e", 0)
        if v <= 0: continue
        if v < q25: b["LOW"].append(t)
        elif v < q75: b["MEDIUM"].append(t)
        elif v < 3.0: b["HIGH"].append(t)
        else: b["EXPLOSIVE"].append(t)
    return {k: {**calc_metrics(v), "n": len(v)} for k, v in b.items()}

def by_volatility(trades):
    atrs = [t.get("atr_pct_e", 0) for t in trades if t.get("atr_pct_e", 0) > 0]
    if len(atrs) < 5: return {}
    q25, q75 = np.percentile(atrs, [25, 75])
    b = {"LOW": [], "MEDIUM": [], "HIGH": []}
    for t in trades:
        a = t.get("atr_pct_e", 0)
        if a <= 0: continue
        if a < q25: b["LOW"].append(t)
        elif a < q75: b["MEDIUM"].append(t)
        else: b["HIGH"].append(t)
    return {k: {**calc_metrics(v), "n": len(v)} for k, v in b.items()}

def leverage_sim(trades, levels, capital=10000):
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0: return {}
    out = {}
    for lev in levels:
        amp = nets * lev
        eq = np.cumprod(1 + amp)
        if len(eq) == 0: continue
        peak = np.maximum.accumulate(eq)
        dd = float((eq/peak - 1).min() * 100)
        rng = np.random.default_rng(SEED)
        ruined = 0
        for _ in range(500):
            s = amp[rng.integers(0, len(amp), size=len(amp))]
            e = np.cumprod(1 + s)
            if (e <= 0.5).any(): ruined += 1
        max_single = float(-amp.min()*100) if (amp < 0).any() else 0.0
        rec = (dd > -20.0) and (max_single < 20.0) and (ruined/500 < 0.05)
        out[f"{lev}x"] = {
            "leverage": lev, "max_dd_pct": round(dd, 2),
            "max_single_loss_pct": round(max_single, 2),
            "ruin_probability": round(ruined/500, 4),
            "recommended": rec,
        }
    return out

def correlation_analysis(trades):
    if len(trades) < 20: return {"note": "insufficient_trades"}
    dims = {
        "score_entry": [t.get("se", 50) for t in trades],
        "atr_pct": [t.get("atr_pct_e", 0) for t in trades],
        "rsi_entry": [t.get("rsi_e", 50) for t in trades],
        "volume_ratio": [t.get("vr_e", 0) for t in trades],
        "hour": [t.get("hour", 0) for t in trades],
        "dow": [t.get("dow", 0) for t in trades],
        "bars": [t.get("bars", 0) for t in trades],
        "result": [t.get("net", 0) for t in trades],
    }
    keys = list(dims.keys())
    matrix_pearson = {}; matrix_spearman = {}
    for k1 in keys:
        matrix_pearson[k1] = {}; matrix_spearman[k1] = {}
        for k2 in keys:
            matrix_pearson[k1][k2] = round(pearson_corr(dims[k1], dims[k2]), 4)
            matrix_spearman[k1][k2] = round(rank_corr(dims[k1], dims[k2]), 4)
    return {"pearson": matrix_pearson, "spearman": matrix_spearman,
            "n_trades": len(trades)}

# ══════════════════════════════════════════════════════════════════════
#  ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════
def robustness_test(trades, score, close, high, low, signals, cfg, exit_plan):
    r = cfg["robustness"]
    if len(trades) < 10: return {"note": "insufficient_trades"}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]

    rng = np.random.default_rng(SEED)
    b_pfs = []
    for _ in range(r["bootstrap_iters"]):
        s = nets[rng.integers(0, len(nets), size=len(nets))]
        gp = s[s > 0].sum() if (s > 0).any() else 0
        gl = -s[s < 0].sum() if (s < 0).any() else 0
        b_pfs.append(gp/gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    b_pfs = np.array(b_pfs)

    n = len(score); fold_size = max(100, n // r["wfo_folds"])
    wfo = []
    for f in range(r["wfo_folds"]):
        s = fold_size * (f + 1); e = min(fold_size * (f + 2), n)
        if e - s < 100: continue
        sig_f = emit_signals(score[s:e], 80, "short")
        if sig_f.sum() < 3: continue
        tr = simulate(score[s:e], {"close": close[s:e], "high": high[s:e],
                                   "low": low[s:e], "volume": np.ones(e-s),
                                   "timestamp": pd.date_range("2026-01-01", periods=e-s, freq="1min")},
                      sig_f, cfg, exit_plan)
        if len(tr) < 3: continue
        wfo.append(calc_metrics(tr))

    oos_n = int(len(trades) * r["oos_ratio"])
    is_trades = trades[:-oos_n] if oos_n > 0 else trades
    oos_trades = trades[-oos_n:] if oos_n > 0 else []
    is_m = calc_metrics(is_trades)
    oos_m = calc_metrics(oos_trades)

    perm_means = []
    for _ in range(min(200, r["permutation_iters"])):
        s = nets[rng.permutation(len(nets))]
        perm_means.append(s.mean())
    p_val = float(np.mean(np.array(perm_means) >= nets.mean()))

    sr = float(np.mean(nets)/(np.std(nets, ddof=1)+1e-9))
    n_trials = 100
    e_max = np.log(np.log(max(2, n_trials)))
    dsr = float((sr - e_max) * np.sqrt(len(nets) - 1))

    return {
        "bootstrap_pf": {"p5": round(float(np.percentile(b_pfs, 5)), 3),
                         "p50": round(float(np.percentile(b_pfs, 50)), 3),
                         "p95": round(float(np.percentile(b_pfs, 95)), 3)},
        "wfo_folds": wfo,
        "oos_is_metrics": is_m, "oos_oos_metrics": oos_m,
        "permutation_p": round(p_val, 4),
        "dsr": round(dsr, 3),
    }

# ══════════════════════════════════════════════════════════════════════
#  CERTIFICATION
# ══════════════════════════════════════════════════════════════════════
def certify(m, cfg):
    c = cfg["certification"]
    n = m.get("N", 0)
    pf = _pf_num(m)
    wr = m.get("WR", 0)
    sh = m.get("Sharpe", 0)
    dd = m.get("DD", 0)
    for key, label in [("platinum", "PLATINUM"), ("gold", "GOLD"), ("silver", "SILVER")]:
        t = c[key]
        if (n >= t["min_n"] and pf >= t["min_pf"] and wr >= t["min_wr"] and
            sh >= t["min_sharpe"] and dd >= t["max_dd"]):
            return label
    return "REJECTED"

# ══════════════════════════════════════════════════════════════════════
#  PRESCAN (quick GOLD tier detection)
# ══════════════════════════════════════════════════════════════════════
def prescan_tier(symbol, df, cfg):
    """Quick classification to pre-filter GOLD-tier assets."""
    try:
        score = compute_dog_score(df, cfg)
        sig = emit_signals(score, 70, "short")
        trades = classify_trades(simulate(score, df, sig, cfg,
                                          cfg["base_indicator"]["reference_exit"]))
        m = calc_metrics(trades)
        return certify(m, cfg), m
    except Exception as e:
        emit(f"  prescan {symbol}: {e}")
        return "REJECTED", {}

def prescan_gold(symbols, days, cfg):
    """Return list of symbols that pass GOLD/PLATINUM prescan."""
    data = load_universe(symbols, days, cfg["universe"]["min_bars_required"])
    if not data: return []
    gold = []
    for sym, df in data.items():
        tier, _ = prescan_tier(sym, df, cfg)
        if tier in ("PLATINUM", "GOLD"):
            gold.append(sym)
            emit(f"  ✅ GOLD prescan: {sym} → {tier}")
    return gold

# ══════════════════════════════════════════════════════════════════════
#  PREMIUM GOLD SIGNAL CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def is_premium_gold_signal(trade, asset_cert, asset_be_friendly):
    if trade.get("quality") != "A": return False
    if asset_cert not in ("PLATINUM", "GOLD"): return False
    if not asset_be_friendly: return False
    return True

def count_premium_gold(trades, asset_cert, asset_be_friendly):
    if not trades: return {"count": 0, "pct": 0.0}
    premium = sum(1 for t in trades
                  if is_premium_gold_signal(t, asset_cert, asset_be_friendly))
    return {"count": premium,
            "pct": round(100.0 * premium / len(trades), 2) if trades else 0.0}

# ══════════════════════════════════════════════════════════════════════
#  ANALYZE ONE ASSET (full pipeline with multi-mode optimization)
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    banner(f"ANALYZING {symbol}")
    candidate_pool = []
    try:
        score = compute_dog_score(df, cfg)
        close = df["close"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)
        vol = df["volume"].values.astype(float)

        ind_cache = {
            "atr": atr(high, low, close, cfg["base_indicator"]["score_lookbacks"]["atr"]),
            "rsi": rsi(close, cfg["base_indicator"]["score_lookbacks"]["rsi"]),
            "vol_ma": pd.Series(vol).rolling(20, min_periods=10).mean().values,
        }

        # ── Score grid ────────────────────────────────────────────────
        emit("Score grid (exhaustive)...")
        base_exit = cfg["base_indicator"]["reference_exit"]
        sg = score_grid_search(score, df, cfg, base_exit, ind_cache, candidate_pool)
        if not sg["best"]:
            return {"symbol": symbol, "status": "no_valid_score",
                    "ic_h1": round(compute_ic(score, close, 1), 4)}, []

        optimal_level = sg["best"]["level"]
        optimal_score_short = 100 - optimal_level
        emit(f"  Best score level={optimal_level} (short < {optimal_score_short})")

        sig = emit_signals(score, optimal_level, "short")
        base_trades = classify_trades(simulate(score, df, sig, cfg, base_exit, ind_cache))
        base_metrics = calc_metrics(base_trades)
        emit(f"  Base: N={base_metrics['N']} PF={base_metrics['PF']} "
             f"TradeA%={base_metrics['trade_a_pct']} BE_score={base_metrics['be_score']}")

        # ── BE grid ───────────────────────────────────────────────────
        emit("BE exhaustive grid...")
        be = be_grid_search(score, df, sig, cfg, base_exit, ind_cache, candidate_pool)
        be_best = be["best"]
        emit(f"  BE best: trigger={be_best.get('be_trigger')} "
             f"shift={be_best.get('be_shift')} PF={be_best.get('PF')}")

        exit_with_be = {**base_exit}
        if be_best.get("be_trigger"):
            exit_with_be["be_trigger"] = be_best["be_trigger"]
            exit_with_be["be_shift"] = be_best.get("be_shift", 0.0)

        # ── SL/TP grid ────────────────────────────────────────────────
        emit("SL/TP exhaustive grid...")
        sltp = sltp_grid_search(score, df, sig, cfg, exit_with_be, ind_cache, candidate_pool)
        if sltp.get("best"):
            s_best = sltp["best"]
            emit(f"  SL/TP best: sl={s_best['sl_mode']}/{s_best['sl_val']} "
                 f"tp={s_best['tp_mode']}/{s_best['tp_val']} PF={s_best['PF']}")
            exit_with_sltp = {**exit_with_be,
                              "sl_mode": s_best["sl_mode"], "sl_val": s_best["sl_val"],
                              "tp_mode": s_best["tp_mode"], "tp_val": s_best["tp_val"]}
        else:
            exit_with_sltp = exit_with_be

        # ── Trailing grid ─────────────────────────────────────────────
        emit("Trailing grid...")
        tr_g = trailing_grid_search(score, df, sig, cfg, exit_with_sltp, ind_cache, candidate_pool)
        trail_best = tr_g["best"]
        final_exit = {**exit_with_sltp}
        if trail_best and trail_best.get("trail_trigger"):
            final_exit["trail_trigger"] = trail_best["trail_trigger"]
            final_exit["trail_gap"] = trail_best["trail_gap"]
            emit(f"  Trail best: trigger={trail_best['trail_trigger']} "
                 f"gap={trail_best['trail_gap']} PF={trail_best.get('PF')}")

        # ── Final simulation ──────────────────────────────────────────
        final_trades = classify_trades(simulate(score, df, sig, cfg, final_exit, ind_cache))
        final_metrics = calc_metrics(final_trades)

        # ── BE-friendly classification ────────────────────────────────
        be_friendly = be_friendly_score(final_trades)
        be_is_friendly = be_friendly["label"] in ("Excelente", "Bueno")
        emit(f"  BE-friendly: {be_friendly['label']} (score={be_friendly['score']})")

        # ── Indicator lab ─────────────────────────────────────────────
        ind_results = {"note": "skipped"}
        if final_metrics["N"] >= 10:
            emit("Indicator lab (RSI/MACD/ADX/EMA/SMA/ATR/ROC/Momentum/Supertrend)...")
            ind_results = indicator_grid_search(score, df, sig, cfg, final_exit,
                                                 ind_cache, final_metrics, candidate_pool)

        # ── Certification ─────────────────────────────────────────────
        cert = certify(final_metrics, cfg)

        # ── Premium Gold % ────────────────────────────────────────────
        premium_gold = count_premium_gold(final_trades, cert, be_is_friendly)
        final_metrics["premium_pct"] = premium_gold["pct"]
        final_metrics["premium_count"] = premium_gold["count"]

        # ── Analytics ─────────────────────────────────────────────────
        hourly = by_hour(final_trades)
        sessions = by_session(final_trades)
        weekday = by_weekday(final_trades)
        vol_r = by_volume(final_trades)
        vola_r = by_volatility(final_trades)
        lev_sim = leverage_sim(final_trades, cfg["analytics"]["leverage"])
        corr = correlation_analysis(final_trades)

        # ── Timer (strategic) ─────────────────────────────────────────
        timer = timer_analysis(final_trades, len(df))

        # ── Robustness ────────────────────────────────────────────────
        rob = robustness_test(final_trades, score, close, high, low, sig, cfg, final_exit)

        # ── IC ────────────────────────────────────────────────────────
        ic_1 = compute_ic(score, close, 1)
        ic_5 = compute_ic(score, close, 5)
        ic_15 = compute_ic(score, close, 15)

        # ── Multi-mode optimization ───────────────────────────────────
        modes = optimize_all_modes(candidate_pool)

        report = {
            "symbol": symbol, "status": "ok", "n_bars": len(df),
            "ic_h1": round(ic_1, 4), "ic_h5": round(ic_5, 4), "ic_h15": round(ic_15, 4),
            "score_grid": {"best": sg["best"], "balanced": sg["balanced"],
                           "conservative": sg["conservative"], "aggressive": sg["aggressive"]},
            "optimal_score_short": optimal_score_short,
            "baseline": base_metrics,
            "be_grid": {"best": be_best, "n_combos": be["n_combos"]},
            "be_friendly": be_friendly,
            "sltp_best": sltp.get("best"),
            "trail_best": trail_best,
            "final_config": final_exit,
            "final_metrics": final_metrics,
            "indicator_lab": ind_results,
            "analytics": {"hourly": hourly, "sessions": sessions, "weekday": weekday,
                          "volume": vol_r, "volatility": vola_r, "leverage": lev_sim},
            "correlations": corr,
            "timer": timer,
            "robustness": rob,
            "certification": cert,
            "modes": modes,
            "premium_gold_pct": premium_gold["pct"],
            "premium_gold_count": premium_gold["count"],
        }
        emit(f"✅ {symbol}: N={final_metrics['N']} PF={final_metrics['PF']} "
             f"WR={final_metrics['WR']}% TradeA%={final_metrics['trade_a_pct']} "
             f"BE={be_friendly['label']} Premium%={premium_gold['pct']} → {cert}")
        return report, final_trades
    except Exception as e:
        emit(f"❌ {symbol}: {e}")
        return {"symbol": symbol, "status": "error", "error": str(e),
                "traceback": traceback.format_exc()}, []

# ══════════════════════════════════════════════════════════════════════
#  RANKING + SCANNER PRIORITY
# ══════════════════════════════════════════════════════════════════════
def build_ranking(per_asset):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        fm = rep.get("final_metrics", {})
        base = rep.get("baseline", {})
        be = rep.get("be_friendly", {})
        timer = rep.get("timer", {})
        r = {
            "symbol": sym,
            "PF": _pf_num(fm),
            "Exp_bps": fm.get("Exp_bps", 0),
            "WR": fm.get("WR", 0),
            "Sharpe": fm.get("Sharpe", 0),
            "Sortino": fm.get("Sortino", 0),
            "DD": fm.get("DD", 0),
            "N": fm.get("N", 0),
            "trade_a_pct": fm.get("trade_a_pct", 0),
            "be_hit_rate": fm.get("be_hit_rate", 0),
            "be_score": be.get("score", 0),
            "be_label": be.get("label", "No data"),
            "premium_pct": rep.get("premium_gold_pct", 0),
            "premium_count": rep.get("premium_gold_count", 0),
            "baseline_PF": _pf_num(base),
            "optimal_score": rep.get("optimal_score_short", 20),
            "certification": rep.get("certification", "REJECTED"),
            "ic_h1": rep.get("ic_h1", 0),
            "timer_regularity": timer.get("regularity", 0),
            "timer_avg_gap": timer.get("avg_gap_bars", 0),
            "timer_stability": timer.get("stability", "—"),
        }
        def nv(v, c):
            return max(-1, min(1, v/c)) if isinstance(v, (int, float)) else 0.0
        composite = (
            0.20*nv(r["PF"], 3.0) + 0.15*nv(r["Exp_bps"], 40.0) +
            0.10*nv(r["Sharpe"], 3.0) + 0.10*nv(r["Sortino"], 5.0) +
            0.08*nv(-r["DD"], 20.0) + 0.08*min(1.0, r["N"]/50.0) +
            0.10*(r["trade_a_pct"]/100.0) +
            0.10*(r["be_score"]/100.0) +
            0.09*(r["premium_pct"]/100.0) +
            0.10*(1.0 if r["certification"]=="PLATINUM" else
                  0.7 if r["certification"]=="GOLD" else
                  0.4 if r["certification"]=="SILVER" else 0.0)
        )
        r["composite"] = round(composite, 4)
        r["scanner_priority"] = round(composite * (1.0 + 0.1*abs(r["ic_h1"])/0.05), 4)
        rows.append(r)
    rows.sort(key=lambda x: -x["composite"])
    for i, r in enumerate(rows): r["rank"] = i + 1
    return rows

def scanner_priority_from_report(rep):
    """Compute scanner priority for a single asset report."""
    if rep.get("status") != "ok": return 0.0
    cert = rep.get("certification", "REJECTED")
    cert_score = {"PLATINUM": 1.0, "GOLD": 0.8, "SILVER": 0.4}.get(cert, 0)
    fm = rep.get("final_metrics", {})
    be = rep.get("be_friendly", {})
    timer = rep.get("timer", {})
    return round(
        0.30 * cert_score +
        0.20 * min(_pf_num(fm) / 2.0, 1.0) +
        0.15 * min(max(0, fm.get("Exp_bps", 0)) / 20.0, 1.0) +
        0.15 * (fm.get("trade_a_pct", 0) / 100.0) +
        0.10 * (be.get("score", 0) / 100.0) +
        0.10 * max(0, timer.get("regularity", 0))
    , 4)

# ══════════════════════════════════════════════════════════════════════
#  MODE COMPARISON TABLE
# ══════════════════════════════════════════════════════════════════════
def build_mode_comparison(per_asset):
    """Flat list: (mode, asset) with all metrics."""
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        modes = rep.get("modes", {})
        for mode_name, mode_data in modes.items():
            if "error" in mode_data: continue
            m = mode_data.get("metrics", {})
            rows.append({
                "symbol": sym,
                "mode": mode_name,
                "mode_label": mode_data.get("label", ""),
                "mode_score": mode_data.get("mode_score", 0),
                "PF": _pf_num(m),
                "Exp_bps": m.get("Exp_bps", 0),
                "WR": m.get("WR", 0),
                "Sharpe": m.get("Sharpe", 0),
                "Sortino": m.get("Sortino", 0),
                "DD": m.get("DD", 0),
                "N": m.get("N", 0),
                "trade_a_pct": m.get("trade_a_pct", 0),
                "be_score": m.get("be_score", 0),
                "be_hit_rate": m.get("be_hit_rate", 0),
                "config": json.dumps(mode_data.get("config", {})),
            })
    rows.sort(key=lambda r: (r["mode"], -r["mode_score"]))
    return rows

def build_mode_ranking(per_asset, mode_name):
    """Top assets for a specific mode."""
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        mode_data = rep.get("modes", {}).get(mode_name)
        if not mode_data or "error" in mode_data: continue
        m = mode_data.get("metrics", {})
        rows.append({
            "symbol": sym,
            "mode_score": mode_data.get("mode_score", 0),
            "PF": _pf_num(m), "Exp_bps": m.get("Exp_bps", 0),
            "WR": m.get("WR", 0), "Sharpe": m.get("Sharpe", 0),
            "DD": m.get("DD", 0), "N": m.get("N", 0),
            "trade_a_pct": m.get("trade_a_pct", 0),
            "be_score": m.get("be_score", 0),
        })
    rows.sort(key=lambda r: -r["mode_score"])
    for i, r in enumerate(rows): r["rank"] = i + 1
    return rows

# ══════════════════════════════════════════════════════════════════════
#  SCANNER SIMULATION
# ══════════════════════════════════════════════════════════════════════
def scanner_simulation(per_asset, trade_ledgers, cfg):
    ss = cfg["scanner_simulation"]
    if not ss.get("enabled"): return {"note": "disabled"}
    certified = [s for s, r in per_asset.items()
                 if r.get("status") == "ok" and
                 r.get("certification") in ("PLATINUM", "GOLD", "SILVER")]
    if not certified: return {"note": "no_certified_assets"}

    all_trades = []
    for sym in certified:
        for t in trade_ledgers.get(sym, []):
            all_trades.append({**t, "symbol": sym})
    if not all_trades: return {"note": "no_trades"}

    all_trades.sort(key=lambda t: t.get("entry_iso", ""))
    nets = np.array([t["net"] for t in all_trades], dtype=float)
    nets = nets[np.isfinite(nets)]

    global_metrics = calc_metrics(all_trades)
    entry_bars = sorted([t.get("entry_bar", 0) for t in all_trades])
    diffs = np.diff(entry_bars)
    avg_bars_between = float(np.mean(diffs)) if len(diffs) else 0

    sig_by_hour = Counter([t.get("hour", 0) for t in all_trades])
    sig_by_dow = Counter([t.get("dow", 0) for t in all_trades])

    eq = np.cumprod(1 + nets)
    peak = np.maximum.accumulate(eq)
    max_dd = float((eq/peak - 1).min() * 100) if len(eq) else 0

    return {
        "n_certified": len(certified),
        "n_total_trades": len(all_trades),
        "global_metrics": global_metrics,
        "avg_bars_between_signals": round(avg_bars_between, 1),
        "avg_minutes_between": round(avg_bars_between, 1),
        "signals_by_hour": dict(sorted(sig_by_hour.items())),
        "signals_by_dow": dict(sorted(sig_by_dow.items())),
        "portfolio_dd_1x": round(max_dd, 2),
        "capital_recommended": round(ss["portfolio_capital"] * 2, 2),
        "signals_per_day_avg": round(len(all_trades) / 90, 2),
        "signals_per_week_avg": round(len(all_trades) / 12.86, 2),
        "signals_per_month_avg": round(len(all_trades) / 3, 2),
        "certified_assets": certified,
    }

# ══════════════════════════════════════════════════════════════════════
#  MASTER CONFIG EXPORT (with all modes)
# ══════════════════════════════════════════════════════════════════════
def build_master_config(per_asset, ranking, cfg):
    master = {
        "project": PROJECT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_indicator": cfg["base_indicator"],
        "modes_available": {k: v["label"] for k, v in MODES.items()},
        "assets": {},
    }
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        if rep.get("certification") not in ("PLATINUM", "GOLD", "SILVER"): continue
        fm = rep.get("final_metrics", {})
        sg = rep.get("score_grid", {}) or {}
        fc = rep.get("final_config", {}) or {}
        an = rep.get("analytics", {}) or {}
        be = rep.get("be_friendly", {}) or {}
        timer = rep.get("timer", {}) or {}
        modes = rep.get("modes", {}) or {}

        best_hours = [h for h, m in an.get("hourly", {}).items()
                      if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0]
        best_sessions = [s for s, m in an.get("sessions", {}).items()
                         if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0]
        dow_map = {0: "MON", 1: "TUE", 2: "WED", 3: "THU", 4: "FRI", 5: "SAT", 6: "SUN"}
        best_days = [dow_map[d] for d, m in an.get("weekday", {}).items()
                     if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0]

        lev = an.get("leverage", {}) or {}
        max_lev = 1
        for k, v in lev.items():
            if v.get("recommended"):
                max_lev = max(max_lev, v.get("leverage", 1))

        # Per-mode optimal configs
        mode_configs = {}
        for mode_name, mode_data in modes.items():
            if "error" in mode_data: continue
            mode_configs[mode_name] = {
                "label": mode_data.get("label", ""),
                "config": mode_data.get("config", {}),
                "metrics": {
                    "PF": _pf_num(mode_data.get("metrics", {})),
                    "Exp_bps": mode_data.get("metrics", {}).get("Exp_bps", 0),
                    "WR": mode_data.get("metrics", {}).get("WR", 0),
                    "N": mode_data.get("metrics", {}).get("N", 0),
                    "DD": mode_data.get("metrics", {}).get("DD", 0),
                    "trade_a_pct": mode_data.get("metrics", {}).get("trade_a_pct", 0),
                },
                "mode_score": mode_data.get("mode_score", 0),
            }

        master["assets"][sym] = {
            "certification": rep["certification"],
            "be_friendly": be.get("label", "No data"),
            "be_friendly_score": be.get("score", 0),
            "score_optimal": (sg.get("best") or {}).get("level", 80),
            "score_short_threshold": rep.get("optimal_score_short", 20),
            "score_conservative": (sg.get("conservative") or {}).get("level"),
            "score_aggressive": (sg.get("aggressive") or {}).get("level"),
            "score_balanced": (sg.get("balanced") or {}).get("level"),
            "exit_config": fc,
            "best_hours": best_hours[:4],
            "best_sessions": best_sessions,
            "best_days": best_days,
            "max_leverage": max_lev,
            "timer": timer,
            "historical_metrics": {
                "PF": fm.get("PF"), "WR": fm.get("WR"), "Exp_bps": fm.get("Exp_bps"),
                "Sharpe": fm.get("Sharpe"), "DD": fm.get("DD"), "N": fm.get("N"),
                "trade_a_pct": fm.get("trade_a_pct", 0),
                "be_score": fm.get("be_score", 0),
                "premium_pct": fm.get("premium_pct", 0),
            },
            "mode_configs": mode_configs,
            "scanner_priority": scanner_priority_from_report(rep),
            "confidence": min(100, int(fm.get("N", 0) * 4 + fm.get("WR", 0) * 0.5 +
                                      (_pf_num(fm) * 10 if isinstance(fm.get("PF"), (int, float)) else 0) +
                                      fm.get("trade_a_pct", 0) * 0.3)),
        }
    return master

# ══════════════════════════════════════════════════════════════════════
#  REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════
def _safe_fmt(v, spec=".2f"):
    if isinstance(v, (int, float)):
        try: return format(v, spec)
        except: return str(v)
    return str(v)

def _format_asset_md(symbol, rep, trades):
    lines = [f"# {symbol} — {PROJECT_NAME}", ""]
    if not rep or rep.get("status") != "ok":
        lines.append(f"**Status:** {rep.get('status', 'unknown') if rep else 'missing'}")
        if rep and "error" in rep:
            lines.append(f"**Error:** {rep['error']}")
        return "\n".join(lines)

    fm = rep.get("final_metrics", {})
    be = rep.get("be_friendly", {})
    timer = rep.get("timer", {})
    lines += [
        f"**Certification:** `{rep.get('certification', 'REJECTED')}`",
        f"**BE-Friendly:** `{be.get('label', 'No data')}` (score {be.get('score', 0)})",
        f"**Bars analyzed:** {rep.get('n_bars', 0)}",
        f"**Premium Gold %:** {rep.get('premium_gold_pct', 0)}%",
        "",
        "## Final Metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Trades | {fm.get('N', 0)} |",
        f"| Win Rate | {_safe_fmt(fm.get('WR', 0), '.2f')}% |",
        f"| Profit Factor | {_safe_fmt(fm.get('PF', 0), '.3f')} |",
        f"| Expectancy (bps) | {_safe_fmt(fm.get('Exp_bps', 0), '.2f')} |",
        f"| Sharpe | {_safe_fmt(fm.get('Sharpe', 0), '.3f')} |",
        f"| Sortino | {_safe_fmt(fm.get('Sortino', 0), '.3f')} |",
        f"| Max Drawdown | {_safe_fmt(fm.get('DD', 0), '.2f')}% |",
        f"| Trade A % | {_safe_fmt(fm.get('trade_a_pct', 0), '.2f')}% |",
        f"| BE Hit Rate | {_safe_fmt(fm.get('be_hit_rate', 0), '.2f')}% |",
        f"| BE Score | {_safe_fmt(fm.get('be_score', 0), '.2f')} |",
        "",
    ]

    if timer and "avg_gap_bars" in timer:
        lines += [
            "## Timer (strategic)",
            "",
            f"- Avg gap: `{timer['avg_gap_bars']}` bars",
            f"- Median gap: `{timer['median_gap_bars']}` bars",
            f"- P90 gap: `{timer['p90_gap_bars']}` bars",
            f"- Regularity: `{timer['regularity']}` — **{timer['stability']}**",
            f"- Signals/day: `{timer['signals_per_day']}`",
            "",
        ]

    modes = rep.get("modes", {}) or {}
    if modes:
        lines += ["## Modes (per objective)", "",
                  "| Mode | PF | Exp | WR | N | DD | Trade A% |",
                  "|---|---|---|---|---|---|---|"]
        for mn, md in modes.items():
            if "error" in md: continue
            mm = md.get("metrics", {})
            lines.append(f"| {md.get('label', mn)} | "
                        f"{_safe_fmt(mm.get('PF', 0), '.2f')} | "
                        f"{_safe_fmt(mm.get('Exp_bps', 0), '.1f')} | "
                        f"{_safe_fmt(mm.get('WR', 0), '.1f')}% | "
                        f"{mm.get('N', 0)} | "
                        f"{_safe_fmt(mm.get('DD', 0), '.1f')}% | "
                        f"{_safe_fmt(mm.get('trade_a_pct', 0), '.1f')}% |")
        lines.append("")

    lines += ["## Trades", "", f"Total trades: **{len(trades)}** (see `trades.csv`)", ""]
    return "\n".join(lines)

def save_asset_report(symbol, report, trades, outdir):
    adir = Path(outdir) / "per_asset" / symbol
    adir.mkdir(parents=True, exist_ok=True)
    try: write_json(sanitize(report), adir / "report.json")
    except Exception as e: emit(f"⚠ report.json {symbol}: {e}")
    if trades:
        try: pd.DataFrame(trades).to_csv(adir / "trades.csv", index=False)
        except Exception as e: emit(f"⚠ trades.csv {symbol}: {e}")
    try:
        md = _format_asset_md(symbol, report, trades)
        (adir / "report.md").write_text(md, encoding="utf-8")
    except Exception as e: emit(f"⚠ report.md {symbol}: {e}")
    return adir

def save_reports(reports, per_asset, trade_ledgers, master_config, cfg):
    out = Path(cfg.get("reports", {}).get("directory", "reports"))
    out.mkdir(parents=True, exist_ok=True)
    master_name = cfg.get("reports", {}).get("master_config_name", "premium_gold_master_config.json")

    write_json(sanitize(reports), out / "global_summary.json")
    write_json(sanitize({"per_asset": per_asset}), out / "report_full.json")
    write_json(sanitize(master_config), out / master_name)

    if reports["ranking"]:
        pd.DataFrame(reports["ranking"]).to_csv(out / "ranking.csv", index=False)

    # Trade ledger
    rows = []
    for sym, ts in trade_ledgers.items():
        for t in ts: rows.append({**t, "symbol": sym})
    if rows:
        pd.DataFrame(rows).to_csv(out / "trade_ledger.csv", index=False)

    # Mode comparison
    mode_comp = build_mode_comparison(per_asset)
    if mode_comp:
        pd.DataFrame(mode_comp).to_csv(out / "mode_comparison.csv", index=False)

    # Mode rankings
    for mode_name in MODES:
        mr = build_mode_ranking(per_asset, mode_name)
        if mr:
            pd.DataFrame(mr).to_csv(out / f"mode_ranking_{mode_name}.csv", index=False)

    # Timer, BE, Trade A
    timer_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        t = rep.get("timer", {})
        if t: timer_rows.append({"symbol": sym, **t})
    if timer_rows:
        pd.DataFrame(timer_rows).to_csv(out / "timer_report.csv", index=False)

    be_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        be = rep.get("be_friendly", {})
        if be: be_rows.append({"symbol": sym, **be})
    if be_rows:
        pd.DataFrame(be_rows).to_csv(out / "be_friendly_report.csv", index=False)

    ta_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        fm = rep.get("final_metrics", {})
        ta_rows.append({
            "symbol": sym,
            "trade_a_pct": fm.get("trade_a_pct", 0),
            "premium_pct": fm.get("premium_pct", 0),
            "premium_count": fm.get("premium_count", 0),
            "be_score": fm.get("be_score", 0),
            "certification": rep.get("certification"),
        })
    if ta_rows:
        pd.DataFrame(ta_rows).to_csv(out / "trade_a_report.csv", index=False)

    # Premium Gold signals
    premium_signals = []
    for sym, trades in trade_ledgers.items():
        rep = per_asset.get(sym, {})
        cert = rep.get("certification", "REJECTED")
        be_label = rep.get("be_friendly", {}).get("label", "No data")
        be_is_friendly = be_label in ("Excelente", "Bueno")
        for t in trades:
            if is_premium_gold_signal(t, cert, be_is_friendly):
                premium_signals.append({**t, "symbol": sym,
                                       "asset_cert": cert,
                                       "be_label": be_label})
    if premium_signals:
        pd.DataFrame(premium_signals).to_csv(out / "premium_gold_signals.csv", index=False)

    # Aggregated category reports
    _agg(out / "hourly_report.csv", per_asset, "hourly")
    _agg(out / "volume_report.csv", per_asset, "volume")
    _agg(out / "volatility_report.csv", per_asset, "volatility")
    _agg(out / "leverage_report.csv", per_asset, "leverage")
    _agg(out / "sessions_report.csv", per_asset, "sessions")
    _agg(out / "dow_report.csv", per_asset, "weekday")

    # Score / BE / SLTP / Trail reports
    _key_report(out / "score_grid_report.csv", per_asset, "score_grid", "best")
    _key_report(out / "be_grid_report.csv", per_asset, "be_grid", "best")
    _key_report(out / "sltp_report.csv", per_asset, "sltp_best")
    _key_report(out / "trail_report.csv", per_asset, "trail_best")

    # Correlations
    corr_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        c = rep.get("correlations", {})
        if "pearson" in c:
            for k1, row in c["pearson"].items():
                for k2, v in row.items():
                    corr_rows.append({"symbol": sym, "dim1": k1, "dim2": k2,
                                     "pearson": v, "spearman": c["spearman"][k1][k2]})
    if corr_rows:
        pd.DataFrame(corr_rows).to_csv(out / "correlation_report.csv", index=False)

    # Robustness
    rob_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        rob = rep.get("robustness", {})
        if "bootstrap_pf" in rob:
            rob_rows.append({"symbol": sym,
                             "bs_pf_p5": rob["bootstrap_pf"]["p5"],
                             "bs_pf_p50": rob["bootstrap_pf"]["p50"],
                             "bs_pf_p95": rob["bootstrap_pf"]["p95"],
                             "dsr": rob.get("dsr", 0),
                             "permutation_p": rob.get("permutation_p", 1.0),
                             "is_pf": rob.get("oos_is_metrics", {}).get("PF"),
                             "oos_pf": rob.get("oos_oos_metrics", {}).get("PF")})
    if rob_rows:
        pd.DataFrame(rob_rows).to_csv(out / "robustness_report.csv", index=False)

    # Scanner config
    sc_rows = []
    for sym, cfg_a in master_config.get("assets", {}).items():
        sc_rows.append({
            "symbol": sym,
            "cert": cfg_a["certification"],
            "be_friendly": cfg_a["be_friendly"],
            "score_opt": cfg_a["score_optimal"],
            "score_short_threshold": cfg_a["score_short_threshold"],
            "sl_mode": cfg_a["exit_config"].get("sl_mode"),
            "sl_val": cfg_a["exit_config"].get("sl_val"),
            "tp_mode": cfg_a["exit_config"].get("tp_mode"),
            "tp_val": cfg_a["exit_config"].get("tp_val"),
            "be_trigger": cfg_a["exit_config"].get("be_trigger"),
            "be_shift": cfg_a["exit_config"].get("be_shift"),
            "max_leverage": cfg_a["max_leverage"],
            "PF": cfg_a["historical_metrics"]["PF"],
            "WR": cfg_a["historical_metrics"]["WR"],
            "Exp": cfg_a["historical_metrics"]["Exp_bps"],
            "trade_a_pct": cfg_a["historical_metrics"]["trade_a_pct"],
            "premium_pct": cfg_a["historical_metrics"]["premium_pct"],
            "scanner_priority": cfg_a["scanner_priority"],
            "confidence": cfg_a["confidence"],
        })
    if sc_rows:
        pd.DataFrame(sc_rows).to_csv(out / "scanner_configuration.csv", index=False)

    # Markdown summary
    md = [f"# {PROJECT_NAME}", "",
          f"Generated: {datetime.now(timezone.utc).isoformat()}", "",
          f"Assets analyzed: {len(per_asset)}", "",
          "## Top 20 Ranking (composite)", "",
          "| # | Symbol | Cert | PF | Exp | WR | N | DD | Trade A% | BE | Premium% |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in reports["ranking"][:20]:
        md.append(f"| {r['rank']} | {r['symbol']} | {r['certification']} | "
                 f"{r['PF']:.2f} | {r['Exp_bps']:.1f} | {r['WR']:.1f}% | "
                 f"{r['N']} | {r['DD']:.2f}% | {r['trade_a_pct']:.1f}% | "
                 f"{r['be_label']} | {r['premium_pct']:.1f}% |")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    emit(f"Reports → {out}")

def _agg(path, per_asset, key):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        d = rep.get("analytics", {}).get(key)
        if not d: continue
        for k, v in d.items():
            if isinstance(v, dict): rows.append({"symbol": sym, "bucket": k, **v})
    if rows: pd.DataFrame(rows).to_csv(path, index=False)

def _key_report(path, per_asset, *keys):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        d = rep
        for k in keys:
            if isinstance(d, dict) and k in d: d = d[k]
            else: d = None; break
        if d: rows.append({"symbol": sym, **d})
    if rows: pd.DataFrame(rows).to_csv(path, index=False)

# ══════════════════════════════════════════════════════════════════════
#  STAGE RESOLUTION
# ══════════════════════════════════════════════════════════════════════
def resolve_stage_symbols(cfg, override=None, gold_only=False, gold_file=None):
    """
    Determine which symbols to analyze.
    Returns (symbols, source, need_prescan).
    """
    if override:
        return override, "override", False

    universe = cfg.get("universe", {}) or {}
    stage = cfg.get("stage", "GOLD_ONLY" if gold_only else "ALL")

    # Try gold symbols file first
    gf = gold_file or universe.get("gold_symbols_file")
    if (gold_only or stage == "GOLD_ONLY") and gf:
        syms = read_symbols_file(gf)
        if syms:
            return syms, f"gold_file:{gf}", False

    # Try explicit symbols
    if universe.get("symbols"):
        return list(universe["symbols"]), "config", False

    # Try symbols file
    if universe.get("symbols_file"):
        syms = read_symbols_file(universe["symbols_file"])
        if syms:
            return syms, f"config_file:{universe['symbols_file']}", False

    # Auto-discover
    return None, "auto-discover", stage == "GOLD_ONLY" or gold_only

# ══════════════════════════════════════════════════════════════════════
#  MASTER ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════
def run_premium_gold_lab(cfg, symbols_override=None, force_refresh=False,
                          gold_only=False, gold_file=None):
    banner(PROJECT_NAME)
    t0 = time.time()

    symbols, source, need_prescan = resolve_stage_symbols(
        cfg, symbols_override, gold_only, gold_file)

    if not symbols:
        emit(f"Symbol source: {source}")
        symbols = discover_universe(cfg)
        if not symbols:
            symbols = cfg["universe"]["fallback_symbols"]
            emit(f"Using fallback: {len(symbols)}")

    emit(f"Stage: {cfg.get('stage', 'ALL')} | Gold-only: {gold_only}")
    emit(f"Symbols source: {source}")

    days = cfg["universe"]["primary_days"]
    min_bars = cfg["universe"]["min_bars_required"]
    emit(f"Loading {len(symbols)} assets · {days}d · min {min_bars} bars")

    # If GOLD_ONLY and no explicit list, do prescan to filter
    if need_prescan and gold_only:
        emit("GOLD pre-scan: filtering to GOLD/PLATINUM tier...")
        gold_syms = prescan_gold(symbols, days, cfg)
        if gold_syms:
            symbols = gold_syms
            emit(f"GOLD symbols after prescan: {len(symbols)}")
        else:
            emit("⚠ Prescan found no GOLD tier; proceeding with all")

    data = load_universe(symbols, days, min_bars, force=force_refresh)
    if not data:
        emit("❌ No data available. Aborting.")
        return None
    emit(f"✅ {len(data)} assets loaded")

    per_asset = {}; trade_ledgers = {}
    reports_dir = cfg.get("reports", {}).get("directory", "reports")

    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx+1}/{len(data)}] {sym}")
        rep, trades = analyze_asset(sym, df, cfg)
        per_asset[sym] = rep
        trade_ledgers[sym] = trades
        try:
            adir = save_asset_report(sym, rep, trades, reports_dir)
            emit(f"  💾 per-asset files → {adir}/")
        except Exception as e:
            emit(f"  ⚠ per-asset save failed for {sym}: {e}")

    banner("RANKING (composite)")
    ranking = build_ranking(per_asset)
    if ranking:
        for r in ranking[:10]:
            emit(f"  #{r['rank']} {r['symbol']:8s} {r['certification']:8s} "
                 f"PF={r['PF']:.2f} Exp={r['Exp_bps']:.1f} "
                 f"TradeA%={r['trade_a_pct']:.1f} BE={r['be_label']:12s} "
                 f"Premium%={r['premium_pct']:.1f}")
    else:
        emit("  (no valid assets to rank)")

    banner("MODE COMPARISON (top per mode)")
    for mode_name, mode_def in MODES.items():
        mr = build_mode_ranking(per_asset, mode_name)
        if mr:
            top = mr[0]
            emit(f"  {mode_def['label']:30s} → {top['symbol']:8s} "
                 f"PF={top['PF']:.2f} Exp={top['Exp_bps']:.1f} "
                 f"TradeA%={top['trade_a_pct']:.1f} BE={top['be_score']:.1f}")

    banner("SCANNER SIMULATION")
    scanner_sim = scanner_simulation(per_asset, trade_ledgers, cfg)
    emit(f"  Certified: {scanner_sim.get('n_certified', 0)} · "
         f"Total trades: {scanner_sim.get('n_total_trades', 0)}")
    emit(f"  Global PF: {scanner_sim.get('global_metrics', {}).get('PF', 0)}")

    banner("MASTER CONFIG EXPORT")
    master_config = build_master_config(per_asset, ranking, cfg)
    emit(f"  Exported {len(master_config.get('assets', {}))} certified assets")

    reports = {
        "project": PROJECT_NAME,
        "meta": {"generated_at": datetime.now(timezone.utc).isoformat(),
                 "n_assets": len(per_asset), "days": days,
                 "runtime_sec": round(time.time() - t0, 1),
                 "symbols_source": source,
                 "stage": cfg.get("stage", "ALL"),
                 "gold_only": gold_only},
        "ranking": ranking,
        "per_asset": per_asset,
        "scanner_simulation": scanner_sim,
        "master_config": master_config,
    }

    save_reports(reports, per_asset, trade_ledgers, master_config, cfg)

    banner("PER-ASSET FILES")
    for sym in per_asset:
        print(f"  {sym:8s} → {reports_dir}/per_asset/{sym}/{{report.json,trades.csv,report.md}}")

    banner("COMPLETE")
    emit(f"Total time: {time.time() - t0:.1f}s")
    return reports

# ══════════════════════════════════════════════════════════════════════
#  INTERACTIVE SETUP
# ══════════════════════════════════════════════════════════════════════
def should_auto_interactive(args, cfg):
    if args.interactive: return True
    if args.symbols or args.symbols_file or args.gold_file: return False
    u = cfg.get("universe", {}) or {}
    if u.get("symbols") or u.get("symbols_file") or u.get("gold_symbols_file"):
        return False
    return is_interactive()

def _interactive_setup(cfg):
    default_symbols = (cfg.get("universe", {}) or {}).get("symbols", []) or []
    default_days = (cfg.get("universe", {}) or {}).get("primary_days", 90)

    print()
    print("╔" + "═"*66 + "╗")
    print("║" + "  BACKTEST AFINADO PREMIUM GOLD — SETUP".center(66) + "║")
    print("╚" + "═"*66 + "╝")
    print()
    print("  Symbols to analyze:")
    print("    · Comma-separated:  BTC,ETH,DOGE,SOL")
    print("    · Or file path:     symbols.txt  (one per line)")
    if default_symbols:
        preview = ", ".join(default_symbols[:6])
        if len(default_symbols) > 6: preview += f", ... ({len(default_symbols)} total)"
        print(f"    · Default (config): {preview}")
    else:
        print("    · Default: auto-discover from exchanges")
    print()

    try: raw = input("  > ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  (cancelled — using defaults)")
        raw = ""

    symbols, source = [], "default"
    if raw:
        p = Path(raw)
        if p.exists() and p.is_file():
            s = read_symbols_file(raw)
            if s: symbols, source = s, f"file:{raw}"
        else:
            s = parse_symbols_arg(raw)
            if s: symbols, source = s, "interactive"

    if not symbols:
        if default_symbols:
            symbols, source = list(default_symbols), "config"

    try:
        raw_d = input(f"\n  Days of data to analyze [{default_days}]: ").strip()
        days = int(raw_d) if raw_d else default_days
    except (EOFError, KeyboardInterrupt):
        days = default_days
    except ValueError:
        print(f"  Invalid — using default {default_days}")
        days = default_days

    return symbols, days, source

# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST (DAPS-audit compliance)
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print(f"{PROJECT_NAME} — self-test...")
    np.random.seed(SEED)
    n = 1000
    base = 100 + np.cumsum(np.random.randn(n) * 0.1)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=n, freq="1min"),
        "open": base + np.random.randn(n)*0.05,
        "high": base + np.abs(np.random.randn(n)*0.5),
        "low": base - np.abs(np.random.randn(n)*0.5),
        "close": base,
        "volume": np.abs(np.random.randn(n)*1000) + 500,
    })
    cfg = {
        "base_indicator": {
            "score_weights": {"momentum": 0.2, "trend": 0.2, "volume": 0.2,
                              "weakness": 0.2, "structure": 0.2},
            "score_lookbacks": {"roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21,
                                "ema_slow": 50, "rsi": 14, "macd": [12, 26, 9],
                                "atr": 14, "volume_ma": 20, "vwap_ma": 20, "high_low": 50},
            "score_norm": {"zscore_window": 500, "zscore_min_periods": 100, "tanh_scale": 0.7},
            "reference_exit": {"sl_mode": "atr", "sl_val": 2.5, "tp_mode": "rr",
                               "tp_val": 2.5, "be_trigger": None, "be_shift": 0.0,
                               "trail_trigger": None, "trail_gap": None, "max_hold_bars": 60},
        },
        "costs": {"commission_bps": 10.0, "slippage_bps": 5.0, "spread_bps": 5.0},
        "certification": {
            "platinum": {"min_n": 100, "min_pf": 1.5, "min_wr": 50, "min_sharpe": 1.0, "max_dd": -20},
            "gold": {"min_n": 60, "min_pf": 1.3, "min_wr": 48, "min_sharpe": 0.7, "max_dd": -25},
            "silver": {"min_n": 40, "min_pf": 1.15, "min_wr": 45, "min_sharpe": 0.5, "max_dd": -30},
        },
    }
    score = compute_dog_score(df, cfg)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))
    sig = emit_signals(score, 80, "short")
    trades = classify_trades(simulate(score, df, sig, cfg, cfg["base_indicator"]["reference_exit"]))
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    print(f"  Trades: {len(trades)}")
    print(f"  Trade A %: {trade_a_percentage(trades)}%")

    # classify_trade unit tests
    assert classify_trade({"net": 0.02, "mae_pct": -0.1, "mfe_pct": 2.0}) == "A"
    assert classify_trade({"net": 0.002, "mae_pct": -1.0, "mfe_pct": 0.5}) == "B"
    assert classify_trade({"net": 0.001, "be": True, "mae_pct": -0.5, "mfe_pct": 1.0}) == "A"
    print("  classify_trade: OK")

    # be_friendly_score unit test
    be_test_trades = [
        {"be": True, "net": 0.001, "reason": "BE", "mfe_pct": 2.0},
        {"be": True, "net": 0.002, "reason": "BE", "mfe_pct": 3.0},
        {"be": False, "net": -0.01, "reason": "SL", "mfe_pct": -1.0},
    ]
    be_result = be_friendly_score(be_test_trades)
    assert be_result["be_hit_rate"] > 0
    assert be_result["label"] in ("Excelente", "Bueno", "Malo", "No recomendable")
    print(f"  be_friendly_score: OK (label={be_result['label']})")

    # timer_analysis unit test
    timer_test_trades = [{"entry_bar": 100}, {"entry_bar": 250}, {"entry_bar": 400}]
    timer_result = timer_analysis(timer_test_trades, 1000)
    assert timer_result["avg_gap_bars"] == 150
    print(f"  timer_analysis: OK (avg={timer_result['avg_gap_bars']})")

    # Symbol normalization
    assert normalize_symbol("DOGE") == "DOGE"
    assert normalize_symbol("doge/usdt") == "DOGE"
    assert normalize_symbol("BTC-USDT") == "BTC"
    assert normalize_symbol("ETHUSDT") == "ETH"
    print("  Symbol normalization: OK")

    # optimize_all_modes
    pool = [
        {"config": {"x": 1}, "metrics": {"PF": 2.0, "Exp_bps": 25, "WR": 60, "N": 100,
                                          "DD": -10, "trade_a_pct": 45, "be_score": 50,
                                          "Sharpe": 1.5, "Sortino": 2.0, "stability": 0.8}},
        {"config": {"x": 2}, "metrics": {"PF": 1.5, "Exp_bps": 15, "WR": 55, "N": 50,
                                          "DD": -5, "trade_a_pct": 55, "be_score": 70,
                                          "Sharpe": 1.0, "Sortino": 1.5, "stability": 0.7}},
    ]
    modes_result = optimize_all_modes(pool)
    assert "max_profit_factor" in modes_result
    assert modes_result["max_profit_factor"]["config"]["x"] == 1
    assert modes_result["best_be"]["config"]["x"] == 2
    print(f"  optimize_all_modes: OK ({len(modes_result)} modes)")

    # Premium signal
    assert is_premium_gold_signal({"quality": "A"}, "GOLD", True) is True
    assert is_premium_gold_signal({"quality": "B"}, "GOLD", True) is False
    assert is_premium_gold_signal({"quality": "A"}, "SILVER", True) is False
    assert is_premium_gold_signal({"quality": "A"}, "GOLD", False) is False
    print("  is_premium_gold_signal: OK")

    # calc_metrics returns all keys
    m = calc_metrics(trades) if trades else calc_metrics([])
    for k in ("N", "WR", "PF", "Exp_bps", "Sharpe", "Sortino", "DD",
              "trade_a_pct", "be_score", "stability"):
        assert k in m, f"missing key {k}"
    print(f"  calc_metrics keys: OK ({len(m)} keys)")

    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description=PROJECT_NAME)
    p.add_argument("--config", default="backtest_premium_gold.yml")
    p.add_argument("--symbols", help="Comma-separated symbols: BTC,ETH,DOGE")
    p.add_argument("--symbols-file", help="Path to symbols .txt file")
    p.add_argument("--gold-file", help="Path to GOLD symbols .txt file")
    p.add_argument("--gold-only", action="store_true",
                   help="Analyze only GOLD-tier assets")
    p.add_argument("--days", type=int)
    p.add_argument("--force", action="store_true")
    p.add_argument("--interactive", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()

    if args.test:
        self_test()
        return

    cfg = {}
    if Path(args.config).exists():
        try: cfg = load_config(args.config)
        except Exception as e:
            print(f"⚠ Could not load config {args.config}: {e}")
    cfg.setdefault("universe", {})
    validate_config(cfg)

    interactive = should_auto_interactive(args, cfg)
    if interactive:
        symbols, days, source = _interactive_setup(cfg)
        if not symbols:
            emit("No symbols selected — aborting.")
            return
        cfg["universe"]["primary_days"] = days
    else:
        symbols = None
        if args.symbols: symbols = parse_symbols_arg(args.symbols)
        elif args.symbols_file: symbols = read_symbols_file(args.symbols_file)
        if args.days: cfg["universe"]["primary_days"] = int(args.days)

    print()
    print("╔" + "═"*68 + "╗")
    print("║" + f"  {PROJECT_NAME}".center(68) + "║")
    print("╚" + "═"*68 + "╝")
    if symbols:
        print(f"  Symbols ({len(symbols)}): {', '.join(symbols[:10])}"
              + (" ..." if len(symbols) > 10 else ""))
    else:
        print("  Symbols: auto-discover from exchanges")
    print(f"  Days: {cfg['universe'].get('primary_days', 90)}")
    print(f"  Gold only: {args.gold_only or cfg.get('stage') == 'GOLD_ONLY'}")
    print(f"  Output: {cfg.get('reports', {}).get('directory', 'reports')}/")
    print()

    try:
        run_premium_gold_lab(cfg, symbols_override=symbols, force_refresh=args.force,
                             gold_only=args.gold_only, gold_file=args.gold_file)
    except Exception as e:
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
