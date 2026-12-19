#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DAPS Ω INFINITY — Research Laboratory
======================================
Full quantitative research lab.

Base indicator: DOG Indicator (frozen · gold standard).
Purpose: auto-discover, score-grid optimize, validate, certify, and
export a master scanner config for all certified assets.

USAGE:
  python daps_infinity_lab.py --config daps_infinity_lab.yml
  python daps_infinity_lab.py --config daps_infinity_lab.yml --symbols BTC,DOGE
  python daps_infinity_lab.py --test
"""
import os, sys, json, time, argparse, traceback
from datetime import datetime, timezone
from pathlib import Path
from collections import defaultdict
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

# ══════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════
def emit(msg): print(f"  {msg}", flush=True)
def banner(title, width=78):
    print("=" * width); print(title.center(width)); print("=" * width)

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

# ══════════════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════════════
def load_config(path):
    if not HAVE_YAML: raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f: return yaml.safe_load(f)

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

# ─── Universe discovery ───────────────────────────────────────────────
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
        # Get 24h volume
        try:
            tick = http_get(KRAKEN + "/0/public/Ticker", timeout=30)
            tickers = tick.get("result", {}) if tick else {}
        except Exception:
            tickers = {}

        for key, info in asset_pairs.items():
            pair = info.get("altname", "")
            if not pair.endswith("USDT") and "/USDT" not in pair: continue
            base = info.get("base", "")
            if base.startswith("X") and base[1:] not in STABLES:
                base = base[1:]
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

# ─── OHLCV fetch ──────────────────────────────────────────────────────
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
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_one, s, days, force): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                df = fut.result()
                if df is not None and len(df) >= min_bars:
                    out[s] = df
                    emit(f"✅ {s}: {len(df)} bars")
                elif df is not None:
                    emit(f"⚠ {s}: {len(df)} < {min_bars}")
            except Exception as e:
                emit(f"❌ {s}: {e}")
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

# ══════════════════════════════════════════════════════════════════════
#  OSCILLATOR LIBRARY (for experimental lab)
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
#  DOG INDICATOR (frozen scoring)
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

    momentum = (-30*roc5 - 15*roc15 - 5*roc30 - 20*(macd/atr_safe) + 0.5*(50-rsi14)/50)
    momentum = np.nan_to_num(momentum, 0, 0, 0)

    trend = -(ema9-ema21)/atr_safe - 0.5*(close-ema50)/atr_safe
    trend = np.nan_to_num(trend, 0, 0, 0)

    vm = pd.Series(vol).rolling(lb["volume_ma"], min_periods=10).mean().values
    bull = np.where(close > open_, vol, 0.0)
    bear = np.where(close < open_, vol, 0.0)
    bma = pd.Series(bull).rolling(lb["volume_ma"], min_periods=10).mean().values
    bema = pd.Series(bear).rolling(lb["volume_ma"], min_periods=10).mean().values
    volume = (bma - bema) / np.where(vm > 0, vm, 1e-9)
    volume = np.nan_to_num(volume, 0, 0, 0)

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

    sc = np.stack([norm(momentum), norm(trend), norm(volume), norm(weakness), norm(structure)])
    w = cfg["base_indicator"]["score_weights"]
    final = (w["momentum"]*sc[0] + w["trend"]*sc[1] + w["volume"]*sc[2] +
             w["weakness"]*sc[3] + w["structure"]*sc[4])
    return final

# ══════════════════════════════════════════════════════════════════════
#  SIGNAL EMISSION
# ══════════════════════════════════════════════════════════════════════
def emit_signals(score, threshold, direction="short"):
    """Emit signal when score crosses threshold. Short: score < (100 - th)."""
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
                    cand = e + d*bet*0 + (bes*ea if d > 0 else -bes*ea)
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
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(trades):
    if not trades:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0:
        return {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0,
                "Sharpe": 0.0, "Sortino": 0.0, "DD": 0.0, "AvgBars": 0.0}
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
    return {"N": len(nets), "WR": round(wr, 2),
            "PF": round(pf, 3) if np.isfinite(pf) else "inf",
            "Exp_bps": round(exp, 3), "Sharpe": round(sh, 3),
            "Sortino": round(so, 3), "DD": round(dd, 2),
            "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1)}

def compute_ic(score, close, h=1):
    n = len(score) - h
    if n < 30: return 0.0
    rets = (close[h:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return rank_corr(score[:n], rets)

# ══════════════════════════════════════════════════════════════════════
#  SCORE GRID (per-asset optimal activation)
# ══════════════════════════════════════════════════════════════════════
def score_grid_search(score, df, cfg, base_exit, ind_cache):
    """Test thresholds 55..100; find optimal/conservative/aggressive/balanced."""
    sg = cfg["score_grid"]
    levels = list(range(sg["min"], sg["max"]+1, sg["step"]))
    results = []
    for lvl in levels:
        sig = emit_signals(score, lvl, "short")
        trades = simulate(score, df, sig, cfg, base_exit, ind_cache)
        if len(trades) < 3: continue
        m = calc_metrics(trades)
        results.append({"level": lvl, **m})

    if not results: return {"results": [], "best": None, "balanced": None,
                            "conservative": None, "aggressive": None}

    valid = [r for r in results if r["N"] >= 5]

    def pick(key_fn, weight=1.0):
        return max(valid, key=key_fn) if valid else None

    # Best by expectancy
    best = pick(lambda r: r.get("Exp_bps", -1e9))

    # Balanced: expectancy × N^0.3 (prefers more trades)
    balanced = pick(lambda r: (r.get("Exp_bps", -1e9) *
                               (max(r["N"], 1) ** 0.3)))

    # Conservative: higher threshold (fewer but higher-quality signals)
    cons_cand = [r for r in valid if r["level"] >= 75]
    conservative = (max(cons_cand, key=lambda r: r.get("PF", 0)
                        if isinstance(r.get("PF"), (int, float)) else 0)
                    if cons_cand else best)

    # Aggressive: more trades (lower threshold), positive expectancy
    aggr_cand = [r for r in valid if r.get("Exp_bps", 0) > 0]
    aggressive = (max(aggr_cand, key=lambda r: r["N"])
                  if aggr_cand else best)

    return {"results": results[:20], "best": best, "balanced": balanced,
            "conservative": conservative, "aggressive": aggressive,
            "n_levels_tested": len(levels)}

# ══════════════════════════════════════════════════════════════════════
#  EXHAUSTIVE BE GRID
# ══════════════════════════════════════════════════════════════════════
def be_grid_search(score, df, sig, cfg, base_exit, ind_cache):
    """Exhaustive BE grid: 0.01-4 ATR × 0-1 ATR shift."""
    be = cfg["exit_grid"]["breakeven"]
    triggers = np.arange(be["trigger_start"], be["trigger_end"]+0.001, be["trigger_step"])
    shifts = np.arange(be["shift_start"], be["shift_end"]+0.001, be["shift_step"])

    # Baseline (no BE)
    base_trades = simulate(score, df, sig, cfg, base_exit, ind_cache)
    base_m = calc_metrics(base_trades)
    results = [{"be_trigger": None, "be_shift": 0.0, **base_m,
                "trades_saved": 0, "trades_lost": 0, "winners_killed": 0}]

    for trig in triggers:
        for sh in shifts:
            plan = {**base_exit, "be_trigger": float(trig), "be_shift": float(sh)}
            tr = simulate(score, df, sig, cfg, plan, ind_cache)
            if len(tr) < 5: continue
            m = calc_metrics(tr)
            # Count BE impacts
            be_hit = [t for t in tr if t["reason"] == "BE"]
            # Trades "saved" = trades where BE was triggered and outcome net >= 0
            saved = sum(1 for t in be_hit if t["net"] >= 0)
            # Trades "lost" = trades where BE triggered but would have been TP
            # (approximated: BE trigger but low mfe_pct)
            lost = sum(1 for t in be_hit if t["mfe_pct"] > 50)  # was going well
            results.append({
                "be_trigger": float(trig), "be_shift": float(sh), **m,
                "trades_saved": saved, "trades_lost": lost,
                "winners_killed": sum(1 for t in be_hit if t["net"] < 0.005),
            })

    valid = [r for r in results if r["N"] >= 5]
    best = max(valid, key=lambda r: r.get("Exp_bps", -1e9)) if valid else results[0]
    return {"results": results[:100], "best": best,
            "n_combos": len(triggers)*len(shifts), "baseline": base_m}

# ══════════════════════════════════════════════════════════════════════
#  OSCILLATOR LAB
# ══════════════════════════════════════════════════════════════════════
def oscillator_lab(score, df, sig, cfg, base_exit, ind_cache, base_metrics):
    """Test whether oscillator filters improve base performance."""
    ol = cfg["oscillator_lab"]
    if not ol.get("enabled"): return {"note": "disabled"}

    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    vol = df["volume"].values.astype(float)

    osc_values = {}
    for cand in ol["candidates"]:
        if cand == "rsi":
            for p in ol["periods"].get("rsi", [14]):
                osc_values[f"rsi_{p}"] = rsi(close, p)
        elif cand == "stoch":
            for params in ol["periods"].get("stoch", [[14, 3, 3]]):
                k, d = osc_stoch(high, low, close, *params)
                osc_values[f"stoch_{params[0]}k"] = k
                osc_values[f"stoch_{params[0]}d"] = d
        elif cand == "cci":
            for p in ol["periods"].get("cci", [14]):
                osc_values[f"cci_{p}"] = osc_cci(high, low, close, p)
        elif cand == "williams_r":
            for p in ol["periods"].get("williams_r", [14]):
                osc_values[f"wr_{p}"] = osc_williams_r(high, low, close, p)
        elif cand == "mfi":
            for p in ol["periods"].get("mfi", [14]):
                osc_values[f"mfi_{p}"] = osc_mfi(high, low, close, vol, p)
        elif cand == "tsi":
            for params in ol["periods"].get("tsi", [[25, 13]]):
                osc_values[f"tsi_{params[0]}_{params[1]}"] = osc_tsi(close, *params)
        elif cand == "ultimate":
            for params in ol["periods"].get("ultimate", [[7, 14, 28]]):
                osc_values[f"ult_{params[0]}"] = osc_ultimate(high, low, close, tuple(params))

    results = []
    ac = ol["acceptance_criteria"]

    for name, osc in osc_values.items():
        # Simple filter: only trade when oscillator confirms (e.g., RSI < 70 for short)
        # For short entries, filter out when RSI is already oversold (avoid chasing)
        for filter_mode in ["oversold_exclude", "confirm_reversal"]:
            if filter_mode == "oversold_exclude":
                # Exclude signals when osc is already at extreme
                if "rsi" in name:
                    filtered = sig * (osc > 30)  # don't short if already RSI < 30 (oversold)
                elif "wr" in name:
                    filtered = sig * (osc > -80)
                elif "mfi" in name:
                    filtered = sig * (osc > 20)
                else:
                    filtered = sig * (osc > np.percentile(osc, 20))
            else:  # confirm_reversal
                filtered = sig * (osc < np.percentile(osc, 80))

            trades = simulate(score, df, filtered, cfg, base_exit, ind_cache)
            if len(trades) < ac["min_trades"]: continue
            m = calc_metrics(trades)

            base_pf = base_metrics["PF"] if isinstance(base_metrics["PF"], (int, float)) else 0
            cur_pf = m["PF"] if isinstance(m["PF"], (int, float)) else 0

            improvements = {
                "pf": cur_pf - base_pf,
                "exp": m["Exp_bps"] - base_metrics["Exp_bps"],
                "dd": base_metrics["DD"] - m["DD"],  # positive = better
                "sharpe": m["Sharpe"] - base_metrics["Sharpe"],
            }
            accepted = (
                improvements["pf"] >= ac["min_pf_improvement"] or
                improvements["exp"] >= ac["min_expectancy_improvement"] or
                (improvements["dd"] >= ac["min_dd_improvement"] and
                 improvements["sharpe"] >= ac["min_sharpe_improvement"])
            )
            results.append({
                "osc": name, "filter": filter_mode, **m,
                "improvement_pf": round(improvements["pf"], 3),
                "improvement_exp": round(improvements["exp"], 3),
                "improvement_dd": round(improvements["dd"], 3),
                "improvement_sharpe": round(improvements["sharpe"], 3),
                "accepted": accepted,
            })

    results.sort(key=lambda r: -r.get("improvement_exp", -1e9))
    return {"results": results[:20],
            "accepted": [r for r in results if r.get("accepted")],
            "n_candidates": len(osc_values)*2}

# ══════════════════════════════════════════════════════════════════════
#  ANALYTICS: hourly, sessions, dow, volume, volatility, leverage, correlations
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
    """Compute correlation matrix between trade features and outcome."""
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
    matrix_pearson = {}
    matrix_spearman = {}
    for i, k1 in enumerate(keys):
        matrix_pearson[k1] = {}
        matrix_spearman[k1] = {}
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

    # Bootstrap PF
    rng = np.random.default_rng(SEED)
    b_pfs = []
    for _ in range(r["bootstrap_iters"]):
        s = nets[rng.integers(0, len(nets), size=len(nets))]
        gp = s[s > 0].sum() if (s > 0).any() else 0
        gl = -s[s < 0].sum() if (s < 0).any() else 0
        b_pfs.append(gp/gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    b_pfs = np.array(b_pfs)

    # WFO
    n = len(score); fold_size = n // r["wfo_folds"]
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

    # OOS split
    oos_n = int(len(trades) * r["oos_ratio"])
    is_trades = trades[:-oos_n] if oos_n > 0 else trades
    oos_trades = trades[-oos_n:] if oos_n > 0 else []
    is_m = calc_metrics(is_trades)
    oos_m = calc_metrics(oos_trades)

    # Permutation test
    perm_means = []
    for _ in range(min(200, r["permutation_iters"])):
        s = nets[rng.permutation(len(nets))]
        perm_means.append(s.mean())
    p_val = float(np.mean(np.array(perm_means) >= nets.mean()))

    # DSR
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
    pf = m.get("PF", 0) if isinstance(m.get("PF"), (int, float)) else 0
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
#  ANALYZE ONE ASSET (full pipeline)
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    banner(f"ANALYZING {symbol}")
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

        # Score grid
        emit("Score grid (55-100)...")
        base_exit = cfg["base_indicator"]["reference_exit"]
        sg = score_grid_search(score, df, cfg, base_exit, ind_cache)
        if not sg["best"]:
            return {"symbol": symbol, "status": "no_valid_score",
                    "ic_h1": round(compute_ic(score, close, 1), 4)}

        optimal_level = sg["best"]["level"]
        optimal_score_short = 100 - optimal_level

        # Signals with optimal score
        sig = emit_signals(score, optimal_level, "short")
        base_trades = simulate(score, df, sig, cfg, base_exit, ind_cache)
        base_metrics = calc_metrics(base_trades)
        emit(f"  Best level={optimal_level} (score<{100-optimal_level}): "
             f"N={base_metrics['N']} PF={base_metrics['PF']} Exp={base_metrics['Exp_bps']}")

        # BE grid
        emit("BE exhaustive grid...")
        be = be_grid_search(score, df, sig, cfg, base_exit, ind_cache)
        be_best = be["best"]
        emit(f"  BE best: trigger={be_best.get('be_trigger')} shift={be_best.get('be_shift')} "
             f"PF={be_best.get('PF')}")

        # Build exit with BE
        exit_with_be = {**base_exit}
        if be_best.get("be_trigger"):
            exit_with_be["be_trigger"] = be_best["be_trigger"]
            exit_with_be["be_shift"] = be_best.get("be_shift", 0.0)

        # Trailing grid (simplified, top 20 combos)
        emit("Trailing grid...")
        trail_cfg = cfg["exit_grid"]["trailing"]
        trail_results = []
        for trig in trail_cfg["trigger"]:
            for gap in trail_cfg["gap"]:
                plan = {**exit_with_be, "trail_trigger": trig, "trail_gap": gap}
                tr = simulate(score, df, sig, cfg, plan, ind_cache)
                if len(tr) < 5: continue
                m = calc_metrics(tr)
                trail_results.append({"trail_trigger": trig, "trail_gap": gap, **m})
        trail_best = (max([r for r in trail_results if r["N"] >= 5],
                          key=lambda r: r.get("Exp_bps", -1e9))
                      if trail_results else None)

        final_exit = {**exit_with_be}
        if trail_best and trail_best.get("trail_trigger"):
            final_exit["trail_trigger"] = trail_best["trail_trigger"]
            final_exit["trail_gap"] = trail_best["trail_gap"]

        # Final trades
        final_trades = simulate(score, df, sig, cfg, final_exit, ind_cache)
        final_metrics = calc_metrics(final_trades)

        # Oscillator lab (only if base is validated)
        osc_results = {"note": "skipped"}
        if final_metrics["N"] >= 10:
            emit("Oscillator lab...")
            osc_results = oscillator_lab(score, df, sig, cfg, final_exit,
                                          ind_cache, final_metrics)

        # Analytics
        hourly = by_hour(final_trades)
        sessions = by_session(final_trades)
        weekday = by_weekday(final_trades)
        vol_r = by_volume(final_trades)
        vola_r = by_volatility(final_trades)
        lev_sim = leverage_sim(final_trades, cfg["analytics"]["leverage"])
        corr = correlation_analysis(final_trades)

        # Robustness
        rob = robustness_test(final_trades, score, close, high, low, sig, cfg, final_exit)

        # IC
        ic_1 = compute_ic(score, close, 1)
        ic_5 = compute_ic(score, close, 5)
        ic_15 = compute_ic(score, close, 15)

        cert = certify(final_metrics, cfg)

        report = {
            "symbol": symbol, "status": "ok", "n_bars": len(df),
            "ic_h1": round(ic_1, 4), "ic_h5": round(ic_5, 4), "ic_h15": round(ic_15, 4),
            "score_grid": {"best": sg["best"], "balanced": sg["balanced"],
                           "conservative": sg["conservative"], "aggressive": sg["aggressive"]},
            "optimal_score_short": optimal_score_short,
            "baseline": base_metrics,
            "be_grid": {"best": be_best, "n_combos": be["n_combos"]},
            "trail_best": trail_best,
            "final_config": final_exit,
            "final_metrics": final_metrics,
            "oscillator_lab": osc_results,
            "analytics": {"hourly": hourly, "sessions": sessions, "weekday": weekday,
                          "volume": vol_r, "volatility": vola_r, "leverage": lev_sim},
            "correlations": corr,
            "robustness": rob,
            "certification": cert,
        }
        emit(f"✅ {symbol}: N={final_metrics['N']} PF={final_metrics['PF']} "
             f"Exp={final_metrics['Exp_bps']} → {cert}")
        return report, final_trades
    except Exception as e:
        emit(f"❌ {symbol}: {e}")
        return {"symbol": symbol, "status": "error", "error": str(e),
                "traceback": traceback.format_exc()}, []

# ══════════════════════════════════════════════════════════════════════
#  RANKING
# ══════════════════════════════════════════════════════════════════════
def build_ranking(per_asset):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        fm = rep.get("final_metrics", {})
        base = rep.get("baseline", {})
        r = {
            "symbol": sym,
            "PF": fm.get("PF", 0) if isinstance(fm.get("PF"), (int, float)) else 0,
            "Exp_bps": fm.get("Exp_bps", 0),
            "WR": fm.get("WR", 0),
            "Sharpe": fm.get("Sharpe", 0),
            "Sortino": fm.get("Sortino", 0),
            "DD": fm.get("DD", 0),
            "N": fm.get("N", 0),
            "baseline_PF": base.get("PF", 0) if isinstance(base.get("PF"), (int, float)) else 0,
            "baseline_Exp": base.get("Exp_bps", 0),
            "optimal_score": rep.get("optimal_score_short", 20),
            "certification": rep.get("certification", "REJECTED"),
            "ic_h1": rep.get("ic_h1", 0),
        }
        def nv(v, c):
            return max(-1, min(1, v/c)) if isinstance(v, (int, float)) else 0.0
        composite = (
            0.22*nv(r["PF"], 3.0) + 0.18*nv(r["Exp_bps"], 40.0) +
            0.12*nv(r["Sharpe"], 3.0) + 0.10*nv(r["Sortino"], 5.0) +
            0.10*nv(-r["DD"], 20.0) + 0.10*min(1.0, r["N"]/50.0) +
            0.08*abs(r["ic_h1"])/0.05 +
            0.10*(1.0 if r["certification"]=="PLATINUM" else
                  0.7 if r["certification"]=="GOLD" else
                  0.4 if r["certification"]=="SILVER" else 0.0)
        )
        r["composite"] = round(composite, 4)
        rows.append(r)
    rows.sort(key=lambda x: -x["composite"])
    for i, r in enumerate(rows): r["rank"] = i + 1
    return rows

# ══════════════════════════════════════════════════════════════════════
#  SCANNER SIMULATION (portfolio-level backtest)
# ══════════════════════════════════════════════════════════════════════
def scanner_simulation(per_asset, trade_ledgers, cfg):
    """Simulate running all certified assets simultaneously."""
    ss = cfg["scanner_simulation"]
    if not ss.get("enabled"): return {"note": "disabled"}
    certified = [s for s, r in per_asset.items()
                 if r.get("status") == "ok" and
                 r.get("certification") in ("PLATINUM", "GOLD", "SILVER")]
    if not certified:
        return {"note": "no_certified_assets"}

    # Aggregate all trades across certified assets
    all_trades = []
    for sym in certified:
        for t in trade_ledgers.get(sym, []):
            all_trades.append({**t, "symbol": sym})
    if not all_trades: return {"note": "no_trades"}

    all_trades.sort(key=lambda t: t.get("entry_iso", ""))
    nets = np.array([t["net"] for t in all_trades], dtype=float)
    nets = nets[np.isfinite(nets)]

    # Basic portfolio metrics
    global_metrics = calc_metrics(all_trades)

    # Time between signals
    entry_bars = sorted([t.get("entry_bar", 0) for t in all_trades])
    diffs = np.diff(entry_bars)
    avg_bars_between = float(np.mean(diffs)) if len(diffs) else 0

    # Signals per time bucket
    hours = [t.get("hour", 0) for t in all_trades]
    days = [t.get("dow", 0) for t in all_trades]
    sig_by_hour = Counter(hours)
    sig_by_dow = Counter(days)

    # Portfolio equity curve (1x leverage)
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
#  MASTER SCANNER CONFIG EXPORT
# ══════════════════════════════════════════════════════════════════════
def build_master_config(per_asset, ranking, cfg):
    """Generate scanner_master_config.json for live use."""
    master = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_indicator": cfg["base_indicator"],
        "assets": {},
    }
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        if rep.get("certification") not in ("PLATINUM", "GOLD", "SILVER"): continue
        fm = rep.get("final_metrics", {})
        sg = rep.get("score_grid", {})
        fc = rep.get("final_config", {})
        an = rep.get("analytics", {})

        # Best hours
        best_hours = []
        for h, m in an.get("hourly", {}).items():
            if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0:
                best_hours.append(h)

        # Best sessions
        best_sessions = [s for s, m in an.get("sessions", {}).items()
                        if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0]

        # Best days
        dow_map = {0: "MON", 1: "TUE", 2: "WED", 3: "THU", 4: "FRI", 5: "SAT", 6: "SUN"}
        best_days = [dow_map[d] for d, m in an.get("weekday", {}).items()
                     if isinstance(m.get("Exp_bps"), (int, float)) and m["Exp_bps"] > 0]

        # Max safe leverage
        lev = an.get("leverage", {})
        max_lev = 1
        for k, v in lev.items():
            if v.get("recommended"):
                max_lev = max(max_lev, v.get("leverage", 1))

        master["assets"][sym] = {
            "certification": rep["certification"],
            "score_optimal": sg.get("best", {}).get("level", 80),
            "score_short_threshold": rep.get("optimal_score_short", 20),
            "score_conservative": sg.get("conservative", {}).get("level"),
            "score_aggressive": sg.get("aggressive", {}).get("level"),
            "score_balanced": sg.get("balanced", {}).get("level"),
            "exit_config": fc,
            "best_hours": best_hours[:4],
            "best_sessions": best_sessions,
            "best_days": best_days,
            "max_leverage": max_lev,
            "historical_metrics": {
                "PF": fm.get("PF"), "WR": fm.get("WR"), "Exp_bps": fm.get("Exp_bps"),
                "Sharpe": fm.get("Sharpe"), "DD": fm.get("DD"), "N": fm.get("N"),
            },
            "confidence": min(100, int(fm.get("N", 0) * 4 + fm.get("WR", 0) * 0.5 +
                                      (fm.get("PF", 0) * 10 if isinstance(fm.get("PF"), (int, float)) else 0))),
        }
    return master

# ══════════════════════════════════════════════════════════════════════
#  REPORT GENERATION
# ══════════════════════════════════════════════════════════════════════
def save_reports(reports, per_asset, trade_ledgers, master_config, cfg):
    out = Path(cfg["reports"]["directory"])
    out.mkdir(parents=True, exist_ok=True)

    # JSON
    write_json(sanitize(reports), out / "global_summary.json")
    write_json(sanitize({"per_asset": per_asset}), out / "report_full.json")
    write_json(sanitize(master_config), out / cfg["reports"]["master_config_name"])

    # Ranking CSV
    if reports["ranking"]:
        pd.DataFrame(reports["ranking"]).to_csv(out / "ranking.csv", index=False)

    # Trade ledger
    rows = []
    for sym, ts in trade_ledgers.items():
        for t in ts: rows.append({**t, "symbol": sym})
    if rows:
        pd.DataFrame(rows).to_csv(out / "trade_ledger.csv", index=False)

    # Aggregated category reports
    _agg(out / "hourly_report.csv", per_asset, "hourly")
    _agg(out / "volume_report.csv", per_asset, "volume")
    _agg(out / "volatility_report.csv", per_asset, "volatility")
    _agg(out / "leverage_report.csv", per_asset, "leverage")
    _agg(out / "sessions_report.csv", per_asset, "sessions")
    _agg(out / "dow_report.csv", per_asset, "weekday")

    # BE/SL/TP/Trail/Score reports
    _key_report(out / "break_even_report.csv", per_asset, "be_grid", "best")
    _key_report(out / "trail_report.csv", per_asset, "trail_best")
    _key_report(out / "score_grid_report.csv", per_asset, "score_grid", "best")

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

    # Top configurations
    top_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        top_rows.append({
            "symbol": sym,
            "cert": rep.get("certification"),
            "score": rep.get("optimal_score_short"),
            "exit_config": json.dumps(rep.get("final_config", {})),
            **rep.get("final_metrics", {}),
        })
    if top_rows:
        pd.DataFrame(top_rows).to_csv(out / "top_configurations.csv", index=False)

    # Scanner configuration (human readable)
    sc_rows = []
    for sym, cfg_a in master_config.get("assets", {}).items():
        sc_rows.append({
            "symbol": sym,
            "cert": cfg_a["certification"],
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
            "confidence": cfg_a["confidence"],
        })
    if sc_rows:
        pd.DataFrame(sc_rows).to_csv(out / "scanner_configuration.csv", index=False)

    # Sensitivity report (from score grid results)
    sens_rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        sg = rep.get("score_grid", {})
        for level_data in sg.get("results", []) if "results" in sg else []:
            sens_rows.append({"symbol": sym, "level": level_data.get("level"),
                             **{k: v for k, v in level_data.items() if k != "level"}})
    if sens_rows:
        pd.DataFrame(sens_rows).to_csv(out / "sensitivity_report.csv", index=False)

    # SL/TP individual reports
    sl_rows, tp_rows = [], []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        fc = rep.get("final_config", {})
        fm = rep.get("final_metrics", {})
        sl_rows.append({"symbol": sym, "sl_mode": fc.get("sl_mode"),
                       "sl_val": fc.get("sl_val"), **fm})
        tp_rows.append({"symbol": sym, "tp_mode": fc.get("tp_mode"),
                       "tp_val": fc.get("tp_val"), **fm})
    if sl_rows: pd.DataFrame(sl_rows).to_csv(out / "stoploss_report.csv", index=False)
    if tp_rows: pd.DataFrame(tp_rows).to_csv(out / "takeprofit_report.csv", index=False)

    # Markdown summary
    md = ["# DAPS Ω Infinity Research Lab", "",
          f"Generated: {datetime.now(timezone.utc).isoformat()}", "",
          f"Assets analyzed: {len(per_asset)}", "",
          "## Top 20 Ranking", "",
          "| # | Symbol | Cert | PF | Exp | WR | N | DD | Score | Composite |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in reports["ranking"][:20]:
        md.append(f"| {r['rank']} | {r['symbol']} | {r['certification']} | "
                 f"{r['PF']:.2f} | {r['Exp_bps']:.1f} | {r['WR']:.1f}% | "
                 f"{r['N']} | {r['DD']:.2f}% | {r['optimal_score']} | {r['composite']:.3f} |")
    (out / "report.md").write_text("\n".join(md), encoding="utf-8")

    emit(f"Reports → {out}")

def _agg(path, per_asset, key):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        d = rep.get("analytics", {}).get(key)
        if not d: continue
        for k, v in d.items():
            if isinstance(v, dict):
                rows.append({"symbol": sym, "bucket": k, **v})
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
#  MASTER ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════
def run_infinity_lab(cfg, symbols_override=None):
    banner("DAPS Ω INFINITY — RESEARCH LAB")
    t0 = time.time()

    if symbols_override:
        symbols = symbols_override
    else:
        symbols = discover_universe(cfg)
        if not symbols:
            symbols = cfg["universe"]["fallback_symbols"]
            emit(f"Using fallback: {len(symbols)}")

    days = cfg["universe"]["primary_days"]
    min_bars = cfg["universe"]["min_bars_required"]
    emit(f"Loading {len(symbols)} assets · {days}d · min {min_bars} bars")
    data = load_universe(symbols, days, min_bars)
    if not data:
        emit("❌ No data")
        return None
    emit(f"✅ {len(data)} assets loaded")

    per_asset = {}; trade_ledgers = {}

    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx+1}/{len(data)}] {sym}")
        rep, trades = analyze_asset(sym, df, cfg)
        per_asset[sym] = rep
        trade_ledgers[sym] = trades

    banner("RANKING")
    ranking = build_ranking(per_asset)
    for r in ranking[:10]:
        emit(f"  #{r['rank']} {r['symbol']:8s} {r['certification']:8s} "
             f"PF={r['PF']:.2f} Exp={r['Exp_bps']:.1f} N={r['N']}")

    banner("SCANNER SIMULATION")
    scanner_sim = scanner_simulation(per_asset, trade_ledgers, cfg)
    emit(f"  Certified: {scanner_sim.get('n_certified', 0)} · "
         f"Total trades: {scanner_sim.get('n_total_trades', 0)}")
    emit(f"  Global PF: {scanner_sim.get('global_metrics', {}).get('PF', 0)}")

    banner("MASTER CONFIG EXPORT")
    master_config = build_master_config(per_asset, ranking, cfg)
    emit(f"  Exported {len(master_config.get('assets', {}))} certified assets")

    reports = {
        "meta": {"generated_at": datetime.now(timezone.utc).isoformat(),
                 "n_assets": len(per_asset), "days": days,
                 "runtime_sec": round(time.time() - t0, 1)},
        "ranking": ranking,
        "per_asset": per_asset,
        "scanner_simulation": scanner_sim,
        "master_config": master_config,
    }

    save_reports(reports, per_asset, trade_ledgers, master_config, cfg)
    banner("COMPLETE")
    emit(f"Total time: {time.time() - t0:.1f}s")
    return reports

# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print("DAPS Ω Infinity — self-test...")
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
    }
    score = compute_dog_score(df, cfg)
    assert score.shape[0] == n
    assert np.all(score >= 0) and np.all(score <= 100)
    assert np.all(np.isfinite(score))
    sig = emit_signals(score, 80, "short")
    trades = simulate(score, df, sig, cfg, cfg["base_indicator"]["reference_exit"])
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    print(f"  Trades: {len(trades)}")
    print("✅ PASSED")

# ══════════════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser(description="DAPS Ω Infinity Research Lab")
    p.add_argument("--config", default="daps_infinity_lab.yml")
    p.add_argument("--symbols", help="Override symbols (comma-sep)")
    p.add_argument("--days", type=int)
    p.add_argument("--test", action="store_true")
    args = p.parse_args()

    if args.test:
        self_test()
        return

    cfg = load_config(args.config) if Path(args.config).exists() else {}
    if args.days: cfg.setdefault("universe", {})["primary_days"] = args.days
    symbols = args.symbols.split(",") if args.symbols else None

    try:
        run_infinity_lab(cfg, symbols_override=symbols)
    except Exception as e:
        print(f"\n❌ FATAL: {e}")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()
