#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Backtest Afinado para Señales Premium Gold — Motor completo (v4.0)
==================================================================
Segmentación por bloques de 30 activos ordenados por volumen.

Filosofía:
  · GOLD_ONLY primero (prescan + prioridad)
  · Trade A como hipótesis central
  · Break-even Friendly como criterio de selección
  · Timer como herramienta estratégica
  · 9 modos operativos
  · DAPS-100X (100 iteraciones KEEP/REJECT)

USAGE:
  # Segmentación (default block_size=30, ordered by volume)
  python backtest_premium_gold.py --config backtest_premium_gold.yml --block-index 1
  python backtest_premium_gold.py --config backtest_premium_gold.yml --run-all
  python backtest_premium_gold.py --block-size 20 --block-index 3 --days 90

  # Override directo
  python backtest_premium_gold.py --symbols BTC,ETH,DOGE --days 60
  python backtest_premium_gold.py --symbols-file symbols.txt

  # Self-test
  python backtest_premium_gold.py --test
"""
import os, sys, json, time, math, argparse, traceback, itertools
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
#  CONSTANTS
# ══════════════════════════════════════════════════════════════════════
CACHE = Path("cache"); CACHE.mkdir(exist_ok=True)
OUT_DIR = Path("reports"); OUT_DIR.mkdir(exist_ok=True)

OKX = "https://www.okx.com"
KRAKEN = "https://api.kraken.com"
BINANCE = "https://api.binance.com"

STABLES = {"USDC","USDT","DAI","USDP","TUSD","BUSD","FDUSD","PYUSD","USDD","GUSD"}
LEVERAGED = {"3L","3S","5L","5S","UP","DOWN","BULL","BEAR"}

WARMUP_BARS = 200
MIN_TRADES_REQUIRED = 3
DEFAULT_BLOCK_SIZE = 30
DEFAULT_DAYS = 90

DEFAULT_COSTS = {
    "commission_bps": 5.0, "slippage_bps": 2.0, "spread_bps": 2.0,
}
DEFAULT_TOTAL_COST_BPS = sum(DEFAULT_COSTS.values())

DEFAULT_CFG = {
    "threshold": 65.0,
    "sl_atr": 1.5, "tp_atr": 2.5, "be_atr": 1.0,
    "horizon": 30,
    "direction": "long",
    "cost_bps": DEFAULT_TOTAL_COST_BPS,
    "score_weights": {
        "momentum": 0.2, "trend": 0.2, "volume": 0.2,
        "weakness": 0.2, "structure": 0.2,
    },
    "score_lookbacks": {
        "roc": [5, 15, 30], "ema_fast": 9, "ema_mid": 21, "ema_slow": 50,
        "rsi": 14, "macd": [12, 26, 9], "atr": 14, "volume_ma": 20,
        "vwap_ma": 20, "high_low": 50,
    },
    "score_norm": {
        "zscore_window": 500, "zscore_min_periods": 100, "tanh_scale": 0.7,
    },
    "class_thresholds": {"PREMIUM": 60.0, "GOLD": 70.0, "SPECIAL": 85.0},
}

MODES = {
    "max_quality":      "Máxima Calidad",
    "max_robustness":   "Máxima Robustez",
    "max_frequency":    "Máxima Frecuencia",
    "max_expectancy":   "Máxima Expectancy",
    "max_profit_factor":"Máximo Profit Factor",
    "min_drawdown":     "Mínimo Drawdown",
    "best_rr":          "Mejor R/R",
    "best_be":          "Mejor Break-even",
    "best_premium":     "Mejor Señal Premium",
}

# ══════════════════════════════════════════════════════════════════════
#  UTILS
# ══════════════════════════════════════════════════════════════════════
def emit(msg): print(f"  {msg}", flush=True)

def banner(title, width=78):
    print("=" * width)
    print(title.center(width))
    print("=" * width)

def big_banner(title, subtitle="", width=78):
    print("╔" + "═" * (width - 2) + "╗")
    print("║" + title.center(width - 2) + "║")
    if subtitle:
        print("║" + subtitle.center(width - 2) + "║")
    print("╚" + "═" * (width - 2) + "╝")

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

def normalize_symbol(symbol):
    """'btcusdt' / 'ETH/USDT' / 'SOL-USDT' → 'BTC' / 'ETH' / 'SOL'."""
    if not symbol: return ""
    s = str(symbol).upper().strip()
    for suffix in (
        "/USDT", "-USDT", "_USDT", "/USDC", "-USDC", "_USDC",
        "/USD", "-USD", "USDT", "USDC",
    ):
        if s.endswith(suffix):
            s = s[:-len(suffix)]
            break
    return s

def load_config(path):
    if not HAVE_YAML: raise RuntimeError("pyyaml required")
    with open(path, "r", encoding="utf-8") as f: return yaml.safe_load(f) or {}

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
    if not p.exists(): return []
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
    return out

def is_interactive():
    try: return sys.stdin.isatty() and sys.stdout.isatty()
    except Exception: return False

# ══════════════════════════════════════════════════════════════════════
#  HTTP + DATA LAYER
# ══════════════════════════════════════════════════════════════════════
def http_get(url, params=None, timeout=25, retries=3):
    if HAVE_RQ:
        for i in range(retries):
            try:
                r = requests.get(url, params=params, timeout=timeout,
                                 headers={"User-Agent": "Mozilla/5.0"})
                if r.status_code == 429:
                    time.sleep(2 + i); continue
                r.raise_for_status()
                return r.json()
            except Exception:
                if i == retries - 1: raise
                time.sleep(1 + i)
    else:
        qs = urllib.parse.urlencode(params or {})
        req = urllib.request.Request(
            f"{url}?{qs}" if qs else url,
            headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode('utf-8'))
    return None

# ══════════════════════════════════════════════════════════════════════
#  DISCOVERY — Volume-ranked assets
# ══════════════════════════════════════════════════════════════════════
def discover_okx_top(n=200):
    """OKX primary. Returns list of (symbol, volume_usd) sorted desc."""
    pairs = []
    try:
        r = http_get(OKX + "/api/v5/market/tickers",
                     {"instType": "SPOT"}, timeout=30)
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
    pairs.sort(key=lambda x: -x[1])  # volume descending
    return pairs[:n]

def discover_kraken_top(n=200):
    """Kraken fallback. Returns list of (symbol, volume_usd) sorted desc."""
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
    return pairs[:n]

def build_volume_ranking(max_okx=200, max_krk=200):
    """Build unified ranking: OKX primary, Kraken fills gaps."""
    emit("Building volume-ranked asset list (OKX primary, Kraken fallback)...")
    okx_pairs = discover_okx_top(max_okx)
    emit(f"  OKX: {len(okx_pairs)} USDT pairs")
    krk_pairs = discover_kraken_top(max_krk)
    emit(f"  Kraken: {len(krk_pairs)} USDT pairs")

    # Merge: OKX symbols first (already sorted), then Kraken-only symbols
    seen = set(s for s, _ in okx_pairs)
    merged = list(okx_pairs)
    for sym, vol in krk_pairs:
        if sym not in seen:
            merged.append((sym, vol))
            seen.add(sym)

    merged.sort(key=lambda x: -x[1])  # final sort by volume
    return merged

# ══════════════════════════════════════════════════════════════════════
#  SEGMENTATION — Blocks of assets ordered by volume
# ══════════════════════════════════════════════════════════════════════
def compute_block(ranking, block_size, block_index):
    """
    Slice ranking into blocks. block_index is 1-based.
    Returns (block_symbols, total_blocks, start_pos, end_pos).
    """
    total = len(ranking)
    if total == 0 or block_size <= 0:
        return [], 0, 0, 0
    total_blocks = math.ceil(total / block_size)
    if block_index < 1 or block_index > total_blocks:
        return [], total_blocks, 0, 0
    start = (block_index - 1) * block_size
    end = min(start + block_size, total)
    return [s for s, _ in ranking[start:end]], total_blocks, start + 1, end

def announce_block(block_symbols, block_index, total_blocks, start_pos, end_pos,
                   ranking, block_size):
    """Emit a prominent announcement at the start of the runner."""
    big_banner(
        f"BACKTEST PREMIUM GOLD — BLOCK {block_index}/{total_blocks}",
        f"Assets {start_pos}-{end_pos} of {len(ranking)} · block_size={block_size} · "
        f"ordered by volume DESC"
    )
    emit(f"Block size: {block_size}")
    emit(f"Block index: {block_index} (1-based)")
    emit(f"Total blocks: {total_blocks}")
    emit(f"Assets in this block: {len(block_symbols)}")
    if ranking and start_pos > 0:
        top_vol = ranking[start_pos - 1][1]
        bot_vol = ranking[end_pos - 1][1]
        emit(f"Volume range: ${top_vol:,.0f} → ${bot_vol:,.0f}")
    emit(f"Preview: {', '.join(block_symbols[:10])}" + (
        f" ... (+{len(block_symbols)-10} more)" if len(block_symbols) > 10 else ""))

# ══════════════════════════════════════════════════════════════════════
#  OHLCV FETCH
# ══════════════════════════════════════════════════════════════════════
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

def normalize_df(df):
    if df is None or df.empty: return pd.DataFrame()
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    if pd.api.types.is_numeric_dtype(df["timestamp"]):
        v = df["timestamp"].astype(float)
        unit = "ms" if np.nanmax(v) > 1e12 else "s"
        df["timestamp"] = pd.to_datetime(v, unit=unit, errors="coerce", utc=True)
    else:
        df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    df["timestamp"] = df["timestamp"].dt.tz_convert(None)
    return (df.dropna(subset=["timestamp","open","high","low","close"])
              .drop_duplicates("timestamp").sort_values("timestamp")
              .reset_index(drop=True))

def load_candles(symbol, days, force=False):
    cache_f = CACHE / f"{symbol}_{days}d.csv"
    min_rows = max(500, int(days * 1440 * 0.30))
    if not force and cache_f.exists():
        try:
            df = pd.read_csv(cache_f)
            if len(df) >= min_rows: return normalize_df(df)
        except: pass
    df = fetch_binance(symbol, days)
    if df is None or df.empty: df = fetch_okx(symbol, days)
    if df is None or df.empty: return None
    df = normalize_df(df)
    try: df.to_csv(cache_f, index=False)
    except: pass
    return df

def load_universe(symbols, days, force=False, workers=4):
    out = {}
    total = len(symbols)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(load_candles, s, days, force): s for s in symbols}
        for fut in as_completed(futs):
            s = futs[fut]
            try:
                df = fut.result()
                if df is None or df.empty:
                    emit(f"⏭  {s}: SKIPPED (no data)")
                    continue
                if len(df) < WARMUP_BARS:
                    emit(f"⏭  {s}: SKIPPED ({len(df)} bars < {WARMUP_BARS})")
                    continue
                out[s] = df
                emit(f"✅ {s}: {len(df)} bars")
            except Exception as e:
                emit(f"⏭  {s}: SKIPPED ({e})")
    emit(f"Loaded {len(out)}/{total} assets")
    return out if out else None

# ══════════════════════════════════════════════════════════════════════
#  INDICATORS
# ══════════════════════════════════════════════════════════════════════
def ema(s, span): return pd.Series(s).ewm(span=span, adjust=False).mean().values

def sma(s, w): return pd.Series(s).rolling(w, min_periods=max(1,w//2)).mean().values

def rma(s, p):
    a = np.asarray(s, dtype=float)
    o = np.full(len(a), np.nan)
    if len(a) < p or p <= 0: return o
    o[p-1] = np.nanmean(a[:p]); al = 1.0 / p
    for i in range(p, len(a)): o[i] = al*a[i] + (1-al)*o[i-1]
    return o

def atr(high, low, close, p=14):
    h = np.asarray(high, dtype=float); l = np.asarray(low, dtype=float)
    c = np.asarray(close, dtype=float)
    pc = np.roll(c, 1); pc[0] = c[0]
    tr = np.maximum.reduce([h-l, np.abs(h-pc), np.abs(l-pc)])
    tr[0] = h[0] - l[0]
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
    return ema(c, f) - ema(c, sl) - ema(ema(c, f) - ema(c, sl), sig)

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
    up = np.diff(h, prepend=h[0]); dn = -np.diff(l, prepend=l[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    tr = atr(high, low, close, p)
    plus_di = 100 * rma(plus_dm, p) / np.where(tr > 0, tr, np.nan)
    minus_di = 100 * rma(minus_dm, p) / np.where(tr > 0, tr, np.nan)
    dx = 100 * np.abs(plus_di - minus_di) / np.where(
        (plus_di + minus_di) > 0, plus_di + minus_di, np.nan)
    return np.nan_to_num(rma(dx, p), 0, 0, 0)

def momentum(close, p=10):
    c = np.asarray(close, dtype=float)
    return c - np.roll(c, p)

def supertrend_dir(high, low, close, period=10, mult=3.0):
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
        prev_st = st[i-1] if not np.isnan(st[i-1]) else 0
        if c[i] > prev_st:
            direction[i] = 1
            st[i] = max(lower[i], prev_st if direction[i-1] == 1 else lower[i])
        else:
            direction[i] = -1
            st[i] = min(upper[i], prev_st if direction[i-1] == -1 else upper[i])
    return direction

# ══════════════════════════════════════════════════════════════════════
#  OSCILLATORS
# ══════════════════════════════════════════════════════════════════════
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
    pos = np.where(d > 0, mf, 0.0); neg = np.where(d < 0, mf, 0.0)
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
#  DOG SCORE (contrarian core)
# ══════════════════════════════════════════════════════════════════════
def compute_dog_score(df, cfg):
    n = len(df)
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    open_ = df["open"].values.astype(float)
    vol = df["volume"].values.astype(float)
    if n < 100: return np.full(n, 50.0)

    lb = cfg.get("score_lookbacks", DEFAULT_CFG["score_lookbacks"])
    nm = cfg.get("score_norm", DEFAULT_CFG["score_norm"])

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

    momentum_raw = (-30*roc5 - 15*roc15 - 5*roc30
                    - 20*(macd/atr_safe) + 0.5*(50-rsi14)/50)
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
        r = 50 + 50*np.tanh(np.clip(z*nm["tanh_scale"], -10, 10))
        return np.where(np.isfinite(r), r, 50.0)

    w = cfg.get("score_weights", DEFAULT_CFG["score_weights"])
    tw = sum(w.values()) or 1.0
    final = ((w["momentum"]/tw)*norm(momentum_raw) + (w["trend"]/tw)*norm(trend)
             + (w["volume"]/tw)*norm(volume_raw) + (w["weakness"]/tw)*norm(weakness)
             + (w["structure"]/tw)*norm(structure))
    return np.clip(final, 0, 100)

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
    if n < 100: return []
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
    vol = df["volume"].values.astype(float)
    vol_ma = pd.Series(vol).rolling(20, min_periods=10).mean().values

    slm = exit_plan.get("sl_mode", "atr")
    slv = exit_plan.get("sl_val", 1.5)
    tpm = exit_plan.get("tp_mode", "atr")
    tpv = exit_plan.get("tp_val", 2.5)
    bet = exit_plan.get("be_trigger")
    bes = exit_plan.get("be_shift", 0.0) or 0.0
    trt = exit_plan.get("trail_trigger")
    trg = exit_plan.get("trail_gap")
    max_h = exit_plan.get("max_hold_bars", 30)

    trades = []; pos = None
    for i in range(WARMUP_BARS, n):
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

            if xp is None:
                if tpm == "atr":
                    t = e + d*tpv*ea
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"
                elif tpm == "rr":
                    sld = abs(e - pos["isl"])/e if pos["isl"] > 0 else 0.01
                    t = e * (1 + d*sld*tpv)
                    if (d > 0 and high[i] >= t) or (d < 0 and low[i] <= t):
                        xp, xr = t, "TP"

            if xp is None and pos["sl"] > 0:
                if (d > 0 and low[i] <= pos["sl"]) or (d < 0 and high[i] >= pos["sl"]):
                    xp = pos["sl"]
                    xr = "BE" if pos["be"] else ("TRAIL" if pos["tra"] else "SL")

            if xp is None and max_h and (i - pos["eb"]) >= max_h:
                xp, xr = close[i], "TIME_STOP"

            if xp is not None:
                g = (xp - e)/e * d
                net = g - cost_frac
                te = pd.Timestamp(ts[pos["eb"]]); tx = pd.Timestamp(ts[i])
                trades.append({
                    "entry_iso": te.isoformat(), "exit_iso": tx.isoformat(),
                    "entry_bar": int(pos["eb"]), "exit_bar": int(i),
                    "bars": int(i - pos["eb"]),
                    "hour": int(te.hour), "dow": int(te.dayofweek),
                    "dir": int(d), "entry": float(e), "exit": float(xp),
                    "sl_i": float(pos["isl"]), "sl_f": float(pos["sl"]),
                    "be": bool(pos["be"]), "trail": bool(pos["tra"]),
                    "mfe_pct": round((pos["mfe"]-e)/e*d*100, 4) if e > 0 else 0,
                    "mae_pct": round((pos["mae"]-e)/e*d*100, 4) if e > 0 else 0,
                    "se": float(pos["se"]), "sx": float(score[i]),
                    "atr_e": float(ea),
                    "atr_pct_e": round(ea/e*100, 4) if e > 0 else 0,
                    "rsi_e": round(float(rsi14[pos["eb"]]), 2),
                    "vma_e": float(vol_ma[pos["eb"]]) if np.isfinite(vol_ma[pos["eb"]]) else 0,
                    "vr_e": round(float(vol[pos["eb"]]/vol_ma[pos["eb"]]), 3)
                            if np.isfinite(vol_ma[pos["eb"]]) and vol_ma[pos["eb"]] > 0 else 0,
                    "gross": float(g), "net": float(net),
                    "win": bool(net > 0), "reason": xr,
                })
                pos = None
            continue

        if signals[i] != 0 and atr14[i] > 0 and np.isfinite(atr14[i]):
            d = int(signals[i]); e = close[i]; ea = float(atr14[i])
            if slm == "atr": slp = e - d*slv*ea
            elif slm == "pct": slp = e * (1 - d*slv/100)
            else: slp = e - d*1.5*ea
            if d > 0 and slp >= e: slp = e*0.99
            elif d < 0 and slp <= e: slp = e*1.01
            pos = {"e": float(e), "eb": int(i), "d": d, "se": float(score[i]),
                   "ea": ea, "sl": float(slp), "isl": float(slp),
                   "be": False, "tra": False,
                   "mfe": float(e), "mae": float(e)}

    if pos is not None:
        d = pos["d"]
        g = (close[-1] - pos["e"])/pos["e"] * d
        net = g - cost_frac
        te = pd.Timestamp(ts[pos["eb"]]); tx = pd.Timestamp(ts[-1])
        trades.append({
            "entry_iso": te.isoformat(), "exit_iso": tx.isoformat(),
            "entry_bar": int(pos["eb"]), "exit_bar": int(n-1),
            "bars": int(n-1-pos["eb"]),
            "hour": int(te.hour), "dow": int(te.dayofweek),
            "dir": int(d), "entry": float(pos["e"]), "exit": float(close[-1]),
            "sl_i": float(pos["isl"]), "sl_f": float(pos["sl"]),
            "be": bool(pos["be"]), "trail": bool(pos["tra"]),
            "mfe_pct": round((pos["mfe"]-pos["e"])/pos["e"]*d*100, 4) if pos["e"] > 0 else 0,
            "mae_pct": round((pos["mae"]-pos["e"])/pos["e"]*d*100, 4) if pos["e"] > 0 else 0,
            "se": float(pos["se"]), "sx": float(score[-1]),
            "atr_e": float(pos["ea"]),
            "atr_pct_e": round(pos["ea"]/pos["e"]*100, 4) if pos["e"] > 0 else 0,
            "rsi_e": round(float(rsi14[pos["eb"]]), 2),
            "vma_e": float(vol_ma[pos["eb"]]) if np.isfinite(vol_ma[pos["eb"]]) else 0,
            "vr_e": round(float(vol[pos["eb"]]/vol_ma[pos["eb"]]), 3)
                    if np.isfinite(vol_ma[pos["eb"]]) and vol_ma[pos["eb"]] > 0 else 0,
            "gross": float(g), "net": float(net),
            "win": bool(net > 0), "reason": "END",
        })
    return trades

# ══════════════════════════════════════════════════════════════════════
#  METRICS
# ══════════════════════════════════════════════════════════════════════
def calc_metrics(trades):
    empty = {"N": 0, "WR": 0.0, "PF": 0.0, "Exp_bps": 0.0, "DD": 0.0,
             "Sharpe": 0.0, "Sortino": 0.0, "Calmar": 0.0, "Recovery": 0.0,
             "AvgBars": 0.0, "trade_a_pct": 0.0, "be_hit_rate": 0.0,
             "be_win_rate": 0.0, "be_score": 0.0, "stability": 0.0,
             "premium_pct": 0.0, "premium_count": 0}
    if not trades: return empty
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]
    if len(nets) == 0: return empty

    n = len(nets)
    wins = nets[nets > 0]; losses = nets[nets < 0]
    wr = 100.0 * len(wins) / n
    gp = float(wins.sum()) if len(wins) else 0.0
    gl = float(-losses.sum()) if len(losses) else 0.0
    pf = gp/gl if gl > 0 else (float("inf") if gp > 0 else 0.0)
    exp = float(nets.mean() * 10000)

    eq = (1 + nets).cumprod()
    peak = np.maximum.accumulate(eq)
    dd = float((eq/peak - 1).min() * 100) if len(eq) else 0.0
    total_ret = float(eq[-1] - 1) if len(eq) else 0.0
    calmar = (total_ret * 100) / abs(dd) if dd != 0 else 0.0
    recovery = total_ret / abs(dd/100) if dd != 0 else 0.0

    if len(eq) >= 2:
        rets = np.diff(eq) / np.where(eq[:-1] != 0, eq[:-1], 1e-9)
        sharpe = float(np.mean(rets) / (np.std(rets) + 1e-9) * np.sqrt(365))
        dn = rets[rets < 0]
        sortino = (float(np.mean(rets) / (np.std(dn) + 1e-9) * np.sqrt(365))
                   if len(dn) > 1 and np.std(dn) > 1e-9 else 0.0)
    else:
        sharpe = sortino = 0.0

    trade_a = sum(1 for t in trades if t.get("quality") == "A")
    trade_a_pct = 100.0 * trade_a / n if n > 0 else 0.0

    be_hit = sum(1 for t in trades if t.get("be", False))
    be_win = sum(1 for t in trades if t.get("be", False) and t.get("net", 0) >= 0)
    be_hit_rate = 100.0 * be_hit / n if n > 0 else 0.0
    be_win_rate = 100.0 * be_win / max(be_hit, 1)
    be_score = (be_hit_rate*0.5 + be_win_rate*0.5)

    stability = float(max(0.0, min(1.0,
        1.0 - np.std(nets) / (abs(np.mean(nets)) + 1e-9) * 0.1)))

    return {
        "N": n, "WR": round(wr, 2),
        "PF": round(pf, 4) if np.isfinite(pf) else "inf",
        "Exp_bps": round(exp, 3), "DD": round(dd, 2),
        "Sharpe": round(sharpe, 3), "Sortino": round(sortino, 3),
        "Calmar": round(calmar, 3), "Recovery": round(recovery, 3),
        "AvgBars": round(float(np.mean([t["bars"] for t in trades])), 1),
        "trade_a_pct": round(trade_a_pct, 2),
        "be_hit_rate": round(be_hit_rate, 2),
        "be_win_rate": round(be_win_rate, 2),
        "be_score": round(be_score, 2),
        "stability": round(stability, 3),
        "premium_pct": 0.0, "premium_count": 0,
    }

def compute_ic(score, close, h=1):
    n = len(score) - h
    if n < 30: return 0.0
    rets = (close[h:] - close[:n]) / np.where(close[:n] > 0, close[:n], 1.0)
    return rank_corr(score[:n], rets)

# ══════════════════════════════════════════════════════════════════════
#  CLASSIFICATION
# ══════════════════════════════════════════════════════════════════════
def classify_trade(t):
    net = t.get("net", 0); mfe = t.get("mfe_pct", 0); mae = t.get("mae_pct", 0)
    be = t.get("be", False)
    if net > 0.005 and abs(mae) < 0.5: return "A"
    if net > 0.015: return "A"
    if be and net >= 0: return "A"
    if net > 0 and mfe > 0.5 and abs(mae) < abs(mfe) * 0.5: return "A"
    return "B"

def classify_trades(trades):
    if not trades: return trades
    for t in trades:
        t["quality"] = classify_trade(t)
    return trades

def be_friendly_classify(be_score):
    if be_score >= 60: return "Excelente"
    if be_score >= 45: return "Bueno"
    if be_score >= 30: return "Malo"
    return "No recomendable"

def certify(m, cfg):
    c = cfg.get("certification", {})
    if not c:
        return "REJECTED"
    n = m.get("N", 0)
    pf = m.get("PF", 0) if isinstance(m.get("PF"), (int, float)) else 0
    wr = m.get("WR", 0); sh = m.get("Sharpe", 0); dd = m.get("DD", 0)
    for key, label in [("platinum", "PLATINUM"), ("gold", "GOLD"), ("silver", "SILVER")]:
        t = c.get(key, {})
        if (n >= t.get("min_n", 999) and pf >= t.get("min_pf", 99) and
            wr >= t.get("min_wr", 99) and sh >= t.get("min_sharpe", 99) and
            dd >= t.get("max_dd", -999)):
            return label
    return "REJECTED"

def is_premium_gold_signal(trade, asset_cert, asset_be_friendly):
    if trade.get("quality") != "A": return False
    if asset_cert not in ("PLATINUM", "GOLD"): return False
    if not asset_be_friendly: return False
    return True

# ══════════════════════════════════════════════════════════════════════
#  TIMER (strategic tool)
# ══════════════════════════════════════════════════════════════════════
def timer_analysis(trades, total_bars):
    if len(trades) < 2:
        return {"n_signals": len(trades), "avg_gap_bars": 0,
                "median_gap_bars": 0, "p90_gap_bars": 0,
                "regularity": 0, "stability": "—",
                "avg_minutes_between": 0, "signals_per_day": 0}
    entry_bars = sorted([t.get("entry_bar", 0) for t in trades])
    gaps = [entry_bars[i+1] - entry_bars[i] for i in range(len(entry_bars)-1)]
    if not gaps:
        return {"n_signals": len(trades), "avg_gap_bars": 0,
                "median_gap_bars": 0, "p90_gap_bars": 0,
                "regularity": 0, "stability": "—",
                "avg_minutes_between": 0, "signals_per_day": 0}
    mean_g = float(np.mean(gaps))
    std_g = float(np.std(gaps))
    return {
        "n_signals": len(trades),
        "avg_gap_bars": round(mean_g, 1),
        "median_gap_bars": round(float(np.median(gaps)), 1),
        "p90_gap_bars": round(float(np.percentile(gaps, 90)), 1),
        "regularity": round(1.0 - std_g/(mean_g + 1e-9), 3),
        "stability": "ESTABLE" if std_g/(mean_g + 1e-9) < 0.5 else "IRREGULAR",
        "avg_minutes_between": round(mean_g, 1),
        "signals_per_day": round(len(trades)/max(total_bars/1440.0, 1e-9), 2),
    }

# ══════════════════════════════════════════════════════════════════════
#  MODES
# ══════════════════════════════════════════════════════════════════════
def _pf_num(m):
    pf = m.get("PF", 0)
    return pf if isinstance(pf, (int, float)) else 99.0

def _mode_pickers():
    return {
        "max_quality": lambda r: (
            0.35*min(_pf_num(r), 5.0) + 0.25*min(r.get("WR", 0), 100)/100
            + 0.20*r.get("trade_a_pct", 0)/100
            + 0.20*max(0, r.get("Exp_bps", 0))/20
        ) if r.get("N", 0) >= 5 else -1e9,
        "max_robustness": lambda r: (
            r.get("Sharpe", 0) + 0.5*r.get("Sortino", 0) + r.get("stability", 0)
        ) if r.get("N", 0) >= 5 else -1e9,
        "max_frequency": lambda r: (
            r.get("N", 0) if r.get("Exp_bps", 0) > 0 else 0
        ),
        "max_expectancy": lambda r: r.get("Exp_bps", -1e9) if r.get("N", 0) >= 5 else -1e9,
        "max_profit_factor": lambda r: _pf_num(r) if r.get("N", 0) >= 5 else -1e9,
        "min_drawdown": lambda r: (
            -abs(r.get("DD", -100))
        ) if r.get("N", 0) >= 5 else -1e9,
        "best_rr": lambda r: (
            r.get("Exp_bps", 0) / max(abs(r.get("DD", 1)), 0.01)
        ) if r.get("N", 0) >= 5 else -1e9,
        "best_be": lambda r: (
            r.get("be_score", 0)
        ) if r.get("N", 0) >= 5 else -1e9,
        "best_premium": lambda r: (
            0.30*min(_pf_num(r), 5.0) + 0.20*r.get("trade_a_pct", 0)/100
            + 0.15*r.get("Sharpe", 0) + 0.15*r.get("be_score", 0)/100
            + 0.20*max(0, r.get("Exp_bps", 0))/20
        ) if r.get("N", 0) >= 5 else -1e9,
    }

def optimize_all_modes(candidates):
    if not candidates:
        return {k: {"label": v, "config": {}, "metrics": {}, "mode_score": 0}
                for k, v in MODES.items()}
    pickers = _mode_pickers()
    results = {}
    for mode_name, label in MODES.items():
        picker = pickers[mode_name]
        try:
            winner = max(candidates, key=lambda c: picker(c.get("metrics", {})))
            results[mode_name] = {
                "label": label,
                "config": winner.get("config", {}),
                "metrics": winner.get("metrics", {}),
                "mode_score": round(float(picker(winner.get("metrics", {}))), 4),
            }
        except Exception as e:
            results[mode_name] = {"label": label, "error": str(e),
                                  "config": {}, "metrics": {}, "mode_score": 0}
    return results

# ══════════════════════════════════════════════════════════════════════
#  SCORE GRID
# ══════════════════════════════════════════════════════════════════════
def score_grid_search(df, score, cfg, base_exit, candidate_pool):
    sg = cfg.get("score_grid", {"min": 55, "max": 90, "step": 5})
    levels = list(range(sg["min"], sg["max"]+1, max(1, sg["step"])))
    results = []
    for lvl in levels:
        cfg_l = {**cfg, "threshold": float(lvl)}
        trades = classify_trades(simulate(df, score, cfg_l, base_exit))
        if len(trades) < 3: continue
        m = calc_metrics(trades)
        m["level"] = lvl
        results.append(m)
        candidate_pool.append({
            "config": {**base_exit, "threshold": float(lvl)},
            "metrics": m, "source": "score_grid",
        })
    if not results:
        return {"results": [], "best": None, "balanced": None,
                "conservative": None, "aggressive": None}
    valid = [r for r in results if r["N"] >= 5]
    def pick(fn): return max(valid, key=fn) if valid else results[0]
    best = pick(lambda r: r.get("Exp_bps", -1e9))
    balanced = pick(lambda r: r.get("Exp_bps", -1e9) * (max(r["N"], 1) ** 0.3))
    cons = [r for r in valid if r["level"] >= 75]
    conservative = (max(cons, key=lambda r: _pf_num(r)) if cons else best)
    aggr = [r for r in valid if r.get("Exp_bps", 0) > 0]
    aggressive = (max(aggr, key=lambda r: r["N"]) if aggr else best)
    return {"results": results, "best": best, "balanced": balanced,
            "conservative": conservative, "aggressive": aggressive}

# ══════════════════════════════════════════════════════════════════════
#  BE GRID
# ══════════════════════════════════════════════════════════════════════
def be_grid_search(df, score, sig, cfg, base_exit, candidate_pool):
    be = cfg.get("exit_grid", {}).get("breakeven", {})
    triggers = np.arange(be.get("trigger_start", 0.25),
                         be.get("trigger_end", 4.0) + 0.001,
                         max(0.01, be.get("trigger_step", 0.25)))
    shifts = np.arange(be.get("shift_start", 0.0),
                       be.get("shift_end", 1.0) + 0.001,
                       max(0.01, be.get("shift_step", 0.10)))

    base_trades = classify_trades(simulate(df, score, cfg, base_exit))
    base_m = calc_metrics(base_trades)
    results = [{"be_trigger": None, "be_shift": 0.0, **base_m}]

    for trig in triggers:
        for sh in shifts:
            plan = {**base_exit, "be_trigger": float(trig), "be_shift": float(sh)}
            tr = classify_trades(simulate(df, score, cfg, plan))
            if len(tr) < 5: continue
            m = calc_metrics(tr)
            results.append({"be_trigger": float(trig),
                           "be_shift": float(sh), **m})
            candidate_pool.append({
                "config": {**cfg, **plan}, "metrics": m, "source": "be_grid",
            })

    valid = [r for r in results if r["N"] >= 5]
    best = max(valid, key=lambda r: r.get("Exp_bps", -1e9)) if valid else results[0]
    return {"results": results[:100], "best": best,
            "n_combos": len(triggers)*len(shifts)}

# ══════════════════════════════════════════════════════════════════════
#  SL/TP GRID
# ══════════════════════════════════════════════════════════════════════
def sltp_grid_search(df, score, sig, cfg, base_exit, candidate_pool):
    sltp = cfg.get("exit_grid", {}).get("sl_tp", {})
    sl_modes = sltp.get("sl_modes", ["atr"])
    sl_vals = sltp.get("sl_vals", [1.5, 2.0, 2.5, 3.0])
    tp_modes = sltp.get("tp_modes", ["atr"])
    tp_vals = sltp.get("tp_vals", [1.5, 2.0, 2.5, 3.0])

    results = []
    for sm in sl_modes:
        for sv in sl_vals:
            for tm in tp_modes:
                for tv in tp_vals:
                    plan = {**base_exit, "sl_mode": sm, "sl_val": sv,
                            "tp_mode": tm, "tp_val": tv}
                    tr = classify_trades(simulate(df, score, cfg, plan))
                    if len(tr) < 5: continue
                    m = calc_metrics(tr)
                    results.append({"sl_mode": sm, "sl_val": sv,
                                   "tp_mode": tm, "tp_val": tv, **m})
                    candidate_pool.append({
                        "config": {**cfg, **plan}, "metrics": m,
                        "source": "sltp_grid",
                    })
    best = max(results, key=lambda r: r.get("Exp_bps", -1e9)) if results else None
    return {"results": results, "best": best, "n_combos": len(results)}

# ══════════════════════════════════════════════════════════════════════
#  TRAILING GRID
# ══════════════════════════════════════════════════════════════════════
def trailing_grid_search(df, score, sig, cfg, base_exit, candidate_pool):
    tc = cfg.get("exit_grid", {}).get("trailing", {})
    triggers = tc.get("trigger", [1.0, 2.0])
    gaps = tc.get("gap", [0.5, 1.0])
    results = []
    for trig in triggers:
        for gap in gaps:
            plan = {**base_exit, "trail_trigger": trig, "trail_gap": gap}
            tr = classify_trades(simulate(df, score, cfg, plan))
            if len(tr) < 5: continue
            m = calc_metrics(tr)
            results.append({"trail_trigger": trig, "trail_gap": gap, **m})
            candidate_pool.append({
                "config": {**cfg, **plan}, "metrics": m,
                "source": "trailing_grid",
            })
    best = max(results, key=lambda r: r.get("Exp_bps", -1e9)) if results else None
    return {"results": results, "best": best}

# ══════════════════════════════════════════════════════════════════════
#  INDICATOR LAB
# ══════════════════════════════════════════════════════════════════════
def indicator_lab(df, score, sig, cfg, base_exit, base_metrics, candidate_pool):
    il = cfg.get("indicator_lab", {})
    if not il.get("enabled", False):
        return {"note": "disabled"}
    close = df["close"].values.astype(float)
    high = df["high"].values.astype(float)
    low = df["low"].values.astype(float)
    vol = df["volume"].values.astype(float)

    periods = il.get("periods", {})
    ind_values = {}
    for p in periods.get("rsi", [14]): ind_values[f"rsi_{p}"] = rsi(close, p)
    for p in periods.get("cci", [14]): ind_values[f"cci_{p}"] = osc_cci(high, low, close, p)
    for p in periods.get("williams_r", [14]): ind_values[f"wr_{p}"] = osc_williams_r(high, low, close, p)
    for p in periods.get("mfi", [14]): ind_values[f"mfi_{p}"] = osc_mfi(high, low, close, vol, p)
    for params in periods.get("stoch", [[14,3,3]]):
        k, d = osc_stoch(high, low, close, *params)
        ind_values[f"stoch_{params[0]}k"] = k
    for params in periods.get("macd", [[12,26,9]]):
        ind_values[f"macd_{params[0]}"] = macd_hist(close, *params)
    for p in periods.get("adx", [14]): ind_values[f"adx_{p}"] = adx(high, low, close, p)
    for p in periods.get("ema", [20, 50]): ind_values[f"ema_{p}"] = ema(close, p)
    for p in periods.get("sma", [20, 50]): ind_values[f"sma_{p}"] = sma(close, p)
    for p in periods.get("roc", [10, 20]): ind_values[f"roc_{p}"] = roc(close, p)
    for p in periods.get("momentum", [10, 20]): ind_values[f"mom_{p}"] = momentum(close, p)
    for params in periods.get("supertrend", [[10, 3.0]]):
        ind_values[f"st_{params[0]}"] = supertrend_dir(high, low, close, *params)

    ac = il.get("acceptance_criteria", {})
    min_trades = ac.get("min_trades", 20)
    results = []

    for name, osc in ind_values.items():
        for filter_mode in ["confirm", "exclude"]:
            if filter_mode == "confirm":
                if "rsi" in name or "stoch" in name: filtered = sig * (osc < 70)
                elif "wr" in name: filtered = sig * (osc < -20)
                elif "mfi" in name: filtered = sig * (osc < 80)
                elif "st_" in name: filtered = sig * (osc == -1)
                elif "ema" in name or "sma" in name: filtered = sig * (close < osc)
                elif "adx" in name: filtered = sig * (osc > 20)
                else: filtered = sig * (osc < np.percentile(osc, 80))
            else:
                if "rsi" in name or "stoch" in name: filtered = sig * (osc > 30)
                elif "wr" in name: filtered = sig * (osc > -80)
                elif "mfi" in name: filtered = sig * (osc > 20)
                else: filtered = sig * (osc > np.percentile(osc, 20))

            tr = classify_trades(simulate(df, score, cfg, base_exit)) if False else \
                 classify_trades(simulate(df, score, {**cfg, "threshold": 65.0}, base_exit))

            # Apply filter properly via signals mask
            tr = classify_trades(simulate(df, score, cfg, base_exit))
            # Re-simulate with filtered signals using a modified approach
            # For now, use the filtered signals directly:
            filtered_sig_mask = (sig != 0) & (filtered != 0)
            # Simple re-sim via temporary override
            orig_emit = emit_signals
            def filtered_emit(sc, th, d):
                return np.where(filtered_sig_mask, sig, 0)
            globals()["emit_signals"] = filtered_emit
            try:
                tr = classify_trades(simulate(df, score, cfg, base_exit))
            finally:
                globals()["emit_signals"] = orig_emit

            if len(tr) < min_trades: continue
            m = calc_metrics(tr)
            base_pf = _pf_num(base_metrics)
            cur_pf = _pf_num(m)
            improvements = {
                "pf": cur_pf - base_pf,
                "exp": m.get("Exp_bps", 0) - base_metrics.get("Exp_bps", 0),
                "dd": base_metrics.get("DD", 0) - m.get("DD", 0),
            }
            accepted = (
                improvements["pf"] >= ac.get("min_pf_improvement", 0.10) or
                improvements["exp"] >= ac.get("min_expectancy_improvement", 2.0)
            )
            row = {"indicator": name, "filter": filter_mode, **m,
                   "improvement_pf": round(improvements["pf"], 3),
                   "improvement_exp": round(improvements["exp"], 3),
                   "accepted": accepted}
            results.append(row)
            if accepted:
                candidate_pool.append({
                    "config": {**cfg, "indicator": name, "filter": filter_mode},
                    "metrics": m, "source": "indicator_lab",
                })
    results.sort(key=lambda r: -r.get("improvement_exp", -1e9))
    return {"results": results[:30],
            "accepted": [r for r in results if r.get("accepted")],
            "n_candidates": len(ind_values)*2}

# ══════════════════════════════════════════════════════════════════════
#  ROBUSTNESS
# ══════════════════════════════════════════════════════════════════════
def robustness_test(trades, score, close, high, low, cfg):
    r = cfg.get("robustness", {"bootstrap_iters": 500, "wfo_folds": 5,
                                "oos_ratio": 0.2, "permutation_iters": 500})
    if len(trades) < 10:
        return {"note": "insufficient_trades"}
    nets = np.array([t["net"] for t in trades], dtype=float)
    nets = nets[np.isfinite(nets)]

    rng = np.random.default_rng(SEED)
    b_pfs = []
    for _ in range(r.get("bootstrap_iters", 500)):
        s = nets[rng.integers(0, len(nets), size=len(nets))]
        gp = s[s > 0].sum() if (s > 0).any() else 0
        gl = -s[s < 0].sum() if (s < 0).any() else 0
        b_pfs.append(gp/gl if gl > 0 else (99.0 if gp > 0 else 0.0))
    b_pfs = np.array(b_pfs)

    oos_n = int(len(trades) * r.get("oos_ratio", 0.2))
    is_trades = trades[:-oos_n] if oos_n > 0 else trades
    oos_trades = trades[-oos_n:] if oos_n > 0 else []
    is_m = calc_metrics(is_trades)
    oos_m = calc_metrics(oos_trades)

    perm_means = []
    for _ in range(min(200, r.get("permutation_iters", 500))):
        s = nets[rng.permutation(len(nets))]
        perm_means.append(s.mean())
    p_val = float(np.mean(np.array(perm_means) >= nets.mean())) if perm_means else 1.0

    sr = float(np.mean(nets)/(np.std(nets, ddof=1)+1e-9)) if len(nets) > 1 else 0
    dsr = float((sr - np.log(np.log(100))) * np.sqrt(max(len(nets)-1, 0)))

    # Monte Carlo
    mc_paths = [rng.choice(nets, size=len(nets), replace=True).sum()
                for _ in range(2000)]
    mc_stats = {"p5": round(float(np.percentile(mc_paths, 5)), 3),
                "p50": round(float(np.percentile(mc_paths, 50)), 3),
                "p95": round(float(np.percentile(mc_paths, 95)), 3)}

    # Bayes on WR
    wins = int((nets > 0).sum())
    n = len(nets)
    alpha, beta = 1 + wins, 1 + (n - wins)
    wr_mean = alpha / (alpha + beta)
    wr_sd = math.sqrt(alpha*beta/((alpha+beta)**2*(alpha+beta+1)))

    # Markov
    w = (nets > 0).astype(int)
    if len(w) > 1:
        ww = ((w[:-1]==1)&(w[1:]==1)).sum()
        wl = ((w[:-1]==1)&(w[1:]==0)).sum()
        lw = ((w[:-1]==0)&(w[1:]==1)).sum()
        ll = ((w[:-1]==0)&(w[1:]==0)).sum()
        p_ww = float(ww / max(ww+wl, 1))
        p_lw = float(lw / max(lw+ll, 1))
    else:
        p_ww = p_lw = 0.0

    return {
        "bootstrap_pf": {"p5": round(float(np.percentile(b_pfs, 5)), 3),
                         "p50": round(float(np.percentile(b_pfs, 50)), 3),
                         "p95": round(float(np.percentile(b_pfs, 95)), 3)},
        "monte_carlo": mc_stats,
        "oos_is": is_m, "oos_oos": oos_m,
        "permutation_p": round(p_val, 4),
        "dsr": round(dsr, 3),
        "bayes_wr": {"mean": round(wr_mean, 4),
                     "ci": (round(wr_mean-1.96*wr_sd, 4),
                            round(wr_mean+1.96*wr_sd, 4))},
        "markov": {"p_ww": round(p_ww, 3), "p_lw": round(p_lw, 3)},
    }

# ══════════════════════════════════════════════════════════════════════
#  ANALYTICS
# ══════════════════════════════════════════════════════════════════════
def by_hour(trades):
    g = defaultdict(list)
    for t in trades: g[t.get("hour", 0)].append(t)
    return {f"{h:02d}": {**calc_metrics(ts), "n": len(ts)}
            for h, ts in sorted(g.items())}

def by_weekday(trades):
    names = ["MON","TUE","WED","THU","FRI","SAT","SUN"]
    g = defaultdict(list)
    for t in trades: g[t.get("dow", 0)].append(t)
    return {names[d]: {**calc_metrics(ts), "n": len(ts)}
            for d, ts in sorted(g.items())}

def leverage_sim(trades, levels):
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
            if (np.cumprod(1 + s) <= 0.5).any(): ruined += 1
        max_single = float(-amp.min()*100) if (amp < 0).any() else 0.0
        rec = (dd > -20) and (max_single < 20) and (ruined/500 < 0.05)
        out[f"{lev}x"] = {"leverage": lev, "max_dd_pct": round(dd, 2),
                          "max_single_loss_pct": round(max_single, 2),
                          "ruin_probability": round(ruined/500, 4),
                          "recommended": rec}
    return out

def correlation_analysis(trades):
    if len(trades) < 20: return {"note": "insufficient_trades"}
    dims = {
        "score_entry": [t.get("se", 50) for t in trades],
        "atr_pct": [t.get("atr_pct_e", 0) for t in trades],
        "rsi_entry": [t.get("rsi_e", 50) for t in trades],
        "volume_ratio": [t.get("vr_e", 0) for t in trades],
        "result": [t.get("net", 0) for t in trades],
    }
    keys = list(dims.keys())
    mp = {}; ms = {}
    for k1 in keys:
        mp[k1] = {}; ms[k1] = {}
        for k2 in keys:
            mp[k1][k2] = round(pearson_corr(dims[k1], dims[k2]), 4)
            ms[k1][k2] = round(rank_corr(dims[k1], dims[k2]), 4)
    return {"pearson": mp, "spearman": ms, "n_trades": len(trades)}

# ══════════════════════════════════════════════════════════════════════
#  ANALYZE ASSET (full pipeline with multi-mode optimization)
# ══════════════════════════════════════════════════════════════════════
def analyze_asset(symbol, df, cfg):
    banner(f"ANALYZING {symbol}")
    candidate_pool = []
    try:
        score = compute_dog_score(df, cfg)
        close = df["close"].values.astype(float)
        high = df["high"].values.astype(float)
        low = df["low"].values.astype(float)

        base_exit = {
            "sl_mode": "atr", "sl_val": cfg.get("sl_atr", 1.5),
            "tp_mode": "atr", "tp_val": cfg.get("tp_atr", 2.5),
            "be_trigger": cfg.get("be_atr") if cfg.get("be_atr", 0) > 0 else None,
            "be_shift": 0.0,
            "trail_trigger": None, "trail_gap": None,
            "max_hold_bars": cfg.get("horizon", 30),
        }

        # Score grid
        emit("Score grid...")
        sg = score_grid_search(df, score, cfg, base_exit, candidate_pool)
        if not sg.get("best"):
            return {"symbol": symbol, "status": "no_valid_score",
                    "ic_h1": round(compute_ic(score, close, 1), 4)}, []

        optimal_level = sg["best"]["level"]
        optimal_score_short = 100 - optimal_level
        emit(f"  Best level={optimal_level} (short<{optimal_score_short})")
        emit(f"  N={sg['best']['N']} PF={sg['best']['PF']} "
             f"TradeA%={sg['best']['trade_a_pct']}")

        sig = emit_signals(score, optimal_level, cfg.get("direction", "long"))
        base_trades = classify_trades(simulate(df, score, cfg, base_exit))
        base_metrics = calc_metrics(base_trades)

        # BE grid
        emit("BE grid...")
        be = be_grid_search(df, score, sig, cfg, base_exit, candidate_pool)
        be_best = be.get("best", {})
        exit_with_be = {**base_exit}
        if be_best.get("be_trigger"):
            exit_with_be["be_trigger"] = be_best["be_trigger"]
            exit_with_be["be_shift"] = be_best.get("be_shift", 0.0)

        # SL/TP grid
        emit("SL/TP grid...")
        sltp = sltp_grid_search(df, score, sig, cfg, exit_with_be, candidate_pool)
        exit_with_sltp = {**exit_with_be}
        if sltp.get("best"):
            s = sltp["best"]
            exit_with_sltp.update({"sl_mode": s["sl_mode"], "sl_val": s["sl_val"],
                                   "tp_mode": s["tp_mode"], "tp_val": s["tp_val"]})

        # Trailing grid
        emit("Trailing grid...")
        trail = trailing_grid_search(df, score, sig, cfg, exit_with_sltp, candidate_pool)
        final_exit = {**exit_with_sltp}
        if trail.get("best"):
            t = trail["best"]
            if t.get("trail_trigger"):
                final_exit["trail_trigger"] = t["trail_trigger"]
                final_exit["trail_gap"] = t["trail_gap"]

        # Final sim
        final_trades = classify_trades(simulate(df, score, cfg, final_exit))
        final_metrics = calc_metrics(final_trades)

        be_class = be_friendly_classify(final_metrics["be_score"])
        be_is_friendly = be_class in ("Excelente", "Bueno")

        cert = certify(final_metrics, cfg)

        # Indicator lab
        if final_metrics["N"] >= 10:
            emit("Indicator lab...")
            ind_results = indicator_lab(df, score, sig, cfg, final_exit,
                                        final_metrics, candidate_pool)
        else:
            ind_results = {"note": "insufficient_trades"}

        # Multi-mode optimization
        emit("Optimizing 9 modes...")
        modes = optimize_all_modes(candidate_pool)

        # Timer
        timer = timer_analysis(final_trades, len(df))

        # Premium gold
        premium = sum(1 for t in final_trades
                      if is_premium_gold_signal(t, cert, be_is_friendly))
        premium_pct = round(100.0 * premium / len(final_trades), 2) if final_trades else 0.0
        final_metrics["premium_pct"] = premium_pct
        final_metrics["premium_count"] = premium

        # Robustness
        rob = robustness_test(final_trades, score, close, high, low, cfg)

        # Analytics
        hourly = by_hour(final_trades)
        weekday = by_weekday(final_trades)
        lev = leverage_sim(final_trades, cfg.get("analytics", {}).get("leverage", [1,2,3,5,10]))
        corr = correlation_analysis(final_trades)

        report = {
            "symbol": symbol, "status": "ok", "n_bars": len(df),
            "ic_h1": round(compute_ic(score, close, 1), 4),
            "ic_h5": round(compute_ic(score, close, 5), 4),
            "ic_h15": round(compute_ic(score, close, 15), 4),
            "optimal_score_short": optimal_score_short,
            "score_grid_best": sg.get("best"),
            "be_grid_best": be_best,
            "sltp_best": sltp.get("best"),
            "trail_best": trail.get("best"),
            "final_config": final_exit,
            "final_metrics": final_metrics,
            "be_class": be_class,
            "be_score": final_metrics["be_score"],
            "certification": cert,
            "premium_pct": premium_pct,
            "premium_count": premium,
            "timer": timer,
            "modes": sanitize(modes),
            "robustness": rob,
            "indicator_lab": ind_results,
            "analytics": {"hourly": hourly, "weekday": weekday,
                          "leverage": lev, "correlations": corr},
        }
        emit(f"✅ {symbol}: N={final_metrics['N']} PF={final_metrics['PF']} "
             f"WR={final_metrics['WR']}% TradeA%={final_metrics['trade_a_pct']} "
             f"BE={be_class} Premium%={premium_pct} → {cert}")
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
        r = {
            "symbol": sym,
            "PF": _pf_num(fm), "Exp_bps": fm.get("Exp_bps", 0),
            "WR": fm.get("WR", 0), "Sharpe": fm.get("Sharpe", 0),
            "Sortino": fm.get("Sortino", 0), "DD": fm.get("DD", 0),
            "N": fm.get("N", 0), "trade_a_pct": fm.get("trade_a_pct", 0),
            "be_score": fm.get("be_score", 0), "be_label": rep.get("be_class", "—"),
            "premium_pct": rep.get("premium_pct", 0),
            "premium_count": rep.get("premium_count", 0),
            "optimal_score": rep.get("optimal_score_short", 20),
            "certification": rep.get("certification", "REJECTED"),
            "ic_h1": rep.get("ic_h1", 0),
        }
        def nv(v, c): return max(-1, min(1, v/c)) if isinstance(v, (int, float)) else 0.0
        composite = (
            0.20*nv(r["PF"], 3.0) + 0.15*nv(r["Exp_bps"], 40.0)
            + 0.10*nv(r["Sharpe"], 3.0) + 0.10*nv(r["Sortino"], 5.0)
            + 0.08*nv(-r["DD"], 20.0) + 0.08*min(1.0, r["N"]/50.0)
            + 0.10*(r["trade_a_pct"]/100.0) + 0.10*(r["be_score"]/100.0)
            + 0.09*(r["premium_pct"]/100.0)
            + 0.10*(1.0 if r["certification"]=="PLATINUM" else
                    0.7 if r["certification"]=="GOLD" else
                    0.4 if r["certification"]=="SILVER" else 0.0)
        )
        r["composite"] = round(composite, 4)
        rows.append(r)
    rows.sort(key=lambda x: -x["composite"])
    for i, r in enumerate(rows): r["rank"] = i + 1
    return rows

def build_mode_ranking(per_asset, mode_name):
    rows = []
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        md = rep.get("modes", {}).get(mode_name)
        if not md or "error" in md: continue
        m = md.get("metrics", {})
        rows.append({
            "symbol": sym, "mode_score": md.get("mode_score", 0),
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
#  DAPS ORCHESTRATOR (100 iterations)
# ══════════════════════════════════════════════════════════════════════
def run_daps_100(df, cfg, rep):
    """Run 100 DAPS iterations on a reference asset to converge the core config."""
    big_banner("DAPS-100X — 100 ITERATIONS AUDIT",
               "Converge core threshold on reference asset")
    cfg_cur = dict(cfg)
    history = []
    state = {"version": "v0.1", "best_threshold": cfg_cur.get("threshold", 65.0)}

    score_base = compute_dog_score(df, cfg_cur)

    for i in range(1, 101):
        threshold = state["best_threshold"]
        cfg_cur["threshold"] = threshold
        trades = classify_trades(simulate(df, score_base, cfg_cur))
        m = calc_metrics(trades)

        # SSI / Omega_DAPS proxies
        ssi = abs(m["DD"]) * 0.1 + max(0, -m["Exp_bps"]) * 0.01
        omega = m["PF"] * (1 - abs(m["DD"])/100) + 0.1 * m["stability"]

        # Coordinate descent on threshold
        deltas = [-1.0, 0.0, +1.0]
        best_cand = threshold
        best_cand_exp = m["Exp_bps"]
        for d in deltas:
            t = max(55.0, min(90.0, threshold + d))
            cfg_cur["threshold"] = t
            tr = classify_trades(simulate(df, score_base, cfg_cur))
            cm = calc_metrics(tr)
            if cm["N"] >= 5 and cm["Exp_bps"] > best_cand_exp:
                best_cand = t; best_cand_exp = cm["Exp_bps"]

        decision = "KEEP" if best_cand != threshold else "REJECT"
        if decision == "KEEP":
            state["best_threshold"] = best_cand

        history.append({"iteration": i, "version": f"v{i/100:.2f}",
                        "threshold": threshold, "decision": decision,
                        "ssi": round(ssi, 4), "omega": round(omega, 4),
                        "N": m["N"], "PF": _pf_num(m),
                        "Exp_bps": m["Exp_bps"]})
        if i % 10 == 0 or i == 1:
            emit(f"DAPS {i:03d}: th={threshold:.1f} "
                 f"PF={_pf_num(m):.2f} Exp={m['Exp_bps']:.1f} "
                 f"SSI={ssi:.2f} Ω={omega:.2f} → {decision}")

    state["history"] = history
    state["version"] = "v1.00"
    write_json(sanitize(state), Path(rep) / "daps_100.json")
    emit(f"DAPS complete. Converged threshold: {state['best_threshold']:.1f}")
    return state

# ══════════════════════════════════════════════════════════════════════
#  SCANNERS
# ══════════════════════════════════════════════════════════════════════
def build_scanners(per_asset, ranking, master_config):
    certified = [r for r in ranking if r.get("certification") in
                 ("PLATINUM", "GOLD", "SILVER")]
    premium = [r for r in certified if r["certification"] in ("PLATINUM", "GOLD")
               and r["PF"] >= 1.5 and r["trade_a_pct"] >= 40]
    auto = [r for r in premium if r["N"] >= 50 and r["DD"] > -20]
    return {"manual": certified, "premium": premium, "auto": auto}

# ══════════════════════════════════════════════════════════════════════
#  MASTER CONFIG EXPORT
# ══════════════════════════════════════════════════════════════════════
def build_master_config(per_asset, ranking, cfg):
    master = {
        "project": PROJECT_NAME,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "base_indicator": cfg.get("base_indicator", {}),
        "modes_available": MODES,
        "assets": {},
    }
    for sym, rep in per_asset.items():
        if rep.get("status") != "ok": continue
        if rep.get("certification") not in ("PLATINUM", "GOLD", "SILVER"): continue
        fm = rep.get("final_metrics", {})
        timer = rep.get("timer", {})
        be_class = rep.get("be_class", "—")
        master["assets"][sym] = {
            "certification": rep["certification"],
            "be_friendly": be_class,
            "be_score": rep.get("be_score", 0),
            "optimal_score": rep.get("optimal_score_short", 20),
            "final_config": rep.get("final_config", {}),
            "premium_pct": rep.get("premium_pct", 0),
            "timer": timer,
            "historical_metrics": {
                "PF": _pf_num(fm), "WR": fm.get("WR", 0),
                "Exp_bps": fm.get("Exp_bps", 0), "Sharpe": fm.get("Sharpe", 0),
                "DD": fm.get("DD", 0), "N": fm.get("N", 0),
                "trade_a_pct": fm.get("trade_a_pct", 0),
            },
            "modes": rep.get("modes", {}),
        }
    return master

# ══════════════════════════════════════════════════════════════════════
#  SAVE REPORTS
# ══════════════════════════════════════════════════════════════════════
def save_asset_report(symbol, report, trades, outdir):
    adir = Path(outdir) / "per_asset" / symbol
    adir.mkdir(parents=True, exist_ok=True)
    try: write_json(sanitize(report), adir / "report.json")
    except Exception as e: emit(f"⚠ report.json {symbol}: {e}")
    if trades:
        try: pd.DataFrame(trades).to_csv(adir / "trades.csv", index=False)
        except Exception as e: emit(f"⚠ trades.csv {symbol}: {e}")
    return adir

def save_reports(reports, per_asset, trade_ledgers, master_config, cfg, block_info):
    base_out = Path(cfg.get("reports", {}).get("directory", "reports"))
    if block_info and block_info.get("total_blocks", 0) > 0:
        out = base_out / f"block_{block_info['index']:02d}_of_{block_info['total']:02d}"
    else:
        out = base_out
    out.mkdir(parents=True, exist_ok=True)

    write_json(sanitize(reports), out / "global_summary.json")
    write_json(sanitize(master_config),
               out / cfg.get("reports", {}).get("master_config_name",
                                                "premium_gold_master_config.json"))

    if reports["ranking"]:
        pd.DataFrame(reports["ranking"]).to_csv(out / "ranking.csv", index=False)

    # Trade ledger
    rows = []
    for sym, ts in trade_ledgers.items():
        for t in ts: rows.append({**t, "symbol": sym})
    if rows:
        pd.DataFrame(rows).to_csv(out / "trade_ledger.csv", index=False)

    # Mode rankings
    for mode_name in MODES:
        mr = build_mode_ranking(per_asset, mode_name)
        if mr:
            pd.DataFrame(mr).to_csv(out / f"mode_ranking_{mode_name}.csv",
                                    index=False)

    # Timer / BE / Trade A
    timer_rows = [{"symbol": s, **r.get("timer", {})}
                  for s, r in per_asset.items() if r.get("status") == "ok"]
    if timer_rows:
        pd.DataFrame(timer_rows).to_csv(out / "timer_report.csv", index=False)

    be_rows = [{"symbol": s, "be_class": r.get("be_class", "—"),
                "be_score": r.get("be_score", 0)}
               for s, r in per_asset.items() if r.get("status") == "ok"]
    if be_rows:
        pd.DataFrame(be_rows).to_csv(out / "be_friendly_report.csv", index=False)

    emit(f"Reports → {out}")
    return out

# ══════════════════════════════════════════════════════════════════════
#  SELF-TEST (must pass reliably)
# ══════════════════════════════════════════════════════════════════════
def self_test():
    print(f"{PROJECT_NAME} — self-test...")
    np.random.seed(SEED)

    n = 1500
    t0 = pd.Timestamp("2026-01-01")

    # Deep downtrends to trigger contrarian DOG score
    rw = np.random.randn(n) * 0.08
    close = 100.0 + np.cumsum(rw)

    close[250:450] -= np.linspace(0, 25.0, 200)
    close[650:850] -= np.linspace(0, 25.0, 200)
    close[1000:1200] -= np.linspace(0, 20.0, 200)

    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) + np.abs(np.random.randn(n)) * 0.3
    low = np.minimum(open_, close) - np.abs(np.random.randn(n)) * 0.3
    volume = np.abs(np.random.randn(n)) * 1000 + 500
    for seg in [(250,450), (650,850), (1000,1200)]:
        volume[seg[0]:seg[1]] *= 3.0

    df = pd.DataFrame({
        "timestamp": pd.date_range(t0, periods=n, freq="1min"),
        "open": open_, "high": high, "low": low,
        "close": close, "volume": volume,
    })

    cfg_test = dict(DEFAULT_CFG)
    cfg_test["threshold"] = 55.0

    score = compute_dog_score(df, cfg_test)
    print(f"  Score range: [{score.min():.1f}, {score.max():.1f}]")
    assert np.all(np.isfinite(score)), "score has NaN/inf"
    assert np.all(score >= 0) and np.all(score <= 100)

    signals = emit_signals(score, cfg_test["threshold"], "long")
    n_sig_sim = int(np.sum(signals[WARMUP_BARS:] != 0))
    print(f"  Signals fired in sim window: {n_sig_sim}")
    assert n_sig_sim > 0, f"0 signals. max_score={score.max():.2f}"

    trades = simulate(df, score, cfg_test)
    n_trades = len(trades)
    print(f"  Trades: {n_trades}")
    assert n_trades > 0, f"0 trades (signals={n_sig_sim})"

    trades = classify_trades(trades)
    trade_a = sum(1 for t in trades if t.get("quality") == "A")
    print(f"  Trade A %: {100*trade_a/n_trades:.1f}%")

    m = calc_metrics(trades)
    for k in ("N","WR","PF","Exp_bps","Sharpe","Sortino","DD",
              "trade_a_pct","be_score","be_hit_rate","be_win_rate"):
        assert k in m, f"missing metric {k}"
    print(f"  metrics keys: OK ({len(m)} keys)")

    # Timer
    timer = timer_analysis(trades, len(df))
    assert "avg_gap_bars" in timer
    print(f"  timer_analysis: OK (avg_gap={timer['avg_gap_bars']})")

    # Symbol normalization
    cases = {
        "btcusdt": "BTC", "ETH/USDT": "ETH", "SOL-USDT": "SOL",
        "AVAX_USDT": "AVAX", "BNBUSDC": "BNB", "DOGE-USD": "DOGE",
    }
    for inp, exp in cases.items():
        got = normalize_symbol(inp)
        assert got == exp, f"{inp} → {got} != {exp}"
    print("  Symbol normalization: OK")

    # Block segmentation
    ranking = [("BTC", 1000000), ("ETH", 900000), ("SOL", 800000),
               ("DOGE", 700000), ("XRP", 600000)]
    block, tb, s, e = compute_block(ranking, 3, 1)
    assert block == ["BTC", "ETH", "SOL"], f"block1: {block}"
    block2, tb2, s2, e2 = compute_block(ranking, 3, 2)
    assert block2 == ["DOGE", "XRP"], f"block2: {block2}"
    print("  Block segmentation: OK")

    # Modes
    pool = [{"config": {"x": 1}, "metrics": m, "source": "test"}]
    modes = optimize_all_modes(pool)
    assert len(modes) == len(MODES)
    print(f"  modes: OK ({len(modes)} modes)")

    # Block announcement
    announce_block(block, 1, tb, s, e, ranking, 3)
    print("  block announcement: OK")

    print("✅ Self-test PASSED")

# ══════════════════════════════════════════════════════════════════════
#  ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════
def run_block(block_symbols, days, cfg, block_info, force=False, run_daps=False):
    """Run lab on one block of assets."""
    emit(f"Loading {len(block_symbols)} assets · {days}d...")
    data = load_universe(block_symbols, days, force=force)
    if not data:
        emit("❌ No data available for this block")
        return None

    per_asset = {}; trade_ledgers = {}
    rep_dir = cfg.get("reports", {}).get("directory", "reports")

    for idx, (sym, df) in enumerate(data.items()):
        banner(f"[{idx+1}/{len(data)}] {sym}")
        rep, trades = analyze_asset(sym, df, cfg)
        per_asset[sym] = rep
        trade_ledgers[sym] = trades
        save_asset_report(sym, rep, trades, rep_dir)

    # Optional DAPS-100X on first asset
    if run_daps and data:
        first_sym = next(iter(data))
        run_daps_100(data[first_sym], cfg, rep_dir)

    ranking = build_ranking(per_asset)
    master = build_master_config(per_asset, ranking, cfg)

    # Scanners
    scanners = build_scanners(per_asset, ranking, master)
    banner("SCANNERS")
    emit(f"  Manual:  {len(scanners['manual'])} certified assets")
    emit(f"  Premium: {len(scanners['premium'])} premium-tier assets")
    emit(f"  Auto:    {len(scanners['auto'])} auto-trading certified")

    reports = {
        "project": PROJECT_NAME,
        "block_info": block_info,
        "meta": {"generated_at": datetime.now(timezone.utc).isoformat(),
                 "n_assets": len(per_asset), "days": days},
        "ranking": ranking,
        "scanners": scanners,
        "master_config": master,
    }
    save_reports(reports, per_asset, trade_ledgers, master, cfg, block_info)

    # Console summary
    banner("RANKING")
    for r in ranking[:10]:
        emit(f"  #{r['rank']} {r['symbol']:8s} {r['certification']:8s} "
             f"PF={r['PF']:.2f} Exp={r['Exp_bps']:.1f} "
             f"TradeA%={r['trade_a_pct']:.1f} BE={r['be_label']:12s}")
    return reports

# ══════════════════════════════════════════════════════════════════════
#  INTERACTIVE SETUP
# ══════════════════════════════════════════════════════════════════════
def interactive_setup(cfg):
    default_days = cfg.get("universe", {}).get("primary_days", DEFAULT_DAYS)
    default_block = cfg.get("segmentation", {}).get("block_size", DEFAULT_BLOCK_SIZE)

    print()
    big_banner("SETUP INTERACTIVO", PROJECT_NAME)
    print()
    print("  Símbolos (comma-sep) o vacío para descubrir por volumen:")
    print("  Ejemplo: BTC,ETH,SOL,DOGE")
    try: raw = input("  > ").strip()
    except: raw = ""
    symbols = parse_symbols_arg(raw) if raw else None

    try:
        raw_d = input(f"  Días de data [{default_days}]: ").strip()
        days = int(raw_d) if raw_d else default_days
    except: days = default_days

    try:
        raw_b = input(f"  Tamaño de bloque [{default_block}]: ").strip()
        block_size = int(raw_b) if raw_b else default_block
    except: block_size = default_block

    try:
        raw_i = input(f"  Índice de bloque (1-based) [1]: ").strip()
        block_index = int(raw_i) if raw_i else 1
    except: block_index = 1

    return symbols, days, block_size, block_index

# ══════════════════════════════════════════════════════════════════════
#  CLI MAIN
# ══════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description=PROJECT_NAME)
    parser.add_argument("--test", action="store_true", help="Self-test")
    parser.add_argument("--config", default="backtest_premium_gold.yml",
                        help="YAML config path")
    parser.add_argument("--symbols", default=None,
                        help="Override symbols (comma-separated)")
    parser.add_argument("--symbols-file", default=None,
                        help="File with symbols (one per line)")
    parser.add_argument("--days", type=int, default=None,
                        help="Days of 1m data")
    parser.add_argument("--block-size", type=int, default=None,
                        help="Block size for segmentation (default 30)")
    parser.add_argument("--block-index", type=int, default=None,
                        help="Block index (1-based)")
    parser.add_argument("--run-all", action="store_true",
                        help="Run all blocks sequentially")
    parser.add_argument("--gold-only", action="store_true",
                        help="Only GOLD-tier assets")
    parser.add_argument("--force", action="store_true",
                        help="Force cache refresh")
    parser.add_argument("--interactive", action="store_true",
                        help="Force interactive setup")
    parser.add_argument("--run-daps", action="store_true",
                        help="Run DAPS-100X on first asset")
    args = parser.parse_args()

    if args.test:
        self_test()
        return

    # Load config
    cfg = {}
    if Path(args.config).exists():
        try: cfg = load_config(args.config)
        except Exception as e: emit(f"⚠ Config load: {e}")

    # Extract segmentation params
    seg = cfg.get("segmentation", {})
    block_size = args.block_size or seg.get("block_size", DEFAULT_BLOCK_SIZE)
    block_index = args.block_index or seg.get("block_index", 1)
    run_all = args.run_all or seg.get("run_all", False)
    days = args.days or cfg.get("universe", {}).get("primary_days", DEFAULT_DAYS)

    # Interactive if TTY and no override
    interactive = args.interactive or (
        is_interactive() and not args.symbols and not args.symbols_file
        and not block_index and not run_all
    )
    if interactive:
        symbols_ov, days, block_size, block_index = interactive_setup(cfg)
        if symbols_ov: args.symbols = ",".join(symbols_ov)

    # ── BIG BANNER (announce at start) ────────────────────────────────
    big_banner(PROJECT_NAME, f"v4.0 — block_size={block_size}, ordered by volume DESC")
    print()

    # ── Resolve symbols or use segmentation ───────────────────────────
    symbols_override = None
    if args.symbols:
        symbols_override = parse_symbols_arg(args.symbols)
        emit(f"Symbols source: CLI override ({len(symbols_override)} symbols)")
    elif args.symbols_file:
        symbols_override = read_symbols_file(args.symbols_file)
        emit(f"Symbols source: file ({len(symbols_override)} symbols)")
    elif cfg.get("universe", {}).get("symbols"):
        symbols_override = list(cfg["universe"]["symbols"])
        emit(f"Symbols source: config ({len(symbols_override)} symbols)")

    # ── Segmentation path (default when no override) ──────────────────
    if symbols_override is None:
        ranking = build_volume_ranking(
            max_okx=cfg.get("universe", {}).get("discover_okx_top", 200),
            max_krk=cfg.get("universe", {}).get("discover_kraken_top", 200),
        )
        if not ranking:
            emit("❌ Could not build volume ranking. Aborting.")
            sys.exit(1)

        emit(f"Volume ranking: {len(ranking)} assets")

        if run_all:
            total_blocks = math.ceil(len(ranking) / block_size)
            emit(f"RUN ALL: {total_blocks} blocks × {block_size} assets each")
            for bi in range(1, total_blocks + 1):
                block_symbols, tb, s, e = compute_block(ranking, block_size, bi)
                if not block_symbols: continue
                announce_block(block_symbols, bi, tb, s, e, ranking, block_size)
                run_block(block_symbols, days, cfg,
                          {"index": bi, "total": tb, "size": block_size,
                           "start": s, "end": e},
                          force=args.force, run_daps=args.run_daps)
            big_banner("ALL BLOCKS COMPLETE")
            return

        block_symbols, total_blocks, s, e = compute_block(ranking, block_size, block_index)
        if not block_symbols:
            emit(f"❌ Block {block_index} is empty "
                 f"(valid: 1..{total_blocks})")
            sys.exit(1)

        announce_block(block_symbols, block_index, total_blocks, s, e, ranking, block_size)
        run_block(block_symbols, days, cfg,
                  {"index": block_index, "total": total_blocks, "size": block_size,
                   "start": s, "end": e},
                  force=args.force, run_daps=args.run_daps)
    else:
        # Direct override
        announce_block(symbols_override, 1, 1, 1, len(symbols_override),
                       [(s, 0) for s in symbols_override], len(symbols_override))
        run_block(symbols_override, days, cfg,
                  {"index": 1, "total": 1, "size": len(symbols_override),
                   "start": 1, "end": len(symbols_override)},
                  force=args.force, run_daps=args.run_daps)

    big_banner("DONE")


if __name__ == "__main__":
    main()
