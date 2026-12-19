#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
daps_golden_doge_15_streamlit.py
================================
Streamlit dashboard · Golden Doge Indicator Scanner · 15 assets

Fixes included:
- Removes pandas Styler.background_gradient dependency (matplotlib no longer required)
- Guards every optional dependency and every scanner call
- Normalizes ranking rows so missing keys do not crash the app
- Keeps the full original navigation and dashboard structure
- Degrades gracefully when Plotly or streamlit-autorefresh are missing

Usage:
    streamlit run daps_golden_doge_15_streamlit.py

Requires (same dir):
    daps_golden_doge_scanner.py

Optional:
    pip install plotly streamlit-autorefresh
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Mapping, MutableMapping, Sequence, Tuple

import numpy as np
import pandas as pd
import streamlit as st

# ─── optional deps ────────────────────────────────────────────────────────────
try:
    import plotly.express as px
    import plotly.graph_objects as go

    HAVE_PLOTLY = True
except Exception:
    HAVE_PLOTLY = False
    px = None  # type: ignore
    go = None  # type: ignore

try:
    from streamlit_autorefresh import st_autorefresh

    HAVE_AUTOREFRESH = True
except Exception:
    HAVE_AUTOREFRESH = False
    st_autorefresh = None  # type: ignore

# ─── scanner engine (import, no duplication) ──────────────────────────────────
try:
    from daps_golden_doge_scanner import (
        DAPS_ASSETS,
        MIN_BARS_DOG,
        WARMUP_BARS,
        analyze_duel_daps,
        compute_dog_score,
        compute_eta,
        fetch_recent,
        format_eta,
        rank_daps_candidates,
        _session_of,
    )

    SCANNER_READY = True
    SCANNER_ERR = None
except Exception as exc:
    SCANNER_READY = False
    SCANNER_ERR = str(exc)
    DAPS_ASSETS = {}  # type: ignore[assignment]
    MIN_BARS_DOG = 0  # type: ignore[assignment]
    WARMUP_BARS = 0  # type: ignore[assignment]
    analyze_duel_daps = None  # type: ignore[assignment]
    compute_dog_score = None  # type: ignore[assignment]
    compute_eta = None  # type: ignore[assignment]
    fetch_recent = None  # type: ignore[assignment]
    format_eta = None  # type: ignore[assignment]
    rank_daps_candidates = None  # type: ignore[assignment]
    _session_of = None  # type: ignore[assignment]

# ─── helpers ──────────────────────────────────────────────────────────────────
def _safe_get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    try:
        return obj[key]  # type: ignore[index]
    except Exception:
        return getattr(obj, key, default)


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        if value is None:
            return default
        if isinstance(value, bool):
            return float(value)
        return float(value)
    except Exception:
        return default


def _as_int(value: Any, default: int = 0) -> int:
    try:
        if value is None:
            return default
        return int(float(value))
    except Exception:
        return default


def _as_str(value: Any, default: str = "") -> str:
    if value is None:
        return default
    try:
        return str(value)
    except Exception:
        return default


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    return bool(value)


def _fmt_num(value: Any, digits: int = 2, default: str = "—") -> str:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return f"{float(value):.{digits}f}"
    except Exception:
        return default


def _fmt_pct(value: Any, digits: int = 1, default: str = "—") -> str:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return f"{float(value):.{digits}f}%"
    except Exception:
        return default


def _fmt_signed(value: Any, digits: int = 1, default: str = "—") -> str:
    try:
        if value is None or (isinstance(value, float) and np.isnan(value)):
            return default
        return f"{float(value):+.{digits}f}"
    except Exception:
        return default


def _fmt_price(value: Any, default: str = "—") -> str:
    try:
        if value is None:
            return default
        value = float(value)
        if value >= 1000:
            return f"{value:,.2f}"
        if value >= 1:
            return f"{value:.4f}"
        return f"{value:.8f}"
    except Exception:
        return default


def _fmt_list(values: Any, default: str = "ANY") -> str:
    if not values:
        return default
    try:
        return ",".join(str(v) for v in values)
    except Exception:
        return default


def _clean_rows(rows: Iterable[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    cleaned: List[Dict[str, Any]] = []
    for i, r in enumerate(rows, start=1):
        asset = _as_str(_safe_get(r, "asset", _safe_get(r, "symbol", f"ASSET_{i}")), f"ASSET_{i}")
        cert = _as_str(_safe_get(r, "cert", _safe_get(r, "certificate", "SIN_CONFIG")), "SIN_CONFIG")
        state = _as_str(_safe_get(r, "state", "SIN_CONFIG"), "SIN_CONFIG")
        score = _as_float(_safe_get(r, "score", _safe_get(r, "dog_score", 0.0)))
        target = _as_float(_safe_get(r, "target", _safe_get(r, "thr", 0.0)))
        distance = _as_float(_safe_get(r, "distance", _safe_get(r, "dist", 0.0)))
        eta = _safe_get(r, "eta", None)
        eta_str = _as_str(_safe_get(r, "eta_str", format_eta(eta) if callable(format_eta) and eta is not None else "—"), "—")
        opportunity = _as_float(_safe_get(r, "opportunity", _safe_get(r, "opp", 0.0)))
        probability = _as_float(_safe_get(r, "probability", _safe_get(r, "prob", 0.0)))
        hist_pf = _as_float(_safe_get(r, "hist_pf", _safe_get(r, "pf", 0.0)))
        hist_wr = _as_float(_safe_get(r, "hist_wr", _safe_get(r, "wr", 0.0)))
        hist_exp = _as_float(_safe_get(r, "hist_exp", _safe_get(r, "exp", 0.0)))
        sess_ok = _as_bool(_safe_get(r, "sess_ok", False))
        day_ok = _as_bool(_safe_get(r, "day_ok", False))
        price = _as_float(_safe_get(r, "price", 0.0))
        atr = _as_float(_safe_get(r, "atr", 0.0))
        rank = _as_int(_safe_get(r, "rank", i))
        reasons = _safe_get(r, "reasons", [])
        cleaned.append(
            {
                "rank": rank,
                "asset": asset,
                "cert": cert,
                "state": state,
                "score": score,
                "target": target,
                "distance": distance,
                "eta": eta,
                "eta_str": eta_str,
                "opportunity": opportunity,
                "probability": probability,
                "hist_pf": hist_pf,
                "hist_wr": hist_wr,
                "hist_exp": hist_exp,
                "sess_ok": sess_ok,
                "day_ok": day_ok,
                "price": price,
                "atr": atr,
                "reasons": reasons if isinstance(reasons, list) else [str(reasons)],
                "raw": dict(r),
            }
        )
    return cleaned


def _state_emoji(state: str) -> str:
    return {
        "LISTO": "⚡",
        "PREPARANDO": "🟡",
        "ESPERANDO": "⚪",
        "GATE": "🚫",
        "RECHAZADO": "❌",
        "SIN_CONFIG": "❓",
    }.get(state, "·")


def _cert_emoji(cert: str) -> str:
    return {
        "GOLD": "🥇",
        "SILVER": "🥈",
        "REJECTED": "⛔",
    }.get(cert, "·")


def _safe_plotly(fig: Any, *, use_container_width: bool = True) -> None:
    if HAVE_PLOTLY and fig is not None:
        st.plotly_chart(fig, use_container_width=use_container_width)
    else:
        st.info("📉 Gráfico omitido: instala `plotly` para ver visualizaciones interactivas.")


def _normalize_ranked(ranking: Any) -> List[Dict[str, Any]]:
    if ranking is None:
        return []
    if isinstance(ranking, list):
        items = ranking
    else:
        try:
            items = list(ranking)
        except Exception:
            return []
    normalized = _clean_rows([r for r in items if isinstance(r, Mapping)])
    for i, r in enumerate(normalized, start=1):
        r["rank"] = i
    return normalized


def _load_scanner_data(symbols_tuple: Tuple[str, ...], bars: int) -> Tuple[Dict[str, pd.DataFrame], List[Tuple[str, str]]]:
    data: Dict[str, pd.DataFrame] = {}
    failures: List[Tuple[str, str]] = []

    if not callable(fetch_recent):
        return data, [(s, "fetch_recent_not_available") for s in symbols_tuple]

    for s in symbols_tuple:
        try:
            df = fetch_recent(s, bars)
            if df is None or len(df) < max(1, _as_int(WARMUP_BARS, 1)):
                failures.append((s, "insufficient_data"))
                continue
            if not isinstance(df, pd.DataFrame):
                try:
                    df = pd.DataFrame(df)
                except Exception:
                    failures.append((s, "invalid_dataframe"))
                    continue
            data[s] = df
        except Exception as exc:
            failures.append((s, f"{type(exc).__name__}: {exc}"))
    return data, failures


@st.cache_data(ttl=180, show_spinner=False)
def _cached_load(symbols_tuple: Tuple[str, ...], bars: int) -> Tuple[Dict[str, pd.DataFrame], List[Tuple[str, str]]]:
    return _load_scanner_data(symbols_tuple, bars)


@st.cache_data(ttl=180, show_spinner=False)
def _cached_rank(symbols_tuple: Tuple[str, ...], bars: int) -> Tuple[List[Dict[str, Any]], List[Tuple[str, str]], Dict[str, pd.DataFrame]]:
    data, failures = _cached_load(symbols_tuple, bars)
    if not data or not callable(rank_daps_candidates):
        return [], failures, data
    try:
        ranking = rank_daps_candidates(data)
        return _normalize_ranked(ranking), failures, data
    except Exception as exc:
        failures = failures + [("__ranking__", f"{type(exc).__name__}: {exc}")]
        return [], failures, data


def _df_view_from_ranking(ranking: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    rows = []
    for r in ranking:
        rows.append(
            {
                "Rank": _as_int(_safe_get(r, "rank", 0)),
                "Symbol": _as_str(_safe_get(r, "asset", "")),
                "Cert": _as_str(_safe_get(r, "cert", "SIN_CONFIG")),
                "State": _as_str(_safe_get(r, "state", "SIN_CONFIG")),
                "Score": _as_float(_safe_get(r, "score", 0.0)),
                "Target": _as_float(_safe_get(r, "target", 0.0)),
                "Dist": _as_float(_safe_get(r, "distance", 0.0)),
                "ETA": _as_str(_safe_get(r, "eta_str", "—")),
                "Opp": _as_float(_safe_get(r, "opportunity", 0.0)),
                "Prob %": _as_float(_safe_get(r, "probability", 0.0)),
                "PF": _as_float(_safe_get(r, "hist_pf", 0.0)),
                "WR %": _as_float(_safe_get(r, "hist_wr", 0.0)),
                "Exp bps": _as_float(_safe_get(r, "hist_exp", 0.0)),
                "Sess": "✓" if _as_bool(_safe_get(r, "sess_ok", False)) else "·",
                "Day": "✓" if _as_bool(_safe_get(r, "day_ok", False)) else "·",
                "Price": _as_float(_safe_get(r, "price", 0.0)),
            }
        )
    return pd.DataFrame(rows)


def _top_metrics(ranking: Sequence[Mapping[str, Any]]) -> Tuple[int, int, int, int, int]:
    total = len(ranking)
    listo = sum(1 for r in ranking if _as_str(_safe_get(r, "state", "")) == "LISTO")
    preparando = sum(1 for r in ranking if _as_str(_safe_get(r, "state", "")) == "PREPARANDO")
    gold = sum(1 for r in ranking if _as_str(_safe_get(r, "cert", "")) == "GOLD")
    silver = sum(1 for r in ranking if _as_str(_safe_get(r, "cert", "")) == "SILVER")
    return total, listo, preparando, gold, silver


def _session_distribution() -> Dict[str, int]:
    counts = {"EU": 0, "USA": 0, "ASIA": 0}
    if isinstance(DAPS_ASSETS, Mapping):
        for cfg in DAPS_ASSETS.values():
            sess = _safe_get(cfg, "sess", [])
            for s in sess if isinstance(sess, (list, tuple, set)) else []:
                if s in counts:
                    counts[s] += 1
    return counts


def _build_config_df() -> pd.DataFrame:
    rows = []
    if isinstance(DAPS_ASSETS, Mapping):
        items = sorted(DAPS_ASSETS.items(), key=lambda x: _as_float(_safe_get(x[1], "conf", 0)), reverse=True)
        for sym, c in items:
            rows.append(
                {
                    "Symbol": sym,
                    "Cert": _as_str(_safe_get(c, "cert", "N/A")),
                    "PF": _as_float(_safe_get(c, "pf", 0.0)),
                    "WR %": _as_float(_safe_get(c, "wr", 0.0)),
                    "Exp bps": _as_float(_safe_get(c, "exp", 0.0)),
                    "DD %": _as_float(_safe_get(c, "dd", 0.0)),
                    "N": _as_int(_safe_get(c, "n", 0)),
                    "Lev": _as_int(_safe_get(c, "lev", 0)),
                    "Conf": _as_int(_safe_get(c, "conf", 0)),
                    "Sess": _fmt_list(_safe_get(c, "sess", []), "ANY"),
                    "Days": _fmt_list(_safe_get(c, "days", []), "ANY"),
                    "SL": f"{_safe_get(c, 'sl_m', '—')} {_safe_get(c, 'sl_v', '—')}" if _safe_get(c, "sl_m", None) else "—",
                    "TP": f"{_safe_get(c, 'tp_m', '—')} {_safe_get(c, 'tp_v', '—')}" if _safe_get(c, "tp_m", None) else "—",
                    "BE": f"{_safe_get(c, 'be_t', 'none')}/{_safe_get(c, 'be_s', 0)}" if _safe_get(c, "be_t", None) else "none",
                    "Thr": _as_float(_safe_get(c, "thr", 0.0)),
                }
            )
    return pd.DataFrame(rows)


def _header() -> None:
    st.markdown(
        """
        <style>
            .main-title {
                font-size: 2.2rem;
                font-weight: 800;
                margin-bottom: 0;
                background: linear-gradient(90deg,#FFD700 0%,#FFA500 40%,#FF6347 100%);
                -webkit-background-clip: text;
                -webkit-text-fill-color: transparent;
            }
            .main-sub {
                color: #888;
                margin-top: -8px;
                font-size: 0.9rem;
            }
            .block-gap {
                height: 12px;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )

    n_assets = len(DAPS_ASSETS) if isinstance(DAPS_ASSETS, Mapping) else 0
    st.markdown('<div class="main-title">🐕 GOLDEN DOGE · DAPS Ω SCANNER</div>', unsafe_allow_html=True)
    st.markdown(
        f'<div class="main-sub">{n_assets} assets · DOG Indicator (frozen) · DOGE = GOLD · DAPS Ω Infinity</div>',
        unsafe_allow_html=True,
    )
    st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)


def _sidebar() -> Tuple[int, List[str], List[str], str]:
    with st.sidebar:
        st.markdown("### ⚙️ Configuración")
        st.caption(f"🐕 Golden Doge Scanner · **{len(DAPS_ASSETS) if isinstance(DAPS_ASSETS, Mapping) else 0} assets**")

        bars = st.slider("Bars (velas 1m)", 500, 2000, 800, 50, help="Cantidad de velas a descargar por activo")

        cert_filter = st.multiselect(
            "Certificación",
            ["GOLD", "SILVER", "REJECTED"],
            default=["GOLD", "SILVER"],
        )

        state_filter = st.multiselect(
            "Estado",
            ["LISTO", "PREPARANDO", "ESPERANDO", "GATE", "RECHAZADO", "SIN_CONFIG"],
            default=["LISTO", "PREPARANDO", "ESPERANDO", "GATE"],
        )

        st.markdown("---")

        if HAVE_AUTOREFRESH:
            auto_on = st.checkbox("🔄 Auto-refresh", value=False)
            refresh_s = st.slider("Intervalo (s)", 30, 600, 120, 30, disabled=not auto_on)
            if auto_on and callable(st_autorefresh):
                st_autorefresh(interval=refresh_s * 1000, key="daps_ar")
        else:
            st.caption("⚠️ Instala `streamlit-autorefresh` para auto-refresh")

        if st.button("🔄 Recargar ahora", use_container_width=True):
            st.cache_data.clear()
            st.rerun()

        st.markdown("---")
        st.markdown("### 📊 Navegación")
        page = st.radio(
            "Vista",
            ["🏆 Ranking", "🎯 Deep Dive", "⚔️ Duelo", "📋 Config", "📈 Analytics"],
            label_visibility="collapsed",
        )

        st.markdown("---")
        st.caption(f"UTC: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M')}")
        if not HAVE_PLOTLY:
            st.caption("⚠️ Instala `plotly` para gráficos")
        return bars, cert_filter, state_filter, page


def _render_ranking_page(filtered: Sequence[Mapping[str, Any]], ranking: Sequence[Mapping[str, Any]], data: Dict[str, pd.DataFrame]) -> None:
    st.markdown("### 🏆 Ranking por Calidad de Oportunidad")

    if not filtered:
        st.warning("Sin activos que coincidan con los filtros.")
        return

    df_view = _df_view_from_ranking(filtered)

    st.dataframe(
        df_view,
        use_container_width=True,
        hide_index=True,
        height=580,
        column_config={
            "Rank": st.column_config.NumberColumn("Rank", format="%d"),
            "Score": st.column_config.NumberColumn("Score", format="%.1f"),
            "Target": st.column_config.NumberColumn("Target", format="%.0f"),
            "Dist": st.column_config.NumberColumn("Dist", format="%+.1f"),
            "Opp": st.column_config.NumberColumn("Opp", format="%.1f"),
            "Prob %": st.column_config.NumberColumn("Prob %", format="%.0f"),
            "PF": st.column_config.NumberColumn("PF", format="%.2f"),
            "WR %": st.column_config.NumberColumn("WR %", format="%.1f"),
            "Exp bps": st.column_config.NumberColumn("Exp bps", format="%+.1f"),
            "Price": st.column_config.NumberColumn("Price", format="%.8f"),
        },
    )

    listos = [r for r in filtered if _as_str(_safe_get(r, "state", "")) == "LISTO"]
    if listos:
        st.markdown("---")
        st.markdown("#### ⚡ Señales activas · listas para operar")
        for r in listos:
            cfg = DAPS_ASSETS.get(_as_str(_safe_get(r, "asset", "")), {}) if isinstance(DAPS_ASSETS, Mapping) else {}
            with st.container():
                a, b, c, d = st.columns([2, 1, 1, 3])
                a.markdown(f"**{_safe_get(r, 'asset', '—')}** · `{_safe_get(r, 'cert', '—')}`")
                b.metric("Score", _fmt_num(_safe_get(r, "score", 0.0), 1), delta=f"dist {_fmt_signed(_safe_get(r, 'distance', 0.0), 1)}", delta_color="inverse")
                c.metric("Prob", _fmt_pct(_safe_get(r, "probability", 0.0), 0))
                sl_val = _as_float(_safe_get(cfg, "sl_v", 2.5), 2.5)
                price = _as_float(_safe_get(r, "price", 0.0), 0.0)
                atr = _as_float(_safe_get(r, "atr", 0.0), 0.0)
                sl_price = price * (1 + sl_val * atr / price) if price > 0 else 0
                d.markdown(
                    f"Entry **${_fmt_price(price)}** · SL **${_fmt_price(sl_price)}** · lev ≤ **{_safe_get(cfg, 'lev', 1)}x**"
                )

    if HAVE_PLOTLY and not df_view.empty:
        st.markdown("---")
        st.markdown("#### 📊 Distribución de oportunidad")
        left, right = st.columns(2)
        with left:
            fig = px.scatter(
                df_view,
                x="Dist",
                y="Opp",
                color="Cert",
                size="Prob %",
                hover_data=["Symbol", "State", "ETA"],
                title="Oportunidad vs Distancia al trigger",
                color_discrete_map={"GOLD": "#FFD700", "SILVER": "#C0C0C0", "REJECTED": "#666"},
            )
            fig.add_vline(x=0, line_dash="dash", line_color="red", annotation_text="Trigger")
            fig.update_layout(height=400)
            _safe_plotly(fig)
        with right:
            fig2 = go.Figure(
                go.Bar(
                    x=df_view["Symbol"],
                    y=df_view["Opp"],
                    marker_color=[
                        "#FFD700" if c == "GOLD" else "#C0C0C0" if c == "SILVER" else "#444"
                        for c in df_view["Cert"]
                    ],
                    text=df_view["ETA"],
                    textposition="outside",
                )
            )
            fig2.update_layout(title="Oportunidad por activo (con ETA)", xaxis_tickangle=-45, height=400)
            _safe_plotly(fig2)


def _render_deep_dive_page(ranking: Sequence[Mapping[str, Any]], data: Dict[str, pd.DataFrame]) -> None:
    st.markdown("### 🎯 Análisis por activo")

    syms_avail = [str(_safe_get(r, "asset", "")) for r in ranking if _safe_get(r, "asset", "")]
    if not syms_avail:
        st.warning("Sin activos disponibles.")
        return

    selected = st.selectbox("Seleccionar activo", syms_avail)
    r = next((x for x in ranking if _as_str(_safe_get(x, "asset", "")) == selected), None)
    cfg = DAPS_ASSETS.get(selected, {}) if isinstance(DAPS_ASSETS, Mapping) else {}

    if not r:
        st.warning("No se encontró el activo seleccionado en el ranking.")
        return

    a, b, c, d = st.columns(4)
    a.metric("Score actual", _fmt_num(_safe_get(r, "score", 0.0), 2), delta=f"dist {_fmt_signed(_safe_get(r, 'distance', 0.0), 2)}", delta_color="inverse")
    b.metric("Target", f"{_fmt_num(_safe_get(r, 'target', 0.0), 0)}")
    c.metric("ETA", _safe_get(r, "eta_str", "—"))
    d.metric("Probabilidad", _fmt_pct(_safe_get(r, "probability", 0.0), 0))

    st.markdown("---")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 📋 Configuración certificada")
        st.markdown(
            f"""
- **Certificación**: `{_safe_get(cfg, 'cert', 'N/A')}`
- **PF histórico**: `{_fmt_num(_safe_get(cfg, 'pf', 0), 3)}`
- **WR histórico**: `{_fmt_pct(_safe_get(cfg, 'wr', 0), 1)}`
- **Exp histórico**: `{_fmt_signed(_safe_get(cfg, 'exp', 0), 2)} bps`
- **Drawdown**: `{_fmt_signed(_safe_get(cfg, 'dd', 0), 2)}%`
- **N trades (90d)**: `{_as_int(_safe_get(cfg, 'n', 0))}`
- **Leverage máx**: `{_as_int(_safe_get(cfg, 'lev', 0))}x`
- **Confianza**: `{_as_int(_safe_get(cfg, 'conf', 0))}/100`
- **Sesiones**: `{_fmt_list(_safe_get(cfg, 'sess', []))}`
- **Días**: `{_fmt_list(_safe_get(cfg, 'days', []))}`
- **SL**: `{_safe_get(cfg, 'sl_m', '—')} {_safe_get(cfg, 'sl_v', '—')}`
- **TP**: `{_safe_get(cfg, 'tp_m', '—')} {_safe_get(cfg, 'tp_v', '—')}`
- **BE**: `{_safe_get(cfg, 'be_t', 'none')} / {_safe_get(cfg, 'be_s', 0)}`
"""
        )

    with col2:
        st.markdown("#### 🎯 Estado actual")
        st.markdown(
            f"""
- **Estado**: {_state_emoji(_as_str(_safe_get(r, 'state', 'SIN_CONFIG')))} `{_safe_get(r, 'state', 'SIN_CONFIG')}`
- **Precio**: `${_fmt_price(_safe_get(r, 'price', 0))}`
- **ATR**: `{_fmt_num(_safe_get(r, 'atr', 0), 6)}`
- **Sesión OK**: `{'✓' if _as_bool(_safe_get(r, 'sess_ok', False)) else '✗'}`
- **Día OK**: `{'✓' if _as_bool(_safe_get(r, 'day_ok', False)) else '✗'}`
- **Oportunidad**: `{_fmt_num(_safe_get(r, 'opportunity', 0), 1)}/100`
- **Ranking global**: `#{_as_int(_safe_get(r, 'rank', 0))}`
"""
        )

    if HAVE_PLOTLY and selected in data and callable(compute_dog_score):
        st.markdown("---")
        st.markdown("#### 📈 Historia DOG Score")
        df_s = data[selected]
        try:
            score_series, _, comps = compute_dog_score(df_s)
        except Exception as exc:
            st.error(f"No se pudo calcular DOG Score: {type(exc).__name__}: {exc}")
            return

        try:
            n = min(300, len(score_series))
            fig = go.Figure()
            fig.add_trace(go.Scatter(y=score_series[-n:], mode="lines", name="DOG Score", line=dict(width=2)))
            fig.add_hline(y=_as_float(_safe_get(r, "target", 0.0)), line_dash="dash", line_color="red", annotation_text=f"Trigger {_fmt_num(_safe_get(r, 'target', 0.0), 0)}")
            fig.update_layout(title=f"{selected} · DOG Score ({n} velas)", yaxis_title="Score (0-100)", height=350)
            _safe_plotly(fig)
        except Exception as exc:
            st.warning(f"No se pudo graficar el score: {type(exc).__name__}: {exc}")

        if isinstance(comps, Mapping) and comps:
            st.markdown("##### Componentes del score (última vela)")
            try:
                comps_vals = {k: _as_float(v[-1] if hasattr(v, "__len__") and len(v) else v) for k, v in comps.items()}
                fig2 = go.Figure(
                    go.Bar(
                        x=list(comps_vals.keys()),
                        y=list(comps_vals.values()),
                        marker_color=["#FFD700" if v < 50 else "#888" for v in comps_vals.values()],
                        text=[f"{v:.0f}" for v in comps_vals.values()],
                        textposition="outside",
                    )
                )
                fig2.update_layout(title="Componentes DOG (50 = neutral)", yaxis_range=[0, 100], height=300)
                _safe_plotly(fig2)
            except Exception as exc:
                st.warning(f"No se pudieron mostrar componentes: {type(exc).__name__}: {exc}")


def _render_duel_page(ranking: Sequence[Mapping[str, Any]], data: Dict[str, pd.DataFrame]) -> None:
    st.markdown("### ⚔️ Duelo DOG-based entre dos activos")

    syms_avail = sorted([str(_safe_get(r, "asset", "")) for r in ranking if _safe_get(r, "asset", "")])
    if len(syms_avail) < 2:
        st.warning("Necesitas al menos 2 activos con datos.")
        return

    a_col, b_col = st.columns(2)
    sym_a = a_col.selectbox("Activo A", syms_avail, index=0)
    sym_b = b_col.selectbox("Activo B", syms_avail, index=1 if len(syms_avail) > 1 else 0)

    if sym_a == sym_b:
        st.warning("Selecciona dos activos distintos.")
        return

    if not callable(analyze_duel_daps):
        st.error("La función de duelo no está disponible en el scanner.")
        return

    try:
        duel = analyze_duel_daps(sym_a, sym_b, data)
    except Exception as exc:
        st.error(f"Error en duelo: {type(exc).__name__}: {exc}")
        return

    if not isinstance(duel, Mapping):
        st.error("Respuesta de duelo inválida.")
        return

    if "error" in duel:
        st.error(f"Error en duelo: {duel['error']}")
        return

    verdict = _as_str(_safe_get(duel, "verdict", "TIE"))
    confidence = _as_float(_safe_get(duel, "confidence", 0.0))
    if verdict == "TIE":
        st.info(f"⚖️ EMPATE técnico · confianza {confidence:.2f}")
    else:
        st.success(f"🎯 SHORT **{verdict}** · confianza {confidence:.2f}")

    st.markdown("#### Comparación")
    comp = pd.DataFrame(
        {
            "Dimensión": ["Score", "Target", "Distancia", "ETA", "Oportunidad", "Probabilidad"],
            sym_a: [
                _safe_get(duel, "score_a", 0),
                _safe_get(duel, "thr_a", 0),
                _safe_get(duel, "dist_a", 0),
                format_eta(_safe_get(duel, "eta_a", None)) if callable(format_eta) else _safe_get(duel, "eta_a", "—"),
                _safe_get(duel, "opp_a", 0),
                _safe_get(duel, "prob_a", 0),
            ],
            sym_b: [
                _safe_get(duel, "score_b", 0),
                _safe_get(duel, "thr_b", 0),
                _safe_get(duel, "dist_b", 0),
                format_eta(_safe_get(duel, "eta_b", None)) if callable(format_eta) else _safe_get(duel, "eta_b", "—"),
                _safe_get(duel, "opp_b", 0),
                _safe_get(duel, "prob_b", 0),
            ],
        }
    )
    st.dataframe(comp, use_container_width=True, hide_index=True)

    cfg_a = _safe_get(duel, "cfg_a", None)
    cfg_b = _safe_get(duel, "cfg_b", None)
    if cfg_a and cfg_b:
        st.markdown("#### Métricas históricas")
        hist = pd.DataFrame(
            {
                "Dimensión": ["Cert", "PF", "WR %", "Exp bps", "DD %", "N", "Lev", "Confianza"],
                sym_a: [
                    _safe_get(cfg_a, "cert", "—"),
                    _safe_get(cfg_a, "pf", 0),
                    _safe_get(cfg_a, "wr", 0),
                    _safe_get(cfg_a, "exp", 0),
                    _safe_get(cfg_a, "dd", 0),
                    _safe_get(cfg_a, "n", 0),
                    _safe_get(cfg_a, "lev", 0),
                    _safe_get(cfg_a, "conf", 0),
                ],
                sym_b: [
                    _safe_get(cfg_b, "cert", "—"),
                    _safe_get(cfg_b, "pf", 0),
                    _safe_get(cfg_b, "wr", 0),
                    _safe_get(cfg_b, "exp", 0),
                    _safe_get(cfg_b, "dd", 0),
                    _safe_get(cfg_b, "n", 0),
                    _safe_get(cfg_b, "lev", 0),
                    _safe_get(cfg_b, "conf", 0),
                ],
            }
        )
        st.dataframe(hist, use_container_width=True, hide_index=True)

    reasons = _safe_get(duel, "reasons", [])
    if reasons:
        st.markdown("#### 📊 Razones")
        for reason in reasons if isinstance(reasons, list) else [reasons]:
            st.markdown(f"- {_as_str(reason)}")

    suggestion = _safe_get(duel, "suggestion", None)
    if suggestion:
        st.markdown("#### 🔧 Sugerencia operativa")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Asset", _safe_get(suggestion, "asset", "—"))
        m2.metric("Entry", f"${_fmt_price(_safe_get(suggestion, 'entry', 0))}")
        m3.metric("SL", f"${_fmt_price(_safe_get(suggestion, 'sl', 0))}")
        m4.metric("TP", f"${_fmt_price(_safe_get(suggestion, 'tp', 0))}")
        st.caption(f"Cert: {_safe_get(suggestion, 'cert', '—')} · Leverage máx: {_safe_get(suggestion, 'lev', '—')}x")


def _render_config_page() -> None:
    st.markdown("### 📋 Configuración DAPS Ω certificada")
    df_cfg = _build_config_df()
    if df_cfg.empty:
        st.warning("No hay configuración disponible.")
        return

    st.dataframe(df_cfg, use_container_width=True, hide_index=True, height=550)

    if HAVE_PLOTLY:
        st.markdown("---")
        left, right = st.columns(2)
        with left:
            counts = df_cfg["Cert"].value_counts()
            fig = go.Figure(
                go.Pie(
                    labels=counts.index,
                    values=counts.values,
                    hole=0.4,
                )
            )
            fig.update_layout(title="Distribución por certificación", height=350)
            _safe_plotly(fig)
        with right:
            fig2 = px.scatter(
                df_cfg,
                x="PF",
                y="WR %",
                size="N",
                color="Cert",
                hover_data=["Symbol", "Exp bps", "DD %"],
                color_discrete_map={"GOLD": "#FFD700", "SILVER": "#C0C0C0", "REJECTED": "#666"},
                title="PF vs WR · size = N trades",
            )
            fig2.update_layout(height=350)
            _safe_plotly(fig2)


def _render_analytics_page(ranking: Sequence[Mapping[str, Any]], failures: Sequence[Tuple[str, str]]) -> None:
    st.markdown("### 📈 Analytics del sistema")

    if not ranking:
        st.info("No hay ranking cargado.")
    else:
        df_full = pd.DataFrame(
            [
                {
                    "Symbol": _safe_get(r, "asset", ""),
                    "Cert": _safe_get(r, "cert", "SIN_CONFIG"),
                    "State": _safe_get(r, "state", "SIN_CONFIG"),
                    "Score": _safe_get(r, "score", 0),
                    "Dist": _safe_get(r, "distance", 0),
                    "Opp": _safe_get(r, "opportunity", 0),
                    "Prob": _safe_get(r, "probability", 0),
                    "PF": _safe_get(r, "hist_pf", 0),
                    "WR": _safe_get(r, "hist_wr", 0),
                    "Exp": _safe_get(r, "hist_exp", 0),
                    "Sess": _safe_get(r, "sess_ok", False),
                    "Day": _safe_get(r, "day_ok", False),
                }
                for r in ranking
            ]
        )

        valid = df_full[df_full["Cert"].isin(["GOLD", "SILVER"])]
        c1, c2, c3, c4 = st.columns(4)
        if not valid.empty:
            c1.metric("PF promedio", f"{valid['PF'].mean():.2f}")
            c2.metric("WR promedio", f"{valid['WR'].mean():.1f}%")
            c3.metric("Exp promedio", f"{valid['Exp'].mean():+.1f} bps")
            c4.metric("Operables", len(valid))
        else:
            c1.metric("PF promedio", "—")
            c2.metric("WR promedio", "—")
            c3.metric("Exp promedio", "—")
            c4.metric("Operables", 0)

        if HAVE_PLOTLY:
            st.markdown("---")
            sess_counts = _session_distribution()

            left, right = st.columns(2)
            with left:
                fig = go.Figure(
                    go.Bar(
                        x=list(sess_counts.keys()),
                        y=list(sess_counts.values()),
                        text=list(sess_counts.values()),
                        textposition="outside",
                    )
                )
                fig.update_layout(title="Activos por sesión preferida", height=350)
                _safe_plotly(fig)

            with right:
                if not valid.empty:
                    fig2 = px.histogram(
                        valid,
                        x="Exp",
                        nbins=15,
                        color="Cert",
                        color_discrete_map={"GOLD": "#FFD700", "SILVER": "#C0C0C0"},
                        title="Expectancy (GOLD+SILVER)",
                    )
                    fig2.update_layout(height=350)
                    _safe_plotly(fig2)

            st.markdown("#### 🎯 Estados actuales")
            state_counts = df_full["State"].value_counts()
            fig3 = px.bar(
                x=state_counts.index,
                y=state_counts.values,
                color=state_counts.index,
                title="Distribución de estados",
            )
            fig3.update_layout(height=350)
            _safe_plotly(fig3)

            st.markdown("#### 🔥 Oportunidad por activo")
            ordered = df_full.sort_values("Opp", ascending=True)
            fig4 = px.bar(
                ordered,
                x="Opp",
                y="Symbol",
                orientation="h",
                color="Cert",
                text=ordered["Prob"].apply(lambda x: f"{x:.0f}%"),
                title="Opportunity Score · con probabilidad",
            )
            fig4.update_layout(height=max(400, len(df_full) * 28))
            _safe_plotly(fig4)

    if failures:
        st.markdown("---")
        st.markdown("#### ⚠️ Errores de descarga")
        st.dataframe(pd.DataFrame(failures, columns=["Symbol", "Error"]), use_container_width=True, hide_index=True)


def main() -> None:
    st.set_page_config(
        page_title=f"DAPS Doge · {len(DAPS_ASSETS) if isinstance(DAPS_ASSETS, Mapping) else 0} assets",
        page_icon="🐕",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _header()

    if not SCANNER_READY:
        st.error("❌ No se pudo importar `daps_golden_doge_scanner.py`")
        st.code(SCANNER_ERR or "Unknown scanner import error")
        st.info("Ambos archivos deben estar en la misma carpeta. Ejecuta: `streamlit run daps_golden_doge_15_streamlit.py`")
        st.stop()

    bars, cert_filter, state_filter, page = _sidebar()

    all_syms = tuple(sorted(DAPS_ASSETS.keys())) if isinstance(DAPS_ASSETS, Mapping) else tuple()
    with st.spinner(f"Descargando {len(all_syms)} activos × {bars} velas..."):
        ranking, failures, data = _cached_rank(all_syms, bars)

    if not ranking and not failures:
        st.error("❌ Sin datos. Verifica conexión.")
        st.stop()

    filtered = [r for r in ranking if _as_str(_safe_get(r, "cert", "")) in cert_filter and _as_str(_safe_get(r, "state", "")) in state_filter]
    for i, r in enumerate(filtered, start=1):
        r["rank"] = i

    total, listo, preparando, gold, silver = _top_metrics(ranking)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total activos", total)
    c2.metric("⚡ LISTOS", listo, delta="operar ahora" if listo > 0 else None, delta_color="normal" if listo > 0 else "off")
    c3.metric("🟡 PREPARANDO", preparando)
    c4.metric("🥇 GOLD", gold)
    c5.metric("🥈 SILVER", silver)

    st.markdown("---")

    if page == "🏆 Ranking":
        _render_ranking_page(filtered, ranking, data)
    elif page == "🎯 Deep Dive":
        _render_deep_dive_page(ranking, data)
    elif page == "⚔️ Duelo":
        _render_duel_page(ranking, data)
    elif page == "📋 Config":
        _render_config_page()
    elif page == "📈 Analytics":
        _render_analytics_page(ranking, failures)

    st.markdown("---")
    st.caption(
        f"🐕 DAPS Ω Golden Doge Scanner · **{len(DAPS_ASSETS) if isinstance(DAPS_ASSETS, Mapping) else 0} assets** · "
        f"DOG Indicator (frozen) · DOGE = GOLD · {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
    )


if __name__ == "__main__":
    main()
