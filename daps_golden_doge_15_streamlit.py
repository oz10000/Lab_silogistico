#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
daps_golden_doge_15_streamlit.py
================================
Streamlit dashboard · Golden Doge Indicator Scanner · 15 assets
DOGE = GOLD reference · DOG Indicator (frozen) · DAPS Ω Infinity

USAGE:
  streamlit run daps_golden_doge_15_streamlit.py

REQUIRES (same dir):
  daps_golden_doge_scanner.py  ← motor del scanner

OPTIONAL:
  pip install streamlit-autorefresh plotly
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timezone

# ─── optional deps ────────────────────────────────────────────────────
try:
    import plotly.graph_objects as go
    import plotly.express as px
    HAVE_PLOTLY = True
except ImportError:
    HAVE_PLOTLY = False

try:
    from streamlit_autorefresh import st_autorefresh
    HAVE_AUTOREFRESH = True
except ImportError:
    HAVE_AUTOREFRESH = False

# ─── scanner engine (import, no duplication) ──────────────────────────
try:
    from daps_golden_doge_scanner import (
        DAPS_ASSETS, fetch_recent, compute_dog_score,
        rank_daps_candidates, analyze_duel_daps,
        compute_eta, format_eta, _session_of,
        MIN_BARS_DOG, WARMUP_BARS,
    )
    SCANNER_READY = True
    SCANNER_ERR = None
except Exception as exc:
    SCANNER_READY = False
    SCANNER_ERR = str(exc)

N_ASSETS = len(DAPS_ASSETS) if SCANNER_READY else 15

# ─── page setup ───────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"DAPS Doge · {N_ASSETS} assets",
    page_icon="🐕",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem; font-weight: 800; margin-bottom: 0;
        background: linear-gradient(90deg,#FFD700 0%,#FFA500 40%,#FF6347 100%);
        -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    }
    .main-sub { color: #888; margin-top: -8px; font-size: 0.9rem; }
    .block-gap { height: 12px; }
</style>
""", unsafe_allow_html=True)

# ─── guard ────────────────────────────────────────────────────────────
if not SCANNER_READY:
    st.error("❌ No se pudo importar `daps_golden_doge_scanner.py`")
    st.code(SCANNER_ERR)
    st.info("Ambos archivos deben estar en la **misma carpeta**. "
            "Ejecuta: `streamlit run daps_golden_doge_15_streamlit.py`")
    st.stop()

# ─── cached loaders ───────────────────────────────────────────────────
@st.cache_data(ttl=180, show_spinner=False)
def _load_data(symbols_tuple, bars):
    data = {}
    failures = []
    for s in symbols_tuple:
        try:
            df = fetch_recent(s, bars)
            if df is not None and len(df) >= WARMUP_BARS:
                data[s] = df
            else:
                failures.append((s, "insufficient_data"))
        except Exception as exc:
            failures.append((s, f"{type(exc).__name__}: {exc}"))
    return data, failures

@st.cache_data(ttl=180, show_spinner=False)
def _compute_ranking(symbols_tuple, bars):
    data, failures = _load_data(symbols_tuple, bars)
    if not data:
        return [], failures, {}
    ranking = rank_daps_candidates(data)
    return ranking, failures, data

# ─── SIDEBAR ──────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(f"### ⚙️ Configuración")
    st.caption(f"🐕 Golden Doge Scanner · **{N_ASSETS} assets**")

    bars = st.slider("Bars (velas 1m)", 500, 2000, 800, 50,
                     help="Cantidad de velas a descargar por activo")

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

    # Auto-refresh
    if HAVE_AUTOREFRESH:
        auto_on = st.checkbox("🔄 Auto-refresh", value=False)
        refresh_s = st.slider("Intervalo (s)", 30, 600, 120, 30,
                              disabled=not auto_on)
        if auto_on:
            st_autorefresh(interval=refresh_s * 1000, key="daps_ar")
    else:
        auto_on = False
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

# ─── HEADER ───────────────────────────────────────────────────────────
st.markdown('<div class="main-title">🐕 GOLDEN DOGE · DAPS Ω SCANNER</div>',
            unsafe_allow_html=True)
st.markdown(
    f'<div class="main-sub">{N_ASSETS} assets · DOG Indicator (frozen) · '
    f'DOGE = GOLD · DAPS Ω Infinity</div>',
    unsafe_allow_html=True,
)
st.markdown('<div class="block-gap"></div>', unsafe_allow_html=True)

# ─── LOAD ─────────────────────────────────────────────────────────────
all_syms = tuple(sorted(DAPS_ASSETS.keys()))

with st.spinner(f"Descargando {len(all_syms)} activos × {bars} velas..."):
    ranking, failures, data = _compute_ranking(all_syms, bars)

if not ranking:
    st.error("❌ Sin datos. Verifica conexión.")
    if failures:
        st.dataframe(pd.DataFrame(failures, columns=["Symbol", "Error"]),
                     use_container_width=True, hide_index=True)
    st.stop()

# ─── FILTER + RE-NUMBER ───────────────────────────────────────────────
filtered = [r for r in ranking
            if r["cert"] in cert_filter and r["state"] in state_filter]
for i, r in enumerate(filtered):
    r["rank"] = i + 1

# ─── TOP METRICS ──────────────────────────────────────────────────────
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total activos", len(ranking))
n_listo = sum(1 for r in ranking if r["state"] == "LISTO")
c2.metric("⚡ LISTOS", n_listo,
          delta="operar ahora" if n_listo > 0 else None,
          delta_color="normal" if n_listo > 0 else "off")
c3.metric("🟡 PREPARANDO",
          sum(1 for r in ranking if r["state"] == "PREPARANDO"))
c4.metric("🥇 GOLD",
          sum(1 for r in ranking if r["cert"] == "GOLD"))
c5.metric("🥈 SILVER",
          sum(1 for r in ranking if r["cert"] == "SILVER"))

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════
# PAGE 1: RANKING
# ══════════════════════════════════════════════════════════════════════
if page == "🏆 Ranking":
    st.markdown("### 🏆 Ranking por Calidad de Oportunidad")

    if not filtered:
        st.warning("Sin activos que coincidan con los filtros.")
    else:
        df_view = pd.DataFrame([{
            "Rank": r["rank"],
            "Symbol": r["asset"],
            "Cert": r["cert"],
            "State": r["state"],
            "Score": r["score"],
            "Target": r["target"],
            "Dist": r["distance"],
            "ETA": r["eta_str"],
            "Opp": r["opportunity"],
            "Prob %": r["probability"],
            "PF": r["hist_pf"],
            "WR %": r["hist_wr"],
            "Exp bps": r["hist_exp"],
            "Sess": "✓" if r["sess_ok"] else "·",
            "Day": "✓" if r["day_ok"] else "·",
            "Price": r["price"],
        } for r in filtered])

        def _style_state(series):
            colors = {
                "LISTO":     "background-color:#00c853;color:#fff;font-weight:bold",
                "PREPARANDO":"background-color:#ffb300;color:#000",
                "ESPERANDO": "background-color:#555;color:#fff",
                "GATE":      "background-color:#d32f2f;color:#fff",
                "RECHAZADO": "background-color:#333;color:#888",
                "SIN_CONFIG":"background-color:#222;color:#666",
            }
            return [colors.get(v, "") for v in series]

        def _style_cert(series):
            colors = {
                "GOLD":     "background-color:#FFD700;color:#000;font-weight:bold",
                "SILVER":   "background-color:#C0C0C0;color:#000",
                "REJECTED": "background-color:#333;color:#999",
            }
            return [colors.get(v, "") for v in series]

        styled = (df_view.style
                  .apply(_style_state, subset=["State"])
                  .apply(_style_cert, subset=["Cert"])
                  .format({
                      "Score": "{:.1f}", "Target": "{:.0f}",
                      "Dist": "{:+.1f}", "Opp": "{:.1f}",
                      "Prob %": "{:.0f}", "PF": "{:.2f}",
                      "WR %": "{:.1f}", "Exp bps": "{:+.1f}",
                      "Price": "{:.4f}",
                  })
                  .background_gradient(subset=["Opp"], cmap="RdYlGn")
                  .background_gradient(subset=["Prob %"], cmap="RdYlGn"))

        st.dataframe(styled, use_container_width=True, height=580,
                     hide_index=True)

        # Active signals
        listos = [r for r in filtered if r["state"] == "LISTO"]
        if listos:
            st.markdown("---")
            st.markdown("#### ⚡ Señales activas · listas para operar")
            for r in listos:
                cfg = DAPS_ASSETS.get(r["asset"], {})
                with st.container():
                    a, b, c, d = st.columns([2, 1, 1, 3])
                    a.markdown(f"**{r['asset']}** · `{r['cert']}`")
                    b.metric("Score", f"{r['score']:.1f}",
                             delta=f"dist {r['distance']:+.1f}",
                             delta_color="inverse")
                    c.metric("Prob", f"{r['probability']:.0f}%")
                    sl_val = cfg.get("sl_v", 2.5)
                    sl_price = (r["price"] * (1 + sl_val * r["atr"] / r["price"])
                                if r["price"] > 0 else 0)
                    d.markdown(
                        f"Entry **${r['price']}** · "
                        f"SL **${sl_price:.6f}** · "
                        f"lev ≤ **{cfg.get('lev', 1)}x**"
                    )

        # Charts
        if HAVE_PLOTLY:
            st.markdown("---")
            st.markdown("#### 📊 Distribución de oportunidad")
            left, right = st.columns(2)
            with left:
                fig = px.scatter(
                    df_view, x="Dist", y="Opp", color="Cert",
                    size="Prob %", hover_data=["Symbol", "State", "ETA"],
                    title="Oportunidad vs Distancia al trigger",
                    color_discrete_map={
                        "GOLD": "#FFD700", "SILVER": "#C0C0C0",
                        "REJECTED": "#666",
                    },
                )
                fig.add_vline(x=0, line_dash="dash", line_color="red",
                              annotation_text="Trigger")
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)

            with right:
                fig2 = go.Figure(go.Bar(
                    x=df_view["Symbol"], y=df_view["Opp"],
                    marker_color=[
                        "#FFD700" if c == "GOLD" else
                        "#C0C0C0" if c == "SILVER" else "#444"
                        for c in df_view["Cert"]
                    ],
                    text=df_view["ETA"], textposition="outside",
                ))
                fig2.update_layout(
                    title="Oportunidad por activo (con ETA)",
                    xaxis_tickangle=-45, height=400,
                )
                st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# PAGE 2: DEEP DIVE
# ══════════════════════════════════════════════════════════════════════
elif page == "🎯 Deep Dive":
    st.markdown("### 🎯 Análisis por activo")

    syms_avail = [r["asset"] for r in ranking]
    if not syms_avail:
        st.warning("Sin activos disponibles.")
        st.stop()

    selected = st.selectbox("Seleccionar activo", syms_avail)
    r = next((x for x in ranking if x["asset"] == selected), None)
    cfg = DAPS_ASSETS.get(selected, {})

    if r:
        a, b, c, d = st.columns(4)
        a.metric("Score actual", f"{r['score']:.2f}",
                 delta=f"dist {r['distance']:+.2f}",
                 delta_color="inverse")
        b.metric("Target", f"{r['target']:.0f}")
        c.metric("ETA", r["eta_str"])
        d.metric("Probabilidad", f"{r['probability']:.0f}%")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 📋 Configuración certificada")
            st.markdown(f"""
- **Certificación**: `{cfg.get('cert', 'N/A')}`
- **PF histórico**: `{cfg.get('pf', 0):.3f}`
- **WR histórico**: `{cfg.get('wr', 0):.1f}%`
- **Exp histórico**: `{cfg.get('exp', 0):+.2f} bps`
- **Drawdown**: `{cfg.get('dd', 0):+.2f}%`
- **N trades (90d)**: `{cfg.get('n', 0)}`
- **Leverage máx**: `{cfg.get('lev', 0)}x`
- **Confianza**: `{cfg.get('conf', 0)}/100`
- **Sesiones**: `{', '.join(cfg.get('sess', [])) or 'ANY'}`
- **Días**: `{','.join(str(d) for d in cfg.get('days', [])) or 'ANY'}`
- **SL**: `{cfg.get('sl_m', '—')} {cfg.get('sl_v', '—')}`
- **TP**: `{cfg.get('tp_m', '—')} {cfg.get('tp_v', '—')}`
- **BE**: `{cfg.get('be_t', 'none')} / {cfg.get('be_s', 0)}`
""")

        with col2:
            st.markdown("#### 🎯 Estado actual")
            state_emoji = {
                "LISTO": "⚡", "PREPARANDO": "🟡", "ESPERANDO": "⚪",
                "GATE": "🚫", "RECHAZADO": "❌", "SIN_CONFIG": "❓",
            }.get(r["state"], "·")
            st.markdown(f"""
- **Estado**: {state_emoji} `{r['state']}`
- **Precio**: `${r['price']}`
- **ATR**: `{r['atr']}`
- **Sesión OK**: `{'✓' if r['sess_ok'] else '✗'}`
- **Día OK**: `{'✓' if r['day_ok'] else '✗'}`
- **Oportunidad**: `{r['opportunity']:.1f}/100`
- **Ranking global**: `#{r['rank']}`
""")

        # Charts
        if HAVE_PLOTLY and selected in data:
            st.markdown("---")
            st.markdown("#### 📈 Historia DOG Score")
            df_s = data[selected]
            score_series, _, comps = compute_dog_score(df_s)
            n = min(300, len(score_series))

            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=score_series[-n:], mode="lines",
                name="DOG Score", line=dict(color="#FFD700", width=2),
            ))
            fig.add_hline(y=r["target"], line_dash="dash", line_color="red",
                          annotation_text=f"Trigger {r['target']:.0f}")
            fig.update_layout(
                title=f"{selected} · DOG Score ({n} velas)",
                yaxis_title="Score (0-100)", height=350,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Components
            st.markdown("##### Componentes del score (última vela)")
            comps_vals = {k: float(comps[k][-1]) for k in comps}
            fig2 = go.Figure(go.Bar(
                x=list(comps_vals.keys()),
                y=list(comps_vals.values()),
                marker_color=["#FFD700" if v < 50 else "#888"
                              for v in comps_vals.values()],
                text=[f"{v:.0f}" for v in comps_vals.values()],
                textposition="outside",
            ))
            fig2.update_layout(
                title="Componentes DOG (50 = neutral)",
                yaxis_range=[0, 100], height=300,
            )
            st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# PAGE 3: DUELO
# ══════════════════════════════════════════════════════════════════════
elif page == "⚔️ Duelo":
    st.markdown("### ⚔️ Duelo DOG-based entre dos activos")

    syms_avail = sorted([r["asset"] for r in ranking])
    if len(syms_avail) < 2:
        st.warning("Necesitas al menos 2 activos con datos.")
        st.stop()

    a_col, b_col = st.columns(2)
    sym_a = a_col.selectbox("Activo A", syms_avail, index=0)
    sym_b = b_col.selectbox("Activo B", syms_avail,
                             index=1 if len(syms_avail) > 1 else 0)

    if sym_a == sym_b:
        st.warning("Selecciona dos activos distintos.")
    else:
        duel = analyze_duel_daps(sym_a, sym_b, data)
        if "error" in duel:
            st.error(f"Error en duelo: {duel['error']}")
        else:
            v = duel["verdict"]
            if v == "TIE":
                st.info(f"⚖️ EMPATE técnico · confianza {duel['confidence']:.2f}")
            else:
                st.success(
                    f"🎯 SHORT **{v}** · "
                    f"confianza {duel['confidence']:.2f}"
                )

            st.markdown("#### Comparación")
            comp = pd.DataFrame({
                "Dimensión": ["Score", "Target", "Distancia", "ETA",
                             "Oportunidad", "Probabilidad"],
                sym_a: [duel["score_a"], duel["thr_a"], duel["dist_a"],
                       format_eta(duel["eta_a"]),
                       duel["opp_a"], duel["prob_a"]],
                sym_b: [duel["score_b"], duel["thr_b"], duel["dist_b"],
                       format_eta(duel["eta_b"]),
                       duel["opp_b"], duel["prob_b"]],
            })
            st.dataframe(comp, use_container_width=True, hide_index=True)

            if duel["cfg_a"] and duel["cfg_b"]:
                st.markdown("#### Métricas históricas")
                hist = pd.DataFrame({
                    "Dimensión": ["Cert", "PF", "WR %", "Exp bps",
                                 "DD %", "N", "Lev", "Confianza"],
                    sym_a: [duel["cfg_a"]["cert"], duel["cfg_a"]["pf"],
                           duel["cfg_a"]["wr"], duel["cfg_a"]["exp"],
                           duel["cfg_a"]["dd"], duel["cfg_a"]["n"],
                           duel["cfg_a"]["lev"], duel["cfg_a"]["conf"]],
                    sym_b: [duel["cfg_b"]["cert"], duel["cfg_b"]["pf"],
                           duel["cfg_b"]["wr"], duel["cfg_b"]["exp"],
                           duel["cfg_b"]["dd"], duel["cfg_b"]["n"],
                           duel["cfg_b"]["lev"], duel["cfg_b"]["conf"]],
                })
                st.dataframe(hist, use_container_width=True, hide_index=True)

            if duel["reasons"]:
                st.markdown("#### 📊 Razones")
                for reason in duel["reasons"]:
                    st.markdown(f"- {reason}")

            s = duel.get("suggestion")
            if s:
                st.markdown("#### 🔧 Sugerencia operativa")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Asset", s["asset"])
                m2.metric("Entry", f"${s['entry']}")
                m3.metric("SL", f"${s['sl']:.6f}")
                m4.metric("TP", f"${s['tp']:.6f}")
                st.caption(
                    f"Cert: {s['cert']} · Leverage máx: {s['lev']}x"
                )

# ══════════════════════════════════════════════════════════════════════
# PAGE 4: CONFIG
# ══════════════════════════════════════════════════════════════════════
elif page == "📋 Config":
    st.markdown("### 📋 Configuración DAPS Ω certificada")

    df_cfg = pd.DataFrame([{
        "Symbol": sym,
        "Cert": c["cert"],
        "PF": c["pf"],
        "WR %": c["wr"],
        "Exp bps": c["exp"],
        "DD %": c["dd"],
        "N": c["n"],
        "Lev": c["lev"],
        "Conf": c["conf"],
        "Sess": ",".join(c["sess"]) or "ANY",
        "Days": ",".join(str(d) for d in c["days"]) or "ANY",
        "SL": f"{c['sl_m']} {c['sl_v']}" if c["sl_m"] else "—",
        "TP": f"{c['tp_m']} {c['tp_v']}" if c["tp_m"] else "—",
        "BE": f"{c['be_t']}/{c['be_s']}" if c["be_t"] else "none",
        "Thr": c["thr"],
    } for sym, c in sorted(DAPS_ASSETS.items(),
                           key=lambda x: -x[1]["conf"])])

    st.dataframe(df_cfg, use_container_width=True, hide_index=True, height=550)

    if HAVE_PLOTLY:
        st.markdown("---")
        left, right = st.columns(2)
        with left:
            counts = df_cfg["Cert"].value_counts()
            fig = go.Figure(go.Pie(
                labels=counts.index, values=counts.values,
                marker_colors=["#FFD700", "#C0C0C0", "#444"], hole=0.4,
            ))
            fig.update_layout(title="Distribución por certificación",
                              height=350)
            st.plotly_chart(fig, use_container_width=True)
        with right:
            fig2 = px.scatter(
                df_cfg, x="PF", y="WR %", size="N", color="Cert",
                hover_data=["Symbol", "Exp bps", "DD %"],
                color_discrete_map={
                    "GOLD": "#FFD700", "SILVER": "#C0C0C0",
                    "REJECTED": "#666",
                },
                title="PF vs WR · size = N trades",
            )
            fig2.update_layout(height=350)
            st.plotly_chart(fig2, use_container_width=True)

# ══════════════════════════════════════════════════════════════════════
# PAGE 5: ANALYTICS
# ══════════════════════════════════════════════════════════════════════
elif page == "📈 Analytics":
    st.markdown("### 📈 Analytics del sistema")

    df_full = pd.DataFrame([{
        "Symbol": r["asset"], "Cert": r["cert"], "State": r["state"],
        "Score": r["score"], "Dist": r["distance"],
        "Opp": r["opportunity"], "Prob": r["probability"],
        "PF": r["hist_pf"], "WR": r["hist_wr"], "Exp": r["hist_exp"],
        "Sess": r["sess_ok"], "Day": r["day_ok"],
    } for r in ranking])

    valid = df_full[df_full["Cert"].isin(["GOLD", "SILVER"])]
    c1, c2, c3, c4 = st.columns(4)
    if not valid.empty:
        c1.metric("PF promedio", f"{valid['PF'].mean():.2f}")
        c2.metric("WR promedio", f"{valid['WR'].mean():.1f}%")
        c3.metric("Exp promedio", f"{valid['Exp'].mean():+.1f} bps")
        c4.metric("Operables", len(valid))

    if HAVE_PLOTLY:
        st.markdown("---")
        sess_counts = {"EU": 0, "USA": 0, "ASIA": 0}
        for _, c in DAPS_ASSETS.items():
            for s in c.get("sess", []):
                if s in sess_counts: sess_counts[s] += 1

        left, right = st.columns(2)
        with left:
            fig = go.Figure(go.Bar(
                x=list(sess_counts.keys()), y=list(sess_counts.values()),
                marker_color=["#4CAF50", "#2196F3", "#FF9800"],
                text=list(sess_counts.values()), textposition="outside",
            ))
            fig.update_layout(title="Activos por sesión preferida",
                              height=350)
            st.plotly_chart(fig, use_container_width=True)

        with right:
            if not valid.empty:
                fig2 = px.histogram(
                    valid, x="Exp", nbins=15, color="Cert",
                    color_discrete_map={
                        "GOLD": "#FFD700", "SILVER": "#C0C0C0",
                    },
                    title="Expectancy (GOLD+SILVER)",
                )
                fig2.update_layout(height=350)
                st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### 🎯 Estados actuales")
        state_counts = df_full["State"].value_counts()
        fig3 = px.bar(
            x=state_counts.index, y=state_counts.values,
            color=state_counts.index,
            color_discrete_map={
                "LISTO": "#00c853", "PREPARANDO": "#ffb300",
                "ESPERANDO": "#555", "GATE": "#d32f2f",
                "RECHAZADO": "#444", "SIN_CONFIG": "#222",
            },
            title="Distribución de estados",
        )
        fig3.update_layout(height=350)
        st.plotly_chart(fig3, use_container_width=True)

        # Opportunity distribution
        st.markdown("#### 🔥 Oportunidad por activo")
        fig4 = px.bar(
            df_full.sort_values("Opp", ascending=True),
            x="Opp", y="Symbol", orientation="h", color="Cert",
            color_discrete_map={
                "GOLD": "#FFD700", "SILVER": "#C0C0C0",
                "REJECTED": "#666",
            },
            text=df_full.sort_values("Opp", ascending=True)["Prob"].apply(
                lambda x: f"{x:.0f}%"),
            title="Opportunity Score · con probabilidad",
        )
        fig4.update_layout(height=max(400, len(df_full) * 28))
        st.plotly_chart(fig4, use_container_width=True)

    if failures:
        st.markdown("---")
        st.markdown("#### ⚠️ Errores de descarga")
        st.dataframe(pd.DataFrame(failures,
                                  columns=["Symbol", "Error"]),
                     use_container_width=True, hide_index=True)

# ─── FOOTER ───────────────────────────────────────────────────────────
st.markdown("---")
st.caption(
    f"🐕 DAPS Ω Golden Doge Scanner · **{N_ASSETS} assets** · "
    f"DOG Indicator (frozen) · DOGE = GOLD · "
    f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}"
)
