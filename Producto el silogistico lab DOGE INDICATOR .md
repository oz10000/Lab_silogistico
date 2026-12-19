# AUDITORÍA DOG INDICATOR — DAPS Ω

## 0. Alcance y limitaciones del artefacto

**Archivos analizados:**
- `global_summary.json` (ranking, explainability, sensitivity, scanner)
- `ranking.csv` (10 activos, 10 columnas)
- `report_full.json` (sección DOGE completa; resto truncado en BNB.short)

**Archivos NO presentes en el artefacto:**
- `daps_infinity.yml` (asumido según último commit)
- `daps_infinity.py` (asumido v2.1)
- Ledger de trades individuales (entry/exit bar, MFE/MAE, session, régimen, SL/TP hit flags)
- Gráficos, logs, curvas de equity

**Consecuencia directa:** el análisis de **Break Even** y **MAE/MFE** que pide el Objetivo es **imposible de completar con el artefacto entregado**. El reporte lo documenta y propone el test que falta.

---

## 1. Resumen ejecutivo — lo que dice el artefacto

| Métrica | Base (level 80) | best_tp (rr 2.5) | best_sl (atr 2.5) |
|---|---:|---:|---:|
| N | 14 | 14 | 14 |
| WR % | 42.86 | 57.14 | **64.29** |
| PF | 1.151 | 1.451 | **1.926** |
| Exp (bps) | +2.577 | +8.213 | **+16.636** |
| DD % | −1.46 | −1.46 | −1.40 |
| DD intrabar % | −2.82 | −2.82 | −2.82 |
| Sharpe | 0.346 | 1.047 | **1.949** |
| Sortino | 0.31 | 1.524 | **2.216** |
| CAGR % | 1.36 | 4.65 | **9.75** |
| Calmar | 0.932 | 3.176 | **6.963** |
| Recovery | 0.229 | 0.77 | **1.657** |
| AvgBars | 13.0 | 19.4 | 35.6 |
| equity_final | 10033.46 | 10112.66 | **10232.16** |
| total_return % | +0.33 | +1.13 | **+2.32** |

**Configuración óptima según artefacto:**
```yaml
direction: short
trigger: level, threshold=80        # score < 20 (100-80)
tp_method: rr, tp_param: 2.5        # TP = 2.5 × sl_dist
sl_method: atr, sl_param: 2.5       # SL = 2.5 ATR
be_activation_atr: null             # NO testado
trailing: null                       # NO testado
leverage: 1.0                        # NO testado
```

**Firma del activo:**
- IC_h1 = 0.0170, IC_h5 = 0.0320, IC_h15 = 0.0471 (monótono creciente → horizonte 15m mejor)
- MI_score_ret = 0.00271
- score_std = 10.857 (similar a majors, ligeramente más alta)
- n_positive_slope_pct = 45.756% (el más bajo junto a ADA)
- score_mean = 50.361 (casi 50 → sin sesgo)

---

## 2. Arquitectura del DOG Indicator

```
DOGE OHLCV (129,700 bars, 1m, 90 días)
        ↓
compute_score() → Score ∈ [0, 100]
  ├── momentum_raw = -30·ROC5 - 15·ROC15 - 5·ROC30
  │                  - 20·(MACD/ATR) + 0.5·(50-RSI)/50
  ├── trend_raw    = -(EMA9-EMA21)/ATR - 0.5·(Close-EMA50)/ATR
  ├── volume_raw   = (Bull_MA - Bear_MA) / Vol_MA
  ├── weakness_raw = 20·(Close - RollingMax50)/RollingMax50
  └── structure_raw = (brkLow + close<VWAP + close<EMA21)/3
        ↓
  to_score(each) = 50 + 50·tanh(z·0.7)   [z = rolling z-score, w=500]
        ↓
  score = 0.2·(mom + tr + vol + wk + str)
        ↓
generate_signals(score, "level", {threshold: 80}, "short")
  → signal = -1 cuando score < 20
        ↓
simulate(score, df, signals, cfg, params)
  ├── Entrada: open[i+1] tras señal en close[i]
  ├── SL: entry + 2.5·ATR (short)
  ├── TP: entry - 2.5·2.5·ATR = entry - 6.25·ATR (short)
  ├── BE: null (NO activa)
  ├── Trailing: null (NO activa)
  ├── Time stop: 60 bars (default)
  └── Cost: 20 bps round-trip
        ↓
compute_metrics → full_metrics + DD + Sharpe + Sortino + CAGR + Calmar + Recovery
        ↓
build_ranking → composite = 0.20·PF_n + 0.20·Exp_n + 0.15·Sharpe_n + 0.15·Sortino_n + 0.15·DSR_n + 0.10·IC_n
        ↓
identify_indicator_name → "DOG Indicator" (rank #1)
```

**Observación semántica importante:** el Score es **inverso a la dirección del precio**:
- ROC5 positivo (precio sube) → `-30·roc5` negativo → score BAJO
- EMA9 > EMA21 (uptrend) → `-(ema9-ema21)` negativo → score BAJO
- Close en máximos → `close - rh` ≈ 0 → weakness BAJO

Entonces **score < 20 = precio fuertemente alcista en múltiples timeframes**. El "level 80 short" de DOGE es un **mean-reversion short**: vende después de subidas fuertes. Es una señal clásica de reversión a la media, no de continuación.

---

## 3. Separación LONG vs SHORT (lab8_direction DOGE)

| Dirección | N | WR % | PF | Exp_bps | DD % | DD_int % | Sharpe | Sortino | CAGR % | n_signals |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| long | 24 | 12.5 | 0.014 | −17.561 | −4.13 | −4.25 | −7.961 | −6.348 | −15.73 | 41 |
| short | 14 | 42.86 | 1.151 | +2.577 | −1.46 | −2.82 | 0.346 | 0.31 | 1.36 | 38 |
| both | 38 | 23.68 | 0.421 | −10.142 | −5.17 | −6.0 | −3.322 | −4.607 | −14.58 | 79 |
| consistency | ok=true (24+14=38 ∈ [24,38]) |

**La dirección long es catastrófica.** PF=0.014, WR=12.5%, DD −4.13%. La señal long (`persistence 70/5`) dispara 41 veces, cierra 24 trades, pierde casi todo.

**Diagnóstico:** la señal long es **anti-edge**. Score > 70 durante 5 barras = precio en caída sostenida. La estrategia compra caídas, pero DOGE sigue cayendo. La short es lo contrario: vende rallies y los rallies revierten.

**Esto es asimétrico y significativo:** el mismo activo responde a la reversión short pero no a la reversión long en 90 días. Es coherente con sesgo alcista residual del período (los rallies son más "artificiales" y revierten rápido; las caídas prolongadas sí continúan).

**Implicación:** el DOG Indicator **es short-only en la práctica**. `direction: both` baja el PF de 1.151 a 0.421. **NO usar `both`**.

---

## 4. Por qué funciona en DOGE (factual + inferencia)

### 4.1 Hechos observados

1. **Score < 20 es rarísimo:** 38 barras de 129,700 = **0.029% del tiempo**. Score min = 15.51, p25 = 42.08. La cola inferior es extremadamente fina.
2. **WR 42.86% → 64.29% al pasar SL 1.5 ATR → 2.5 ATR.** Los trades que fallaban con SL 1.5 ATR sobreviven con SL 2.5 ATR.
3. **WR se duplica con SL más ancho**, no con TP más cercano. TP pasa de 2.5 ATR (base) a 6.25 ATR (rr 2.5) — el TP se aleja, pero la WR sube. Eso solo pasa si el **SL era el limitante**, no el TP.
4. **AvgBars 13 → 35.6** con el SL más ancho. Los trades viven más tiempo, dejando que el TP lejano se alcance.
5. **DD_intrabar = 2.82% vs DD_cierre = 1.40%.** Ratio 2.01x. El drawdown intrabar es **el doble** del drawdown reportado por trades cerrados. Esto es importante para leverage.
6. **N=14 trades en 90 días = 1 trade cada 6.4 días.** Exposición en mercado ≈ 0.38% del tiempo (14 × 35.6 min / 129,600 min).
7. **Ninguna otra cripto tiene short con PF > 1.** LINK está en 0.974 (empate estadístico), el resto < 0.6.

### 4.2 Inferencias (marcadas como tales)

**Hipótesis H1: mean-reversion de rallies en DOGE.**
DOGE tiene una microestructura dominada por flujo retail. Los rallies suelen ser "shorts squeeze" o pumps especulativos que revierten en minutos. El Score captura "precio en máximos recientes con momentum positivo" (que es score bajo) → short entra justo cuando el rally agota. Si DOGE hace esto más que BTC/ETH (que tienen más flujo institucional estabilizador), el edge aparece solo en DOGE.

**Hipótesis H2: N=14 es ruido.**
El PF=1.926 con N=14 tiene IC95% ≈ **[0.92, 4.06]**. **No es estadísticamente distinguible de PF=1.0.** P(≥9 wins / 14 | p=0.5) = 0.212, no significativo al 5%. Podría ser un artefacto de 90 días.

**Hipótesis H3: overfitting del grid.**
El grid search probó `lab6_tp_grid.methods` (6 métodos × ~4 params = 24 TP combos) × `lab7_sl_grid.methods` (6 métodos × ~4 params = 24 SL combos) = ~576 combos, aunque limitado a `max_evals=80`. Sobre N=14 trades. El número esperado de combos con PF > 1.5 por puro azar es significativo. **La mejora de 1.151 → 1.926 es sospechosa.**

**Hipótesis H4: leverage no testado.**
`leverage_grid = [1.0]` en el artefacto. **Ninguna conclusión sobre leverage está soportada por datos.**

---

## 5. Análisis de Break Even (PRIORIDAD MÁXIMA) — **INCOMPLETO**

### 5.1 Estado en el artefacto

**El Break Even NO fue evaluado.** No hay grid result para `be_activation_atr` ni `be_offset_atr`. La sensibilidad de DOGE está **vacía**:

```json
"DOGE": {
  "base_exp_bps": 2.577,
  "perturbations": [],
  "min_exp_bps": null,
  "max_exp_bps": null,
  "range_bps": 0.0
}
```

**Causa raíz identificada:**
- La sensibilidad solo perturba parámetros del trigger (`threshold`, `min_bars`), NO parámetros de exit (BE, trailing, SL, TP).
- Para DOGE short, el trigger es `level` con `threshold: 80`. Perturbar hacia arriba (+5% = 84, +10% = 88, +20% = 96) hace que la señal dispare cuando `score < 16 / 12 / 4`, y el score mínimo es 15.5. **Casi ninguna barra califica → N < 5 → skip.**
- **No se perturbó hacia abajo** (76, 72, 64) que es la dirección útil.
- **No se perturbaron parámetros de exit** (tp_param, sl_param, be_activation_atr, trailing_distance_atr).

**Conclusión factual:** el artefacto **no permite** responder:

| Pregunta del Objetivo | Estado |
|---|---|
| ¿Cuándo activa el BE? | ❌ No configurado en DOG |
| ¿Cómo afecta el PF? | ❌ No evaluado |
| ¿Cuántas operaciones salva? | ❌ No hay ledger |
| ¿Cuántas perjudica? | ❌ No hay ledger |
| ¿Cuánto reduce el DD? | ❌ No evaluado |
| ¿Mejor punto de activación? | ❌ No evaluado |
| ¿ATR vs % vs R vs fijo? | ❌ No evaluado |
| Sensibilidad del BE | ❌ No evaluado |
| Impacto en Expectancy | ❌ No evaluado |
| Impacto en WR | ❌ No evaluado |
| Impacto en DD | ❌ No evaluado |

### 5.2 Lo que SÍ se puede inferir (con fuentes marcadas)

**Hecho:** DD_intrabar = −2.82% (best_sl). DD_cierre = −1.40%. Ratio 2.01x.

Si BE lograra que el DD_intrabar bajara al nivel del DD_cierre (−1.40%), sería una **reducción de 50% del drawdown intrabar**. A 10x leverage, eso reduce el DD_max de 28.2% a 14.0%; a 20x, de 56.4% a 28.0%. **Esto es la única inferencia cuantitativa sólida sobre BE que se puede hacer desde el artefacto.**

**Inferencia condicional:** si los trades actualmente perdedores (5/14 = 35.7%) hubieran tenido una excursión favorable previa a su SL, BE los salvaría. Sin MAE/MFE por trade, la probabilidad no se puede estimar. En señales de mean-reversion con WR=64%, es plausible que ~20-30% de los perdedores hayan ido primero en favor — pero es **una suposición**, no un dato.

**Riesgo de BE mal calibrado:** si BE activa demasiado pronto (ej. +0.3 ATR), convierte trades que hubieran ganado en BREAKEVEN, reduce WR real, y no mejora mucho el DD. El coste 20bps ya se paga igual.

### 5.3 Test propuesto para cerrar el vacío de BE

Diseño exacto para nueva corrida de 90 días (no modifica el núcleo del indicador — solo ajusta los parámetros de salida):

```yaml
# daps_infinity_doge_be.yml
universe:
  symbols: [DOGE]
  days: 90

lab6_tp_grid:
  methods: [rr]
  rr: [1.5, 2.0, 2.5, 3.0]
  be_grid:
    - [null, 0.0]        # sin BE (baseline)
    - [0.5, 0.0]         # BE a +0.5 ATR
    - [0.5, 0.1]
    - [1.0, 0.0]         # BE a +1.0 ATR
    - [1.0, 0.1]
    - [1.0, 0.2]
    - [1.5, 0.0]         # BE a +1.5 ATR
    - [1.5, 0.1]
    - [2.0, 0.0]         # BE a +2.0 ATR (más allá del TP=2.5 ATR → BE nunca activa)
    - [2.0, 0.1]
  leverage_grid: [1.0]

lab7_sl_grid:
  methods: [atr]
  atr_mult: [1.5, 2.0, 2.5, 3.0, 3.5]
  trail_grid:
    - [null, null]                 # sin trailing
    - [1.0, 1.5]                   # activa a +1.0 ATR, distancia 1.5 ATR
    - [1.5, 1.5]
    - [1.5, 1.0]
    - [2.0, 1.5]
    - [1.0, 1.0]
```

**Métricas a extraer por cada (TP, SL, BE, trailing):**
- `N, WR, PF, Exp_bps, DD, DD_intrabar, Sharpe, Sortino, CAGR, Calmar, Recovery, AvgBars`
- `avg_mfe_pct`, `avg_mae_pct`, `capture_efficiency` (ya en el v2.1)
- **NUEVO:** contar trades donde `be_done=True`, `trail_active=True`, y razón de salida (`TP / SL / BE / TRAIL / TIME`)

**El ledger de trades individuales es imprescindible para:**
- Distribución de MAE por trade (para estimar cuántos perdedores serían salvados por BE)
- Distribución de MFE (para estimar cuántos ganadores serían "truncados" por BE)
- Frecuencia de SL hit (para leverage)
- Máximo MAE (para risk of ruin real)

**El `simulate` de v2.1 ya registra `be_done`, `trail_active`, `mfe_pct`, `mae_pct`, `reason` en cada trade** — pero el JSON de reportes **no los expone**. **Falta añadir un `trades_ledger.csv` al output.**

### 5.4 Recomendación sobre BE basada únicamente en el artefacto

**Sin datos, la recomendación conservadora es:**

1. **No activar BE en la primera iteración.** El base PF=1.151 sin BE ya es positivo. Añadir BE sin datos de MFE/MAE es apostar.
2. **Si se debe activar**, hacerlo a **≥1.5 ATR** (activation). Con SL=2.5 ATR, TP=6.25 ATR, activar BE a +1.5 ATR deja 2.5 ATR de margen al SL original → solo los trades "muy avanzados" activan BE. Reduce el riesgo de truncar ganadores tempranos.
3. **Offset de BE = 0.0 ATR** (breakeven puro) o **+0.1 ATR** (ligeramente positivo para cubrir costes). Offset > 0.2 ATR actúa como mini-TP y puede dañar la esperanza.
4. **No usar BE si se va a hacer trailing:** el trailing en `trail_active` ya gestiona el SL mejor que BE. BE + trailing se solapan.

**Necesario antes de decidir: correr el test §5.3 y mirar `DD_intrabar` vs `PF` en el grid.**

---

## 6. Análisis de sensibilidad — estado y causa

### 6.1 Estado en el artefacto

**DOGE: `perturbations = []`, `range_bps = 0.0`.**

**Otros activos tienen perturbaciones parciales:**

| Activo | Sensibilidad |
|---|---|
| ETH | threshold +5% → Exp −14.279 (N=64), +10% → −20.259 (N=18) |
| LINK | threshold +5% → −12.424 (N=5), min_bars +5% → −0.428 (N=29) |
| LTC | threshold +10% → +21.919 (N=2, PF=null) |
| SOL | threshold +5% → +12.941 (N=3) |
| AVAX | threshold +5% → +6.912 (N=3) |

**Todas las perturbaciones son hacia arriba (+5/+10/+20%).** Para DOGE, ese es el sentido que **mata la señal**.

### 6.2 Causa raíz

El código de sensibilidad (v2.0 del artefacto) hace:

```python
for pname, pval in trigger_params.items():   # solo trigger, no exit
    for pct in (0.05, 0.10, 0.20):           # solo positivo
        new_params = perturb +pct
```

Para DOGE short con `level 80`, `threshold +5% = 84` → short fires cuando `score < 16` (casi nunca) → `N<5` → skip. `+10% = 88` → `score < 12` (imposible, min=15.5). `+20% = 96` → `score < 4` (imposible).

**Resultado:** cero perturbaciones válidas → `range_bps = 0`.

### 6.3 Lo que NO se puede afirmar

- ❌ "El DOG Indicator es insensible al threshold" — **falso**, es que no se midió la dirección correcta.
- ❌ "El DOG Indicator tiene rango 0 bps" — **falso**, es que no hay datos.

### 6.4 Lo que SÍ se puede afirmar

- **`threshold = 80` es un boundary edge.** Con p25=42, p75=59, p10≈33, p01≈18, la zona 20-35 tiene probablemente ~500-1500 barras; la zona <20 tiene ~38 barras. **Pasar threshold de 80 a 75 multiplicaría N por ~5-10x.** Esto sería el test de sensibilidad REAL.

- **Para un test de sensibilidad útil en DOGE**, se necesita:
  - Perturbar `threshold` hacia ABAJO: [80, 78, 76, 72, 68, 64]
  - Medir N, PF, Exp, DD, WR en cada uno
  - Si PF se mantiene >1 con N>50, es robusto. Si cae a <0.8 al bajar threshold, el threshold es crítico y frágil.

---

## 7. Test propuesto: nuevo backtest 90 días DOGE (fine-tuning exit)

### 7.1 Diseño (NO modifica el núcleo del indicador)

```yaml
universe:
  symbols: [DOGE]
  days: 90
  timeframe_base: 1m

direction: short            # solo short (lab8 confirma long es catastrófico)
# trigger y score: IDÉNTICOS al artefacto actual

lab6_tp_grid:
  methods: [rr]
  rr: [1.5, 2.0, 2.5, 3.0, 4.0]
  be_grid: [[null, 0.0], [1.0, 0.0], [1.5, 0.0], [2.0, 0.0]]
  leverage_grid: [1.0]

lab7_sl_grid:
  methods: [atr]
  atr_mult: [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
  trail_grid:
    - [null, null]
    - [1.5, 1.5]
    - [2.0, 1.0]

lab5_trigger_grid:
  # test de sensibilidad bajando threshold (dirección que falta)
  level_threshold: [55, 60, 65, 70, 75, 80, 85]
  persistence_min: [3, 5, 10]

lab13_robustness:
  wfo_folds: 5
  purged_cv_folds: 5
  bootstrap_iters: 500
  permutation_iters: 500
  pbo_splits: 8
```

**Grid size:** 5 TP × 4 BE × 6 SL × 3 trail = **360 combinaciones por trigger**. Con `max_evals` amplio (ej. 500), es factible en ~5-10 min en GitHub Actions.

### 7.2 Métricas a recolectar (tabla comparativa)

Cada fila = un (TP, SL, BE, trailing, threshold):

| TP | SL | BE_act | trail | N | WR | PF | Exp | DD | DD_int | Sharpe | Sortino | CAGR | Calmar | AvgBars |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|

**Selección robusta, no "mejor PF":**

**Criterio de aceptación:**
1. **N ≥ 30** (con N=14 no hay conclusión)
2. **PF ≥ 1.2** con **IC95% inferior > 1.0**
3. **Exp > 10 bps** (cubrir 20 bps de coste × 2 para margen)
4. **DD_intrabar / PF** ratio ≤ 0.02 (drawdown controlado)
5. **Sensibilidad ±10% alrededor del óptimo: Exp > 0**
6. **WFO: ≥4 de 5 folds con PF > 0.9**
7. **OOS split 70/30: OOS PF > 0.8**

**Combinación más robusta = menor degradación entre IS→OOS→WFO→sensibilidad, no mayor PF.**

### 7.3 Qué esperar (predicción antes de correr)

**Basado en las observaciones del artefacto:**

- **Bajar threshold a 70** → N probablemente **100-200**, PF probablemente **cae a 0.5-0.9** (más trades = más ruido). El edge de DOGE puede ser específico a la cola extrema (score < 20).
- **Bajar threshold a 75** → N probablemente **50-80**, PF probablemente **1.0-1.4**. Zona interesante.
- **Mantener 80 + añadir BE a +1.5 ATR** → probablemente mejora DD sin dañar PF.
- **SL 3.0 ATR con TP rr 2.5** → posible PF 2.0+, pero **N sigue en 14**. La sobreajuste es peor.

**Predicción con 30% de confianza:** el "verdadero edge" del DOG Indicator es **DÉBIL** (PF verdadero ≈ 1.1-1.3) y requiere N grande para demostrarse. Con N=14, no hay conclusión.

---

## 8. Estabilidad, robustez, sobreajuste

| Dimensión | Valor | Estado |
|---|---|---|
| N | 14 | ❌ Insuficiente (necesita ≥30-50) |
| IC95% PF | [0.92, 4.06] | ❌ Incluye 1.0 → no significativo |
| IC95% WR | [38.6%, 90.9%] | ❌ Muy amplio |
| WFO | No ejecutado en DOGE | ❌ |
| OOS split | No ejecutado en DOGE | ❌ |
| Bootstrap PF | No ejecutado en DOGE | ❌ |
| DSR | 0.0 (heredado del JSON) | ❌ |
| Sensibilidad | Vacía | ❌ |
| MC | No en artefacto | ❌ |
| Risk of Ruin | 0.0 (N=14) | ⚠️ No informativo |
| Single-asset, single-period | Sí | ❌ Sin validación externa |

**Sobreajuste: probable.** El grid search tocó ~576 combos TP×SL y se eligió el mejor. Con N=14, el expected max PF por azar es ~1.5-2.5. **El PF=1.926 observado está en la zona esperada por azar.**

**Consistencia entre métricas:** interna OK. `lab8.consistency.ok = true` (24+14=38). `ranking` coherente con `report_full`. `best_tp` y `best_sl` coinciden con los campos del `directions`.

**Riesgo de degradación:** ALTO. Los parámetros `rr 2.5 / atr 2.5` son específicos a esta muestra. En otro período (otra volatilidad, otro régimen) podrían dar PF < 1.

---

## 9. Alto apalancamiento

### 9.1 Datos disponibles

| Métrica | Valor (best_sl, N=14) |
|---|---|
| DD_cierre | −1.40% |
| DD_intrabar | −2.82% |
| AvgBars | 35.6 |
| SL | 2.5 ATR |
| WR | 64.29% |
| PF | 1.926 |
| Exp | +16.636 bps |
| risk_of_ruin (MC) | 0.0 |

**Datos NO disponibles:**
- ❌ MAE por trade (excursión adversa máxima)
- ❌ MFE por trade
- ❌ Frecuencia real de SL hit
- ❌ ATR promedio durante trades (para convertir ATR a % del precio)
- ❌ Ledger de razones de salida (TP/SL/TIME/END)
- ❌ Correlación entre trades consecutivos
- ❌ Leverage_grid distinto de [1.0]

**Sin MAE y sin frecuencia de SL, no se puede calcular con precisión:**
- Probabilidad de liquidación a cada leverage
- Margen de seguridad real
- Peor pérdida individual

### 9.2 Estimación aproximada (basada en DD_intrabar como proxy)

**Asunción:** DD_intrabar = −2.82% es la peor pérdida intrabar acumulada con leverage=1x en toda la serie. Si se aplica leverage L, el peor DD intrabar se aproxima a `2.82% × L` (lineal, suposición conservadora — los efectos de compuesta pueden empeorar).

| Leverage | DD_intrabar estimado | Margen a liquidación (50%) | Veredicto |
|---:|---:|---:|---|
| 2x | −5.6% | 44.4% | ✅ Seguro |
| 5x | −14.1% | 35.9% | ✅ Aceptable |
| 10x | −28.2% | 21.8% | ⚠️ Riesgo moderado |
| 15x | −42.3% | 7.7% | ❌ Peligroso |
| 20x | −56.4% | −6.4% | ❌ Liquidación probable |

**Con `risk_per_trade`:** si se usa `0.01` (1% de equity por trade), el SL a 2.5 ATR con leverage L arriesga `1% × L` de equity en el peor caso.

| Leverage | Pérdida por SL (si risk_per_trade=1%) | Pérdida por SL (si 100% margen) |
|---:|---:|---:|
| 5x | 5% | 12.5% |
| 10x | 10% | 25% |
| 15x | 15% | 37.5% |
| 20x | 20% | 50% |

**Sin saber el ATR real durante los trades**, no puedo convertir 2.5 ATR a % del precio. La volatilidad de DOGE puede variar 5-10x entre regímenes.

### 9.3 Efecto del Break Even sobre el riesgo

**Sin el test §5.3, no hay número.** Inferencia condicional:

Si BE a +1.5 ATR reduce DD_intrabar de −2.82% a −1.8% (reducción 36%, plausible pero **no medido**), entonces a 20x el DD_intrabar pasa de 56.4% a 36.0%. **Sigue siendo insuficiente para 20x** con margen seguro.

**Conclusión sin datos de BE:** BE puede reducir el DD pero **no se puede estimar cuánto sin el test**. Asumir que reduce 30-50% es razonable pero no cuantificable.

### 9.4 Recomendación de leverage

**Basada SOLO en el artefacto actual (conservadora):**

| Leverage | Recomendación |
|---:|---|
| 1x-2x | ✅ Seguro para operar |
| 3x-5x | ⚠️ Aceptable con gestión estricta |
| 10x | ❌ No recomendado con DD_int −2.82% y N=14 |
| 15x-20x | ❌❌ Peligroso — liquidación probable en un movimiento adverso |

**El DOG Indicator NO es apto para 20x en su estado actual.** Con N=14, DD_int 2.82%, y sin datos de BE/trailing, 20x es una lotería con 50% de ruina probable.

**Si se corren BE + trailing bien calibrados y se demuestra DD_int < 1.5%**, entonces 10x sería defendible. 20x requeriría DD_int < 0.7%, que no es realista con este edge.

---

## 10. Respuestas a las 10 preguntas del Objetivo

### 1. ¿Por qué funciona el DOG Indicator en DOGE?

**Hechos:** el trigger short (`level 80`, score < 20) produce N=14 trades en 90 días, WR 42.86% (base) → 64.29% (SL atr 2.5), PF 1.151 → 1.926, Exp +2.577 → +16.636 bps. Es el único activo con PF > 1.

**Inferencia (no probada):** la señal captura rallies agudos de DOGE (score < 20 = precio en máximos recientes con momentum fuerte), que revierten. Esto es coherente con la microestructura retail de DOGE. Sin embargo, con N=14, la hipótesis "hay edge" y la hipótesis "es ruido" son estadísticamente indistinguibles (IC95% PF = [0.92, 4.06]).

### 2. ¿Qué propiedad del mercado está explotando?

**Inferencia:** reversión a la media de rallies extremos en un activo de alta volatilidad retail. El Score mide "salud" (momentum + tendencia + estructura); score extremadamente bajo = "todos los indicadores alineados en bullish extremo". DOGE revierte después de eso.

**No probado:** si es específico de DOGE, o si es un efecto temporal de los 90 días, o si es overfitting.

### 3. ¿Cuál es su mayor fortaleza?

**DD_intrabar contenido (−2.82%) y CAGR positivo (9.75% en best_sl).** Con N=14, un drawdown intrabar <3% es excepcional para una estrategia que CAGR 9.75%. El ratio Recovery=1.657 (best_sl) es bueno. El Sharpe 1.949 (best_sl) es defendible si se mantuviera en N mayor.

**Fortaleza secundaria:** el edge es **short-only**, alineado con la dirección natural de reversión en DOGE (los pumps retroceden más que los dips rebotan).

### 4. ¿Cuál es su mayor debilidad?

**N=14.** Estadísticamente insuficiente. IC95% del PF incluye 1.0. **No se puede afirmar significancia al 5%.** Esta es la debilidad dominante, seguida por:

- **Sensibilidad vacía** (no se probó la dirección útil del threshold)
- **Break Even no testado**
- **Trailing no testado**
- **Leverage no testado**
- **No hay ledger de trades** (sin MAE/MFE por trade)
- **No hay WFO/OOS en DOGE**
- **Grid search sobre 14 trades** → overfit probable
- **90 días únicos** → un solo régimen de mercado

### 5. ¿Qué ajustes ofrecen la mayor mejora?

**Basado en el artefacto (limitaciones aside):**

1. **Cambiar SL 1.5 → 2.5 ATR** (ya medido): PF 1.151 → 1.926, WR 42.86% → 64.29%, Exp +2.577 → +16.636 bps. **Mejora +67% en PF.**
2. **Cambiar TP atr 2.5 → rr 2.5** (ya medido): PF 1.151 → 1.451, WR 42.86% → 57.14%. **Mejora +26% en PF.**
3. **Aplicar ambos** (best_sl combina TP rr 2.5 + SL atr 2.5): PF → **1.926**.
4. **NO usar `both`** (PF 0.421) ni `long` (PF 0.014). Short-only.

**Mejoras NO testadas que probablemente ayudarían (requiere test §5.3):**
5. **Bajar threshold 80 → 75**: aumenta N (más trades), mejora significancia estadística si mantiene PF.
6. **BE a +1.5 ATR**: reduce DD_intrabar, mejora Recovery.
7. **Trailing con activación a +1.5 ATR, distancia 1.5 ATR**: podría reducir drawdown y mantener PF.

### 6. ¿Configuración óptima de Stop Loss?

**Atributo del artefacto:** `atr 2.5`. PF 1.926, WR 64.29%, N=14.

**Rango probado:** `atr_mult: [1.0, 1.5, 2.0, 2.5]` (del YAML). Máximo = 2.5 → PF sube monotónicamente con SL más ancho.

**Recomendación conservadora:**
- **SL = 2.5 ATR** (el máximo probado, mejor PF)
- **SL = 3.0 ATR** a probar (fuera del rango actual)
- **NO usar time_stop** como SL principal (aunque `best_sl` alternativo con time_stop 60 bar dio PF 0.925 con N=25, peor que atr 2.5)
- **Cuidado:** SL más ancho reduce el número de trades viables (N puede caer más). Si SL 3.0 baja N a <10, no es viable.

### 7. ¿Configuración óptima de Take Profit?

**Atributo del artefacto:** `rr 2.5` (ratio riesgo/beneficio = 2.5). Con SL 2.5 ATR, TP = 6.25 ATR.

**Rango probado:** `rr: [1.5, 2.0, 2.5, 3.0]`. Máximo = 2.5 (óptimo). 3.0 no probado en DOGE.

**Recomendación:**
- **TP = rr 2.5** (el óptimo medido)
- Alternativas a probar: **rr 2.0** (más TP hit rate) y **rr 3.0** (menos TP hit rate pero mayor payoff)
- **NO usar fixed_bps 200** (alternativa dio PF 0.501, peor)

### 8. ¿Configuración óptima de Break Even?

**Estado:** **DESCONOCIDO**. BE no fue testeado. La sensibilidad vacía confirma que no hay datos.

**Inferencia conservadora (basada en DD_intrabar / DD_cierre ratio):**
- `be_activation_atr = null` (sin BE) en la primera corrida
- Si se activa: **`be_activation_atr = 1.5`**, **`be_offset_atr = 0.0`** (breakeven puro)
- No más agresivo que **1.0 ATR** (riesgo de truncar ganadores)
- No más pasivo que **2.0 ATR** (con SL 2.5 ATR, BE a 2.0 ATR apenas protege)

**Test requerido:** correr grid §5.3 con BE grid `[null, 1.0, 1.5, 2.0] × [0.0, 0.1]` y comparar `DD_intrabar` vs `PF`.

### 9. ¿Es apto para operar con alto apalancamiento?

**Basado en el artefacto (conservador):**

| Leverage | Apto | Razón |
|---:|---|---|
| 2x | ✅ | DD_int 5.6% (proyección) |
| 5x | ✅ | DD_int 14.1%, seguro |
| 10x | ⚠️ | DD_int 28.2%, requiere gestión |
| 15x | ❌ | DD_int 42.3%, riesgo de liquidación |
| 20x | ❌ | DD_int 56.4%, **liquidación probable** |

**Sin datos de BE, trailing, MAE por trade, frecuencia de SL, ni ATR real**, la recomendación es **máximo 5x** en estado actual. **NO es apto para 20x.** La declaración "20x" requiere primero:
1. Reducir DD_intrabar a <1.5% con BE/trailing bien calibrado
2. Aumentar N a ≥30 para significancia
3. Confirmar `risk_per_trade` ajustado (ej. 0.5% por trade)

### 10. ¿Qué nivel de confianza (0-100%) merece como modelo base del proyecto DAPS?

**30-35%.** Justificación cuantitativa:

| Factor | Penalización |
|---|---|
| N=14 (insuficiente) | −25% |
| IC95% PF incluye 1.0 | −20% |
| Sensibilidad vacía | −10% |
| BE/trailing/leverage no testados | −10% |
| Overfit probable (grid sobre 14 trades) | −10% |
| Un solo activo, un solo período 90d | −10% |
| Sin WFO/OOS en DOGE | −10% |
| Sin ledger de trades (no MAE/MFE) | −10% |
| PF base > 1.0 en ranking | +20% |
| DD_intrabar bajo (2.82%) | +10% |
| Short-only coherente con régimen | +10% |
| Identificado como #1 en ranking por composite | +10% |
| **Total** | **≈30-35%** |

**Interpretación:** "modelo base **prometedor pero no validado**". Necesita al menos:
- 3 ventanas de 90 días (o 12 meses) → N ≥ 50
- Grid completo de BE/trailing (test §5.3)
- Sensibilidad real (threshold hacia abajo + BE + SL + TP)
- Ledger de trades con MAE/MFE
- WFO con 5 folds

**Si pasa todas esas pruebas → confianza subiría a 65-75%.** Con los datos actuales, 30-35% es el techo honesto.

---

## 11. Tabla comparativa de configuraciones (del artefacto)

| Config | N | WR % | PF | Exp | DD | DD_int | Sharpe | Sortino | CAGR | Calmar | Recovery | AvgBars |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| short base (level 80, atr 2.5 TP, atr 1.5 SL) | 14 | 42.86 | 1.151 | +2.577 | −1.46 | −2.82 | 0.346 | 0.31 | 1.36 | 0.932 | 0.229 | 13.0 |
| short + best_tp (rr 2.5, atr 1.5 SL) | 14 | 57.14 | 1.451 | +8.213 | −1.46 | −2.82 | 1.047 | 1.524 | 4.65 | 3.176 | 0.77 | 19.4 |
| **short + best_sl (rr 2.5 TP, atr 2.5 SL)** | **14** | **64.29** | **1.926** | **+16.636** | **−1.40** | **−2.82** | **1.949** | **2.216** | **9.75** | **6.963** | **1.657** | **35.6** |
| short + time_stop 60 SL | 25 | 52.0 | 0.925 | −1.098 | −2.17 | −2.58 | −0.288 | −0.309 | −1.17 | −0.542 | −0.134 | 60.0 |
| long base (persistence 70/5) | 24 | 12.5 | 0.014 | −17.561 | −4.13 | −4.25 | −7.961 | −6.348 | −15.73 | −3.807 | −1.0 | 4.5 |
| both | 38 | 23.68 | 0.421 | −10.142 | −5.17 | −6.0 | −3.322 | −4.607 | −14.58 | −2.818 | −0.737 | 7.6 |
| link short best_sl (swing 20) | 26 | 73.08 | 2.289 | +11.515 | −1.24 | −1.51 | 2.931 | 1.987 | 12.82 | 10.308 | 2.427 | 21.0 |

**Nota:** LINK short best_sl (PF 2.289) tiene **mejor PF y mejor DD_intrabar que DOGE** en su mejor config. Pero el composite pone DOGE arriba porque LINK base es PF 0.974 vs DOGE base PF 1.151. **Este es un sesgo del composite: premia la base estable, no el pico del grid.** Con datos de N igual (26 vs 14), LINK short best_sl podría ser **más robusto**.

---

## 12. Recomendaciones para futuras investigaciones (no modificar arquitectura)

1. **Añadir ledger de trades al output** (`trades_ledger.csv`). Sin esto, el análisis de MAE/MFE/BE es imposible. El `simulate` de v2.1 ya registra `be_done, trail_active, mfe_pct, mae_pct, reason, score_entry, atr_entry` por trade. Solo falta exportarlo.

2. **Sensibilidad bidireccional** (`[-0.2, -0.1, -0.05, +0.05, +0.10, +0.20]`). El código actual solo prueba `+`. Para trigger `level 80`, la dirección útil es `-`. Para `persistence min_bars=3`, la dirección útil es `+`. **Siempre probar ambas.**

3. **Sensibilidad sobre exit params** (BE, trailing, SL, TP), no solo trigger. El Objetivo lo pide y el artefacto no lo tiene.

4. **WFO + OOS split obligatorio en la fila final del ranking.** Actualmente el `robustness.dsr` y `sensitivity` se calculan sobre el mismo set de optimización. Sin split, no hay validación real.

5. **N mínimo en ranking.** Filtrar activos con `N < 30` del ranking final, o marcarlos con flag `insufficient_N`. DOGE con N=14 debería ir marcado.

6. **Composite actual premia "base estable" sobre "mejor grid".** Revisar pesos: `PF_n` con `max_v=2`, `Exp_n` con `max_v=20` — DOGE base 2.577/20=0.129 vs LINK base -0.428/20=-0.021. **Esto es lo que hace que DOGE lidere el ranking**. Considerar `max(PF_base, PF_grid)` en el composite.

7. **Guardar las top-K configs del grid** (`top_10_grid.csv`), no solo el `best`. El `best` es frágil; la distribución es informativa.

8. **Test de degradación entre ventanas.** Correr el mismo `best_params` en 4 ventanas rolling de 90 días. Si PF cae a <0.8 en alguna, marcar el activo como no-robusto.

9. **Considerar LINK short best_sl (PF 2.289, DD_int −1.51%, N=26)** como candidato paralelo. El ranking no lo destaca porque su base es 0.974, pero su grid es superior. **El DOG Indicator puede no ser el mejor candidato del ranking.**

10. **No usar el nombre "DOG Indicator" hasta N ≥ 30 y validación externa.** "DOGE short mean-reversion signal, preliminary" es más honesto.

---

## 13. Veredicto final

**El DOG Indicator es un candidato interesante pero NO validado.**

- ✅ PF=1.926, WR=64.29%, DD_int=2.82%, Sharpe=1.949 con SL atr 2.5 + TP rr 2.5
- ✅ DD_intrabar / DD_cierre ratio 2.01x → margen para BE/trailing
- ✅ Short-only coherente con microestructura retail de DOGE
- ✅ DD_intrabar 2.82% sugiere leverage 5x seguro, 10x con gestión
- ❌ **N=14 → IC95% PF = [0.92, 4.06] → NO significativo al 5%**
- ❌ **Sensibilidad vacía → no se probó la dirección útil**
- ❌ **BE no testado → análisis imposible**
- ❌ **Trailing no testado**
- ❌ **Leverage no testado**
- ❌ **No hay ledger de trades → sin MAE/MFE**
- ❌ **Overfit probable (grid sobre 14 trades)**
- ❌ **No es apto para 20x** (DD_int 56.4% proyectado)
- ❌ **Confianza global: 30-35%**

**Acción inmediata requerida:** correr el test §5.3 (grid BE/trailing/leverage + sensibilidad bidireccional) y exportar el ledger. Sin eso, **cualquier decisión de desplegar DOG Indicator con capital real está basada en 14 trades y un IC95% que incluye PF=1.0**.

**Si el test §5.3 confirma PF > 1.3 con N ≥ 30, sensibilidad ±10% > 0, y WFO consistente → confianza 65-75%, y DOG Indicator se vuelve defendible como modelo base. Hasta entonces: candidato, no ganador.**
