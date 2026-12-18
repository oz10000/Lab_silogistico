## `Obtain.md` — Guía oficial del flujo operativo vigente

A continuación se entrega el contenido completo del archivo `Obtain.md`. Está construido exclusivamente sobre los componentes que participan en el flujo operativo actual del repositorio `oz10000/Lab_silogistico`, verificado mediante los archivos crudos y los workflows activos.

---

# Obtain.md — DAPS INFINITY Ω

## Índice

1. [Objetivo del proyecto](#1-objetivo-del-proyecto)  
2. [Arquitectura](#2-arquitectura)  
3. [Workflow principal](#3-workflow-principal)  
4. [Scripts Python](#4-scripts-python)  
5. [Score Lab 2.0 B (DAPS INFINITY Ω)](#5-score-lab-20-b-daps-infinity-ω)  
6. [Scanner operativo](#6-scanner-operativo)  
7. [Flujo completo](#7-flujo-completo)  
8. [Activos: Top 10 vs Top 20](#8-activos-top-10-vs-top-20)  
9. [Resultados esperados](#9-resultados-esperados)  
10. [Código matemático (conceptual)](#10-código-matemático-conceptual)  
11. [Dependencias](#11-dependencias)  
12. [Archivos indispensables](#12-archivos-indispensables)  
13. [Guía rápida](#13-guía-rápida)  
14. [Observaciones finales](#14-observaciones-finales)  

---

## 1. Objetivo del proyecto

El proyecto **DAPS INFINITY Ω** es un sistema de investigación cuantitativa que busca identificar activos cripto cuyo comportamiento sea estadísticamente predecible mediante un **Score matemático propio** (no un indicador técnico clásico). El flujo:

1. Descarga velas de 1 minuto de múltiples exchanges (OKX, Binance, Bybit).
2. Calcula un Score por activo, normalizado en \([0, 100]\).
3. Optimiza parámetros de operación (trigger, TP, SL, Break Even, Trailing, leverage) de forma **independiente por activo y por dirección (LONG / SHORT)**.
4. Valida la robustez estadística (Walk‑Forward, Out‑of‑Sample, Monte Carlo, bootstrap, DSR).
5. Genera un ranking de activos “aprobados”.
6. Produce señales operativas (scanner) usando los parámetros óptimos encontrados.

El objetivo final no es maximizar el Profit Factor bruto, sino **encontrar activos donde el edge sea reproducible, estable y resistente al sobreajuste**.

---

## 2. Arquitectura

El repositorio se organiza en tres capas operativas:

| Capa | Componente | Rol |
|------|------------|-----|
| **Orquestación** | `.github/workflows/daps_infinity_ci.yml` | Ejecuta el laboratorio en GitHub Actions |
| **Motor de análisis** | `daps_infinity.py` | Backtester + optimizador + validador + generador de reportes |
| **Configuración** | `daps_infinity.yml` | Parámetros de Score, costes, grids de optimización, ranking |
| **Dependencias** | `requirements.txt` | numpy, pandas, requests, pyyaml (scipy opcional) |

Todo el flujo es **single‑file**: `daps_infinity.py` contiene la lógica completa. No hay módulos externos propios que importar.

> **Nota sobre archivos históricos:** en el repositorio coexisten `score_lab.py`, `score_lab.yml`, `score_lab_ci.yml`, `backtester_inteligente_2_0.py` y `backtester_inteligente_2_0.yml`. Corresponden a versiones anteriores o experimentales. **El flujo vigente es el que usa `daps_infinity.py` + `daps_infinity.yml` + `daps_infinity_ci.yml`.**

---

## 3. Workflow principal

### 3.1 `daps_infinity_ci.yml`

| Atributo | Valor |
|----------|-------|
| **Nombre exacto** | `.github/workflows/daps_infinity_ci.yml` |
| **Función** | CI/CD del laboratorio DAPS INFINITY Ω |
| **Disparadores** | `workflow_dispatch` (manual), `push` a `main`, `pull_request` a `main` (solo cuando cambian `daps_infinity.py`, `daps_infinity.yml`, `requirements.txt` o el propio workflow) |
| **Script que activa** | `python daps_infinity.py --config daps_infinity.yml --days <N> [--symbols <lista>]` |
| **Archivos que genera** | `experiments/daps_infinity/report_full.json`, `global_summary.json`, `asset_<SYM>.json`, `ranking.csv`, `report.md` |
| **Artefactos** | `daps-infinity-<run_id>` (directorio `experiments/daps_infinity/`), `daps-infinity-config-<run_id>` (`daps_infinity.yml`), `daps-infinity-cache-<run_id>` (`cache/`) |
| **Resultados que entrega** | Ranking global de activos, métricas por activo y por dirección, nombre del indicador ganador (`indicator_name`) |

**Parámetros de entrada (workflow_dispatch):**

| Input | Default | Descripción |
|-------|---------|-------------|
| `symbols` | `""` (vacío) | Lista separada por comas. Vacío ⇒ auto Top 20 por volumen |
| `days` | `90` | Días de velas 1m a descargar |
| `config` | `daps_infinity.yml` | Path del YAML de configuración |
| `quick` | `0` | Si `1`, reduce `days` a 7 para pruebas rápidas |

**Pasos internos:**

1. `Checkout`
2. `Verify project files` (verifica existencia de `daps_infinity.py` y `daps_infinity.yml`)
3. `Setup Python 3.11`
4. `Install dependencies` (usa `requirements.txt`)
5. `Compute cache key` + `Cache velas` (cachea `cache/` entre runs)
6. `Self-test` (`python daps_infinity.py --test`)
7. `Run DAPS Infinity` (ejecución real)
8. `List artifacts`
9. `Upload lab artifacts`
10. `Upload config snapshot`
11. `Upload cache`
12. `Write job summary` (muestra ranking top 10 en la UI de GitHub)

### 3.2 Workflows obsoletos (no usar)

| Archivo | Estado | Motivo |
|---------|--------|--------|
| `.github/workflows/score_lab_ci.yml` | **Obsoleto** | Ejecuta `score_lab.py` / `score_lab.yml` (versión v2 anterior). Reemplazado por `daps_infinity_ci.yml` |
| `.github/workflows/backtester_inteligente_2_0.yml` | **Experimental** | Ejecuta `backtester_inteligente_2_0.py` (arquitectura M0–M9). No forma parte del flujo operativo actual |

---

## 4. Scripts Python

### 4.1 `daps_infinity.py` (vigente)

| Atributo | Detalle |
|----------|---------|
| **Nombre** | `daps_infinity.py` |
| **Función** | Backtester, optimizador, validador de robustez y generador de reportes |
| **Entradas** | `--config <yaml>`, `--symbols <csv>`, `--days <int>`, `--test` |
| **Salidas** | Directorio `experiments/daps_infinity/` con JSON, CSV y Markdown |
| **Relación con YAML** | Lee `daps_infinity.yml`; el workflow `daps_infinity_ci.yml` lo invoca |
| **Archivos generados** | Ver tabla del §3.1 |

**Flujo interno de `daps_infinity.py`:**

1. **Carga de datos** — `load_universe()` intenta OKX → Binance → Bybit con fallback.
2. **Cálculo del Score** — `compute_score()` aplica 5 componentes (momentum, trend, volume, weakness, structure) normalizados vía z‑score rolling y `tanh`.
3. **Filtros** — `build_filters()` genera máscaras booleanas por hora, día de semana, percentil de volatilidad y régimen de tendencia.
4. **Generación de señales** — `generate_signals()` para triggers: `level`, `slope`, `acceleration`, `ema_cross`, `persistence`, `compression`, `expansion`.
5. **Simulación** — `simulate()` ejecuta operaciones con TP/SL/BE/Trailing/leverage, entrando en `open[i+1]` tras señal en `close[i]`, con SL antes de TP en la misma vela.
6. **Métricas** — `compute_trade_metrics()` + `compute_equity_metrics()` (PF, WR, Expectancy, DD, DD_intrabar, Sharpe, Sortino, CAGR, Calmar, Recovery, Ulcer, SQN, MFE/MAE, trades/hora, PnL por hora/día/semana/mes).
7. **Optimización** — `optimize_direction()` ejecuta:
   - Grid search sobre trigger + TP + SL + BE + trailing + leverage (`grid_search`)
   - Refinamiento bayesiano ligero (`bayesian_lite`)
   - Walk‑Forward (`walk_forward`)
   - Out‑of‑Sample (`out_of_sample`)
   - Sensibilidad ±20% (`sensitivity`)
   - Robustez (`robustness`: bootstrap PF, t‑test, DSR)
   - Monte Carlo (`monte_carlo`)
   - Riesgo de ruina (`compute_risk_of_ruin`)
8. **Ranking** — `build_ranking()` puntúa cada activo con un `composite` que pondera PF, Expectancy, Sharpe, Sortino, DSR e IC.
9. **Naming del indicador** — `identify_indicator_name()`: si el activo #1 es XRP ⇒ “XRP Indicator”; si es BTC ⇒ “BTC Indicator”; si es otro ⇒ “`<SYM>` Indicator”.
10. **Reportes** — `generate_reports()` escribe JSON/CSV/MD.

### 4.2 `score_lab.py` (obsoleto)

| Atributo | Detalle |
|----------|---------|
| **Nombre** | `score_lab.py` |
| **Función** | Versión v2 anterior del laboratorio (sin correcciones de short‑bug, ejecución a close, etc.) |
| **Estado** | **Reemplazado por `daps_infinity.py`**. No debe usarse en el flujo operativo |
| **Relación con YAML** | Usaba `score_lab.yml` |

### 4.3 `backtester_inteligente_2_0.py` (experimental)

| Atributo | Detalle |
|----------|---------|
| **Nombre** | `backtester_inteligente_2_0.py` |
| **Función** | Backtester modular M0–M9 (ontología, evidencia, hipótesis, decisión) |
| **Estado** | **Experimental**. No interviene en el flujo operativo vigente |
| **Relación con YAML** | Usaba `backtester_inteligente_2_0.yml` |

---

## 5. Score Lab 2.0 B (DAPS INFINITY Ω)

“Score Lab 2.0 B” es el **nombre interno del motor implementado en `daps_infinity.py`**. Sus características clave:

| Aspecto | Descripción |
|---------|-------------|
| **Qué analiza** | Velas 1m de N activos, con Score propio \([0,100]\) |
| **Qué optimiza** | Por activo y por dirección: trigger, TP, SL, Break Even (activación + offset), Trailing (activación + distancia), leverage, tamaño de posición, filtros |
| **Qué métricas produce** | Ver §4.1 paso 6 (lista completa) |
| **Cómo genera resultados** | Escribe `experiments/daps_infinity/report_full.json` (todo), `global_summary.json` (ranking + `indicator_name`), `ranking.csv`, y un `asset_<SYM>.json` por activo |

**Separación LONG / SHORT:**  
`lab8_direction` ejecuta `generate_signals` y `simulate` de forma independiente para `long`, `short` y `both`. Nunca mezcla trades de direcciones opuestas. El campo `consistency` verifica que `both.N` esté entre `max(long.N, short.N)` y `long.N + short.N`.

---

## 6. Scanner operativo

No existe un archivo `scanner.py` separado en el flujo vigente. El **scanner** es una **función del propio `daps_infinity.py`**:

- **`scanner_estimation()`** — evalúa baselines de selección de activos (`always_btc`, `all_assets`, `top_3`, `leader_only`) usando los Scores calculados.
- **`generate_signals()`** — es la función que, dado un Score y un trigger + parámetros óptimos, produce señales `+1` (long), `-1` (short) o `0` (sin señal).
- **`simulate()`** — es el motor que convierte señales en operaciones.

**Cómo opera el scanner en producción:**

1. El backtest (`daps_infinity.py`) guarda en `ranking.csv` y `asset_<SYM>.json` los **parámetros óptimos** (`best_params`) por activo y dirección.
2. Un proceso externo (cron, bot, scheduler) debe:
   - Descargar velas 1m recientes del activo aprobado.
   - Calcular el Score con la misma lógica (`compute_score`).
   - Aplicar el trigger óptimo (`generate_signals`) con los parámetros guardados.
   - Si la señal es `+1` o `-1`, ejecutar la orden con el TP/SL/BE/Trailing configurados.

> **Importante:** el repositorio **no incluye** un bucle 24/7 de ejecución de órdenes. El scanner operativo es el **conjunto de funciones** que el usuario debe orquestar con su propio scheduler.

---

## 7. Flujo completo

```
Repositorio (daps_infinity.py + daps_infinity.yml)
        ↓
Workflow YAML (daps_infinity_ci.yml)
        ↓
Descarga de velas (OKX / Binance / Bybit)
        ↓
Cálculo del Score (compute_score)
        ↓
Optimización por activo y dirección (grid + bayesian_lite + WFO + OOS + sensitivity + robustness + MC)
        ↓
Ranking global (composite)
        ↓
Selección de activos aprobados (top del ranking)
        ↓
Parámetros óptimos guardados (best_params)
        ↓
Scanner (generate_signals + simulate con best_params)
        ↓
Señales operativas (long/short)
```

---

## 8. Activos: Top 10 vs Top 20

El sistema maneja dos universos según la configuración:

| Universo | Cómo se obtiene | Dónde se configura | Uso |
|----------|----------------|-------------------|-----|
| **Top 10** | Lista explícita de 10 símbolos (BTC, ETH, SOL, XRP, DOGE, ADA, AVAX, LINK, BNB, LTC) | `daps_infinity.yml` → `universe.symbols` (lista con esos 10) o `score_lab.yml` (versión anterior) | Análisis focalizado en los 10 activos más líquidos |
| **Top 20** | Auto‑generado por volumen 24h quote en OKX+Binance+Bybit | `daps_infinity.yml` → `universe.symbols: []` (vacío) | Análisis amplio; `fetch_top20_symbols()` construye la lista |

**Interpretación:**

- El **Top 10** es útil para monitoreo operativo diario (menos cómputo, activos muy líquidos).
- El **Top 20** es útil para **descubrimiento** de activos con edge no evidente en los majors.
- Ambos usan el mismo motor; solo cambia el universo de entrada.
- El ranking final (`ranking.csv`) indica qué activo tiene el mejor `composite`; si el #1 es XRP ⇒ “XRP Indicator”; si es BTC ⇒ “BTC Indicator”.

---

## 9. Resultados esperados

Tras ejecutar el workflow, el usuario obtiene en `experiments/daps_infinity/`:

| Archivo | Contenido |
|---------|-----------|
| `report_full.json` | Todo el detalle: por activo, por dirección, métricas, WFO, OOS, sensibilidad, robustez, Monte Carlo |
| `global_summary.json` | Resumen global: `ranking`, `indicator_name`, `scanner_estimation`, `n_assets` |
| `asset_<SYM>.json` | Reporte individual por activo (Score stats, métricas, parámetros óptimos) |
| `ranking.csv` | Tabla plana con: `symbol`, `best_direction`, `Exp_bps`, `PF`, `WR`, `Sharpe`, `Sortino`, `DD`, `Calmar`, `CAGR`, `SQN`, `N`, `IC_h1`, `MI`, `DSR`, `composite`, `rank` |
| `report.md` | Informe legible: ranking global, reporte por activo, recomendaciones |

**Información accionable:**

- **Activos aprobados** → top del `ranking.csv` con `composite` más alto.
- **Parámetros óptimos** → `best_params` dentro de `asset_<SYM>.json` → `directions.<long|short>.best_params`.
- **Métricas estadísticas** → `metrics` en el mismo JSON.
- **Configuración recomendada** → la combinación de trigger + TP + SL + BE + trailing + leverage + filtros que produjo el mejor `composite`.
- **Señales validadas** → `generate_signals()` aplicado a datos frescos con esos parámetros.

---

## 10. Código matemático (conceptual)

### 10.1 Cálculo del Score

1. **5 componentes crudos** a partir de OHLCV:
   - `momentum_raw`: combinación de ROC(5,15,30), MACD normalizado por ATR y RSI.
   - `trend_raw`: distancias EMA(9)−EMA(21) y close−EMA(50), normalizadas por ATR.
   - `volume_raw`: diferencia de volumen alcista vs bajista sobre media móvil.
   - `weakness_raw`: distancia al máximo rolling × 20.
   - `structure_raw`: promedio de 3 condiciones binarias (break de low, close < VWAP, close < EMA21).
2. **Normalización z‑score rolling** (ventana 500, mínimo 100):  
   \(z_t = \frac{x_t - \mu_t}{\sigma_t + \epsilon}\)
3. **Transformación a [0,100]:**  
   \(\text{score} = 50 + 50 \cdot \tanh(z \cdot 0.7)\)
4. **Ponderación:** media ponderada de los 5 componentes con pesos configurables (0.20 cada uno por defecto).

### 10.2 Filtros

- **Hora del día:** `hour_allow` (lista de horas permitidas).
- **Día de semana:** `dow_allow`.
- **Volatilidad:** percentil rolling (200) del ATR entre `vol_pct_min` y `vol_pct_max`.
- **Tendencia:** `ema_fast > ema_slow` (up) o `<` (down).

### 10.3 Optimización

- **Grid exhaustivo** sobre combinaciones discretas de trigger + TP + SL + BE + trailing + leverage.
- **Bayesian‑lite:** perturbaciones aleatorias alrededor del mejor punto (±30%) durante N rondas.
- **Walk‑Forward:** divide la serie en folds; evalúa consistencia out‑of‑sample.
- **Out‑of‑Sample:** split 70/30; compara IS vs OOS.
- **Sensibilidad:** perturba cada parámetro ±20% y mide rango de Expectancy.
- **Robustez:** bootstrap PF (percentiles 5/50/95), t‑test contra 0, DSR aproximado.
- **Monte Carlo:** 1000 remuestreos de la secuencia de trades → distribución de equity final y DD.

### 10.4 Generación de señales

Cada trigger produce un array de señales `+1` (long), `-1` (short) o `0`:

- `level`: score > umbral (long) / score < 100−umbral (short).
- `slope`: derivada del score > θ / < −θ.
- `persistence`: score > umbral durante `min_bars` consecutivas.
- `ema_cross`: cruce EMA rápida/lenta del score.
- `compression` / `expansion`: regímenes de baja/alta dispersión del score.

La simulación entra en `open[i+1]` tras señal en `close[i]`, con SL antes que TP en la misma vela (conservador) y aplica comisión + slippage + spread.

---

## 11. Dependencias

Extraídas de `requirements.txt` y de los imports de `daps_infinity.py`:

| Dependencia | Uso |
|-------------|-----|
| `numpy` | Cálculos numéricos, arrays, `tanh`, percentiles |
| `pandas` | Series temporales, rolling, resample, CSV |
| `requests` | Descarga de velas de OKX/Binance/Bybit |
| `pyyaml` | Lectura de `daps_infinity.yml` |
| `scipy` (opcional) | `spearmanr`, `ttest_1samp`. Si falta, se usan implementaciones internas |

Instalación:  
```bash
pip install -r requirements.txt
```

---

## 12. Archivos indispensables

### 12.1 Núcleo operativo (obligatorios)

| Archivo | Rol |
|---------|-----|
| `daps_infinity.py` | Motor completo |
| `daps_infinity.yml` | Configuración del Score, grids, ranking |
| `requirements.txt` | Dependencias |
| `.github/workflows/daps_infinity_ci.yml` | Orquestación CI |

### 12.2 Auxiliares / prescindibles (no forman parte del flujo vigente)

| Archivo | Estado |
|---------|--------|
| `score_lab.py` | **Obsoleto** — reemplazado por `daps_infinity.py` |
| `score_lab.yml` | **Obsoleto** — reemplazado por `daps_infinity.yml` |
| `.github/workflows/score_lab_ci.yml` | **Obsoleto** |
| `backtester_inteligente_2_0.py` | **Experimental** |
| `backtester_inteligente_2_0.yml` | **Experimental** |
| `.github/workflows/backtester_inteligente_2_0.yml` | **Experimental** |
| `# DAPS Ω — Conf.txt` | Documento de notas |
| `Backtest 2.0 V Inteligente.txt` | Documento de notas |
| `Scanner Ideal Lógico Silologico DAPS Ω — Análisis ...` | Documento de notas |
| `cache/` | Generado en runtime (opcional, se recrea) |
| `experiments/` | Generado en runtime |

**Recomendación:** los archivos de la §12.2 pueden archivarse o eliminarse sin afectar el flujo operativo. Si se eliminan, actualizar los `paths:` de los workflows obsoletos o eliminarlos también.

---

## 13. Guía rápida

### Paso 1 — Ejecutar el workflow

1. Ir a **Actions** → **DAPS Infinity Ω — Score Laboratory CI**.
2. Pulsar **Run workflow**.
3. Parámetros:
   - `symbols`: dejar vacío para Top 20 automático, o pegar lista `BTC,ETH,SOL,...` para Top 10.
   - `days`: `90` (o `7` con `quick=1` para prueba).
   - `config`: `daps_infinity.yml`.
   - `quick`: `0` (normal) / `1` (rápido).
4. **Run workflow**.

### Paso 2 — Esperar y descargar artefactos

El job tarda entre 5 y 30 min según universo y días. Al terminar:

1. En la página del run, descargar **`daps-infinity-<run_id>`** (contiene `experiments/daps_infinity/`).
2. Opcionalmente descargar **`daps-infinity-config-<run_id>`** (snapshot del YAML usado).

### Paso 3 — Leer resultados

Abrir `experiments/daps_infinity/ranking.csv`:

```csv
symbol,best_direction,Exp_bps,PF,WR,Sharpe,Sortino,DD,Calmar,CAGR,SQN,N,IC_h1,MI,DSR,composite,rank
ETH,long,-15.258,0.034,12.0,-22.992,-26.882,-3.51,0.0,0.0,0.0,25,0.0224,0.0027,0.0,-0.40178,1
...
```

- **`rank` 1** → activo con mejor `composite`.
- **`indicator_name`** en `global_summary.json` → “XRP Indicator” / “BTC Indicator” / `<SYM> Indicator`.

### Paso 4 — Obtener parámetros óptimos

Abrir `asset_<SYM>.json` → `directions.long.best_params` (o `short`). Ejemplo:

```json
"best_params": {
  "tp_method": "atr", "tp_param": 2.5,
  "sl_method": "atr", "sl_param": 1.5,
  "be_activation_atr": 1.5, "be_offset_atr": 0.1,
  "trailing_activation_atr": 1.5, "trailing_distance_atr": 1.5,
  "leverage": 1.0, "position_size": 1.0
}
```

Y `directions.long.best_trigger`:

```json
{"trigger": "persistence", "params": {"threshold": 70, "min_bars": 10}}
```

### Paso 5 — Operar el scanner

Con esos parámetros, ejecutar en un proceso propio (cron/bot):

1. Descargar velas 1m recientes del activo aprobado.
2. Calcular Score con `compute_score` (misma lógica).
3. Aplicar `generate_signals` con el trigger y parámetros óptimos.
4. Si la última señal es `+1` (long) o `-1` (short), ejecutar orden con TP/SL/BE/Trailing configurados.

> El repositorio **no incluye** un ejecutor de órdenes 24/7; el scanner es el conjunto de funciones que el usuario debe orquestar.

### Paso 6 — Re‑entrenar periódicamente

Repetir el workflow cada 1–4 semanas (o cuando cambie el régimen de mercado) para actualizar parámetros óptimos. El ranking y los parámetros pueden variar con el tiempo; la robustez (WFO, OOS, DSR) indica si el edge persiste.

---

## 14. Observaciones finales

**Sin modificar arquitectura ni nombres de archivo:**

1. **Añadir un `scanner_live.py`** que consuma `experiments/daps_infinity/ranking.csv` y `asset_<SYM>.json` y ejecute el bucle 24/7. Sería un nuevo archivo, no un cambio en el existente.
2. **Programar el workflow** con `schedule:` (cron) en `daps_infinity_ci.yml` para re‑entrenar automáticamente cada semana.
3. **Versionar el YAML** de configuración por régimen de mercado (ej. `daps_infinity_bull.yml`, `daps_infinity_bear.yml`) y seleccionarlo vía input `config`.
4. **Añadir `purged_cv` real** en `robustness()` (actualmente solo DSR/bootstrap/t‑test). El YAML ya tiene campos `purged_cv_folds` y `purged_cv_embargo` que no se usan; implementarlos sería una mejora no disruptiva.
5. **Eliminar los archivos obsoletos** (§12.2) para reducir ruido en el repositorio y evitar confusiones. Si se eliminan, actualizar o eliminar los workflows `score_lab_ci.yml` y `backtester_inteligente_2_0.yml`.
6. **Añadir `pytest`** de regresión para `compute_score` y `simulate` con datos sintéticos, de modo que el self‑test actual (`--test`) se complemente con tests unitarios.

**Limitaciones conocidas del flujo actual:**

- El scanner operativo **no está implementado como proceso 24/7** dentro del repo; el usuario debe orquestarlo.
- El ranking usa `composite` con pesos fijos en `daps_infinity.yml`; no hay optimización meta‑paramétrica de los pesos del ranking.
- La validación robusta (WFO, OOS) es **por activo**; no hay validación cruzada entre activos.
- El “Top 20 automático” depende de la disponibilidad de las APIs de exchanges; si un exchange falla, el fallback puede omitir activos.

---

**Fin de Obtain.md**
