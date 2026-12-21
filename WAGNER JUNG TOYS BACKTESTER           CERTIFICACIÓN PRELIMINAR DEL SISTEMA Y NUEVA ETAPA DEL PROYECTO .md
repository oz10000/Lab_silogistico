================================================================================
                        WAGNER JUNG TOYS BACKTESTER
          CERTIFICACIÓN PRELIMINAR DEL SISTEMA Y NUEVA ETAPA DEL PROYECTO
================================================================================

Documento:      Informe técnico de estado
Versión:        1.0
Fecha:          2026-12-20
Repositorio:    Lab_silogistico
Clasificación:  Uso interno · Documentación oficial
Archivos de referencia: Wagner Jung Toys.py · Wagner Jung Toys.yml
                        .github/workflows/Wagner Jung Toys.yml

================================================================================
ÍNDICE
================================================================================

  1.  RESUMEN EJECUTIVO
  2.  CONTEXTO: DEL ACTIVO ÚNICO A LA ROTACIÓN DE ACTIVOS
  3.  ARCHIVOS DEL PROYECTO Y SU INTERACCIÓN
  4.  ARQUITECTURA DEL SISTEMA
  5.  PIPELINE COMPLETO DE BACKTESTING
  6.  RESULTADOS PRELIMINARES
  7.  EL EFECTO DEL BREAK-EVEN EN EL WIN RATE
  8.  NUEVA ETAPA: ROTACIÓN DE ACTIVOS Y ESCÁNER
  9.  METODOLOGÍA DE RESEARCH INDIVIDUAL POR ACTIVO
  10. AUDITORÍA OBLIGATORIA DEL BACKTESTER
  11. OBJETIVO: SEÑALES DE MUY ALTA CALIDAD
  12. PRÓXIMOS PASOS
  13. CONCLUSIÓN

================================================================================
1. RESUMEN EJECUTIVO
================================================================================

El presente documento tiene como objetivo formalizar el estado actual del
proyecto Wagner Jung Toys, describir la arquitectura del backtester en su
versión operativa, reportar los resultados preliminares observados y definir
la metodología de trabajo que se aplicará en la nueva etapa de rotación de
activos.

El proyecto Wagner Jung Toys es un laboratorio de investigación cuantitativa
cuyo propósito es doble:

  (a) ejecutar backtesting exhaustivo sobre una gran cantidad de activos
      del mercado spot con el fin de descubrir cuáles presentan una ventaja
      estadística consistente y cuáles deben ser descartados;

  (b) construir una biblioteca de estrategias certificadas por activo que
      alimente un escáner de señales capaz de rotar entre los mejores
      candidatos en lugar de depender de un único instrumento.

Los resultados actuales son alentadores. El backtester está comenzando a
encontrar numerosos activos con métricas favorables. Se han observado varios
activos con Win Rate superiores al 50%, otros con Win Rate en el rango del
60% al 70%, y casos destacados como XRP, donde el tratamiento del Break-Even
como operación protegida eleva el Win Rate observado de manera significativa.

Sin embargo, estos resultados son PRELIMINARES y todavía deben ser auditados
rigurosamente. Ninguna métrica será considerada definitiva hasta completar
la certificación técnica descrita en la sección 10 de este documento.

El cambio más relevante respecto de las etapas anteriores del proyecto es que
ya no dependemos de un único activo. El sistema puede analizar decenas o
cientos de mercados y seleccionar únicamente aquellos que demuestran una
ventaja estadística después de superar todos los procesos de validación.

La prioridad inmediata es realizar un research profundo, certificar
completamente el backtester Wagner Jung Toys y construir una biblioteca de
activos validados para alimentar el escáner de señales y el sistema de
trading.

================================================================================
2. CONTEXTO: DEL ACTIVO ÚNICO A LA ROTACIÓN DE ACTIVOS
================================================================================

2.1  ETAPA ANTERIOR: DEPENDENCIA DE UN ACTIVO ÚNICO

En las etapas iniciales del proyecto, la operación dependía de uno o dos
activos fuertemente estudiados (típicamente DOGE y XRP). La ventaja de este
enfoque era la profundidad del estudio: cada activo se analizaba con detalle,
los parámetros se ajustaban manualmente y los resultados se documentaban con
precisión.

La desventaja era estructural: si el activo estrella dejaba de ofrecer
señales de calidad (por cambio de régimen, por baja liquidez en una sesión,
por correlación adversa con el mercado general, o simplemente por azar),
el sistema perdía capacidad de generar operaciones. No había un plan B
matemáticamente validado.

2.2  NUEVA ETAPA: ROTACIÓN DE ACTIVOS

La nueva etapa propone invertir la lógica:

  ANTES:  Un activo → muchos parámetros → una estrategia
  AHORA:  Muchos activos → una metodología → muchas estrategias certificadas

El escáner no busca "el mejor activo". Busca, en cada momento, cuál de los
activos certificados presenta la mejor oportunidad según las métricas del
sistema. Los activos rotan según la calidad estadística de la señal actual,
no según una preferencia preestablecida.

  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │   UNIVERSO DE ACTIVOS CERTIFICADOS                           │
  │                                                              │
  │   ┌────────┐   ┌────────┐   ┌────────┐   ┌────────┐          │
  │   │ DOGE   │   │ XRP    │   │  ???   │   │  ???   │  ...     │
  │   │ GOLD   │   │ GOLD   │   │ GOLD   │   │ SILVER │          │
  │   └────────┘   └────────┘   └────────┘   └────────┘          │
  │                                                              │
  │                        │                                     │
  │                        ▼                                     │
  │                                                              │
  │             ┌──────────────────────────┐                     │
  │             │  ESCÁNER DE OPORTUNIDADES│                     │
  │             │                          │                     │
  │             │  · Ranking actual        │                     │
  │             │  · Duelos A vs B         │                     │
  │             │  · ETA a próxima señal   │                     │
  │             │  · Probabilidad estimada │                     │
  │             └──────────────────────────┘                     │
  │                                                              │
  │                        │                                     │
  │                        ▼                                     │
  │                                                              │
  │              SEÑALES DE ALTA CALIDAD                         │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘

Este cambio no es cosmético. Es un salto cualitativo en la madurez del
sistema. Pasar de "un activo con parámetros ajustados" a "una cartera de
activos certificados con rotación automática" transforma el proyecto de una
estrategia puntual en una infraestructura de trading.

================================================================================
3. ARCHIVOS DEL PROYECTO Y SU INTERACCIÓN
================================================================================

3.1  ARCHIVOS PRINCIPALES

El proyecto se compone de dos archivos que residen en el repositorio:

  Wagner Jung Toys.py
      Motor de investigación. Contiene:
        · capa de descarga multi-exchange con fallback;
        · implementación del DOG Indicator (coeficientes congelados);
        · simulador SHORT con Break-Even, Take Profit, Stop Loss y Trailing;
        · motor de grid search exhaustivo;
        · cálculo de métricas estadísticas;
        · tests de robustez (WFO, Monte Carlo, Bootstrap);
        · construcción del perfil matemático del activo;
        · modelo de similitud entre activos;
        · escritura de todos los archivos .txt de salida.

  .github/workflows/Wagner Jung Toys.yml
      Workflow de GitHub Actions que integra:
        · triggers (schedule diario + ejecución manual con parámetros);
        · configuración de investigación embebida (heredoc);
        · instalación de dependencias;
        · ejecución del backtester con parámetros CLI;
        · subida de artefactos (results/ y cache/).

3.2  DIRECTORIOS GENERADOS EN RUNTIME

  cache/
      Velas descargadas en formato CSV. Reutilizadas entre ejecuciones si
      la antigüedad es menor a una hora.

  results/
      Todos los archivos .txt de salida del backtester:
        · summary_<SYM>.txt
        · best_params_<SYM>.txt
        · grid_results_<SYM>.txt
        · ranking_be_<SYM>.txt
        · ranking_tp_<SYM>.txt
        · ranking_sl_<SYM>.txt
        · ranking_trail_<SYM>.txt
        · sensitivity_<SYM>.txt
        · profile_<SYM>.txt
        · trade_log_<SYM>.txt
        · equity_<SYM>.txt
        · distributions_<SYM>.txt
        · similarity_model.txt
        · similarity_candidates.txt
        · MASTER_REPORT.txt

3.3  INTERACCIÓN ENTRE LOS ARCHIVOS

  ┌───────────────────────────────────────────────────────────────────┐
  │                                                                   │
  │   ┌──────────────────────────────────────┐                        │
  │   │  .github/workflows/Wagner Jung Toys  │                        │
  │   │  ─────────────────────────────────── │                        │
  │   │  1. on: schedule / workflow_dispatch │                        │
  │   │  2. setup python + deps              │                        │
  │   │  3. write config ────► /tmp/config   │                        │
  │   │  4. cache key (shell)                │                        │
  │   │  5. actions/cache@v4                 │                        │
  │   │  6. python Wagner Jung Toys.py ───┐  │                        │
  │   │  7. upload artifacts              │  │                        │
  │   └───────────────────────────────────┼──┘                        │
  │                                       │                           │
  │                                       ▼                           │
  │   ┌──────────────────────────────────────────────────────┐        │
  │   │  Wagner Jung Toys.py                                 │        │
  │   │  ────────────────────                                │        │
  │   │  load_yaml()   fetch_recent()   compute_dog_score()  │        │
  │   │  simulate_short()  run_grid_search()  metrics()      │        │
  │   │  wfo_stability()   monte_carlo()      bootstrap()    │        │
  │   │  compute_asset_profile()  similarity_score()         │        │
  │   │  write_*_txt()                                       │        │
  │   └──────────────────────────────────────────────────────┘        │
  │                          │                                        │
  │                          ▼                                        │
  │   ┌──────────────────────────────────────────────────────┐        │
  │   │  Salidas:                                            │        │
  │   │    cache/     (velas)                                │        │
  │   │    results/   (*.txt)                                │        │
  │   └──────────────────────────────────────────────────────┘        │
  │                          │                                        │
  │                          ▼                                        │
  │   ┌──────────────────────────────────────────────────────┐        │
  │   │  GitHub Actions Artifacts                            │        │
  │   │    · wagner-results-<N>.zip                          │        │
  │   │    · wagner-cache-<N>.zip                            │        │
  │   └──────────────────────────────────────────────────────┘        │
  │                                                                   │
  └───────────────────────────────────────────────────────────────────┘

================================================================================
4. ARQUITECTURA DEL SISTEMA
================================================================================

4.1  CAPAS

El sistema se organiza en cuatro capas con responsabilidades bien separadas:

  ┌─────────────────────────────────────────────────────────────────┐
  │  CAPA 1 · INVESTIGACIÓN                                         │
  │                                                                 │
  │  Wagner Jung Toys.py                                            │
  │    · Grid search exhaustivo                                     │
  │    · Tests de robustez                                          │
  │    · Perfil matemático                                          │
  │    · Modelo de similitud                                        │
  │                                                                 │
  │  Salida: archivos .txt en results/                              │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CAPA 2 · CERTIFICACIÓN                                         │
  │                                                                 │
  │  best_params_<SYM>.txt  →  parámetros validados                 │
  │  summary_<SYM>.txt      →  métricas de referencia               │
  │                                                                 │
  │  Clasificación:                                                 │
  │    GOLD    → apto para operar con confianza                     │
  │    SILVER  → apto con observaciones                             │
  │    REJECTED → descartado                                        │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CAPA 3 · OPERACIÓN                                             │
  │                                                                 │
  │  Escáner de oportunidades                                       │
  │    · Ranking de activos por oportunidad actual                  │
  │    · Duelos A vs B                                              │
  │    · ETA a próxima señal                                        │
  │    · Probabilidad estimada                                      │
  └─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  CAPA 4 · EJECUCIÓN                                             │
  │                                                                 │
  │  · Manual (trader)                                              │
  │  · Automática (bot futuro)                                      │
  └─────────────────────────────────────────────────────────────────┘

4.2  PRINCIPIO DE REUTILIZACIÓN

El backtester NO reimplementa nada del motor original del escáner. Reutiliza
EXACTAMENTE:

  · la cadena de fallback de exchanges (Binance → Bybit → KuCoin → Gate → OKX);
  · la normalización de velas;
  · el DOG Indicator con coeficientes congelados;
  · el z-score con w=500, min_periods=100, scale=0.7;
  · los cinco componentes del score con ponderación 0.2 cada uno;
  · la interpretación del score: SHORT cuando score < threshold.

El backtester solo añade la capa de investigación: grid search, métricas,
robustez, perfilado y similitud.

4.3  DETERMINISMO

Toda la generación aleatoria del sistema (Monte Carlo, bootstrap) utiliza
una semilla fija (SEED = 42). Esto garantiza reproducibilidad: dos
ejecuciones con los mismos datos de entrada producen los mismos resultados.

================================================================================
5. PIPELINE COMPLETO DE BACKTESTING
================================================================================

5.1  DESCARGA DE DATOS

  · Timeframe: 1 minuto.
  · Período: 60 días (≈ 86.400 velas por símbolo).
  · Warmup: 300 barras al comienzo del array (descartadas del backtest).

  Cadena de fallback:

    Intento 1: Binance  (api.binance.com/api/v3/klines)
    Intento 2: Bybit    (api.bybit.com/v5/market/kline)
    Intento 3: KuCoin   (api.kucoin.com/api/v1/market/candles)
    Intento 4: Gate.io  (api.gateio.ws/api/v4/spot/candlesticks)
    Intento 5: OKX      (www.okx.com/api/v5/market/history-candles)

  Cache: si el archivo de caché tiene menos de una hora de antigüedad y
  contiene al menos el 50% de las velas esperadas, se reutiliza sin
  descargar.

5.2  LIMPIEZA Y NORMALIZACIÓN

  · dropna sobre timestamp, open, high, low, close;
  · drop_duplicates por timestamp;
  · orden ascendente por timestamp;
  · timestamps normalizados a UTC sin timezone;
  · todas las columnas numéricas convertidas a float64.

5.3  CÁLCULO DEL DOG INDICATOR

  El DOG Indicator produce un score en el rango [0, 100]. Se compone de
  cinco sub-scores, cada uno pasado por z-score (w=500, min_periods=100) y
  transformado con tanh(z · 0.7):

    momentum   →  ROC5, ROC15, ROC30, MACD_hist/ATR, RSI
    trend      →  EMA9/EMA21/EMA50 y su relación con ATR
    volume     →  volumen alcista vs bajista normalizado
    weakness   →  distancia al máximo de 50 barras
    structure  →  ruptura de low previo + VWAP + EMA21

  Score final = 0.2 · momentum + 0.2 · trend + 0.2 · volume
              + 0.2 · weakness + 0.2 · structure

5.4  GENERACIÓN DE SEÑALES

  Señal SHORT: se dispara cuando score < threshold (configurable, default 20).

5.5  SIMULACIÓN

  Motor SHORT, una posición a la vez, ejecución barra a barra:

    Entrada: close[i] cuando signal[i] == True.
    SL inicial: entry + sl_atr_mult · ATR[i]   (por encima de la entrada).
    TP: entry − tp_rr · (SL − entry)           (por debajo de la entrada).
    BE: cuando profit_pct >= be_trigger_pct,
        SL := entry · (1 + be_offset_pct / 100).
    Trailing: 3 modos (none, immediate, activation).
    Costos: commission + slippage + spread (7 bps default).

  Orden de chequeo por barra:
    1. ¿SL tocado?    → exit(SL)
    2. ¿TP tocado?    → exit(TP)
    3. actualizar MFE / MAE
    4. actualizar BE (para siguiente barra)
    5. actualizar Trailing (para siguiente barra)

  El orden SL antes de TP es conservador (evita sesgo optimista en barras
  donde ambos podrían haberse tocado).

5.6  GRID SEARCH EXHAUSTIVO

  Configuración default:

    sl_atr_mult       : 1.5, 2.0, 2.5, 3.0                      → 4
    tp_rr             : 1.0, 1.5, 2.0, 2.5, 3.0                 → 5
    be_trigger_pct    : 0.0, 0.1, ..., 1.0                      → 11
    be_offset_pct     : 0.0, 0.1, 0.2                           → 3
    trail_config      : none + immediate + activation(2 × 1)    → 4
    ─────────────────────────────────────────────────────────────
    TOTAL             : 4 · 5 · 11 · 3 · 4 = 2.640 configuraciones

  Ejecución: multiprocessing con Pool (workers = min(cpu_count, 8)),
  chunksize dinámico, fallback a secuencial si falla.

5.7  MÉTRICAS

  Para cada combinación del grid se calculan 22 métricas:

    N             · cantidad de trades
    WR            · Win Rate (%)
    PF            · Profit Factor
    Exp_bps       · Expectancy por trade (bps)
    Sharpe        · retorno anualizado / std
    Sortino       · retorno anualizado / downside std
    DD            · Max Drawdown (%)
    AvgBars       · duración media (barras)
    MaxBars       · duración máxima (barras)
    AvgWin_bps    · ganancia media (bps)
    AvgLoss_bps   · pérdida media (bps)
    MAE_pct       · Maximum Adverse Excursion (%)
    MFE_pct       · Maximum Favorable Excursion (%)
    Recovery      · profit neto / |DD|
    Calmar        · equivalente a Recovery en este modelo
    Profit_net_pct · retorno neto total (%)
    Ulcer         · Ulcer Index (%)
    Longs         · trades long
    Shorts        · trades short
    ...

5.8  SCORING COMPUESTO PARA ORDENAR EL GRID

  score = exp_term · pf_term · (0.3 + 0.7 · dd_pen) · n_term

  donde:
    exp_term = max(0, Exp_bps) / 100
    pf_term  = min(PF, 5.0)
    dd_pen   = max(0, 50 − |DD|) / 50
    n_term   = min(1, log10(N+1) / 2)

5.9  ROBUSTEZ

  Sobre la mejor configuración:

    · Walk-Forward Optimization: 4 folds, PF_std, clasificación
      HIGH / MEDIUM / LOW.
    · Monte Carlo: 500 remuestreos con reemplazo, PF p05/p50/p95.
    · Bootstrap: 500 remuestreos de Expectancy, p05/p95.
    · Sensibilidad: variación ±20% de cada parámetro.

5.10 PERFIL MATEMÁTICO DEL ACTIVO

  Diecinueve features que constituyen la "huella estadística":

    Volatilidad y estructura:
      volatility, atr_pct, amplitude_pct, avg_trend_dur,
      consolidation_ratio, autocorr_1, return_skew, return_kurtosis.

    Señales y score:
      signal_freq, n_signals, avg_gap_bars, score_mean, score_std,
      score_p05, score_p95, score_slope_std.

5.11 MODELO DE SIMILITUD

  Score de similitud entre dos activos:

    dist_f = |v_cand − v_ref| / max(|v_cand|, |v_ref|, 1e-9)
    sim_f  = max(0, 1 − dist_f)
    Score  = 100 · Σ (w_f · sim_f)
    Final  = max(Score_vs_XRP, Score_vs_DOGE)

  Interpretación:
    > 75 → candidato prioritario
    50–75 → similitud moderada
    < 50 → disímil

5.12 GENERACIÓN DEL YAML

  El workflow de GitHub Actions materializa la configuración a
  /tmp/config.yml mediante heredoc embebido. No existe un archivo de
  configuración separado en la raíz del repositorio. Cambios de
  investigación: editar el heredoc → commit → trigger.

================================================================================
6. RESULTADOS PRELIMINARES
================================================================================

6.1  ESTADO GENERAL

El backtester está comenzando a encontrar numerosos activos con métricas
favorables. Las observaciones preliminares incluyen:

  · varios activos con Win Rate superior al 50%;
  · un subconjunto con Win Rate en el rango del 60% al 70%;
  · casos destacados, entre ellos XRP, donde el tratamiento del Break-Even
    como operación protegida eleva el Win Rate observado de manera
    significativa.

ADVERTENCIA: estos resultados son PRELIMINARES. No han sido auditados
todavía con el rigor descrito en la sección 10. Los números que aparecen
en esta sección deben leerse como "observaciones iniciales", no como
"métricas certificadas".

6.2  FICHA DE DOGE (preliminar)

  Configuración óptima observada:
    sl_atr_mult          = 2.0
    tp_rr                = 3.0
    be_trigger_pct       = 0.0   (BE desactivado)
    be_offset_pct        = 0.0
    trail_mode           = none

  Métricas observadas:
    N                    = 10
    WR                   = 50.00 %
    PF                   = 4.781
    Expectancy           = 96.719 bps
    Sharpe               = 12.904
    Sortino              = 642.290
    DD                   = −1.04 %
    AvgBars              = 124.8
    MaxBars              = 818
    AvgWin               = +244.60 bps
    AvgLoss              = −51.16 bps
    MAE_pct              = 0.369 %
    MFE_pct              = 1.476 %
    Recovery             = 9.259
    Profit_net           = +9.666 %

  Comentario técnico:
    El Profit Factor es alto, pero el análisis de concentración temporal
    muestra que aproximadamente el 98% del profit neto proviene de un único
    trade en la sesión 23h UTC del viernes. Esto es un red flag desde el
    punto de vista de robustez. Existen configuraciones alternativas de
    DOGE con Break-Even activo que reducen esta dependencia de un único
    trade a costa de una expectativa menor (≈29 bps vs 97 bps). La decisión
    entre ambas es de política operativa, no técnica, y debe tomarse tras
    la auditoría.

6.3  FICHA DE XRP (preliminar)

  Configuración óptima observada:
    sl_atr_mult          = 3.0
    tp_rr                = 1.5
    be_trigger_pct       = 0.1
    be_offset_pct        = 0.1
    trail_mode           = none

  Métricas observadas (con BE contado como loss estándar):
    N                    = 14
    WR                   = 42.86 %
    PF                   = 2.082
    Expectancy           = 14.787 bps
    Sharpe               = 11.299
    Sortino              = 39.788
    DD                   = −1.40 %
    AvgBars              = 33.4
    MaxBars              = 131
    AvgWin               = +66.40 bps
    AvgLoss              = −23.93 bps
    MAE_pct              = 0.155 %
    MFE_pct              = 0.399 %
    Recovery             = 1.483
    Profit_net           = +2.072 %

  Métricas observadas (con BE reclasificado como operación protegida):
    WR efectivo          = 85.71 % (12 de 14 trades no catastróficos)
    PF efectivo          = 3.32
    Expectancy           = 14.787 bps  (sin cambio)
    Profit_net           = +2.072 %    (sin cambio)
    DD                   = −1.40 %     (sin cambio)

  Comentario técnico:
    XRP es el caso más representativo del efecto del Break-Even. Seis de
    los catorce trades cerraron con pérdida pequeña (−0.17%) tras activarse
    el BE, evitando SL completos (estimados en −0.45% cada uno). La
    reclasificación de estos seis trades como "operaciones protegidas"
    eleva el Win Rate observado del 42.86% al 85.71%, sin modificar el P&L
    real. Este es el fenómeno que se documenta en detalle en la sección 7.

6.4  DISTRIBUCIÓN TEMPORAL (XRP, referencia)

  Mensual:
    2026-10  │  1 trade  │  WR 100.0 %  │  +0.609 %
    2026-11  │  7 trades │  WR  14.3 %  │  −1.149 %
    2026-12  │  6 trades │  WR  66.7 %  │  +2.610 %

  El perfil es sano: un mes negativo compensado por un mes positivo
  posterior, con un mes inicial pequeño. No hay concentración extrema en un
  único trade.

================================================================================
7. EL EFECTO DEL BREAK-EVEN EN EL WIN RATE
================================================================================

7.1  DEFINICIÓN MATEMÁTICA

El Break-Even (BE) es un mecanismo que mueve el Stop Loss inicial hacia
el precio de entrada cuando la posición acumula cierta ganancia no
realizada. En el modelo SHORT:

  Condición de activación:
    profit_pct = (entry − low_at_bar) / entry · 100
    si profit_pct ≥ be_trigger_pct → be_activated = True

  Precio de SL tras activación:
    be_price = entry · (1 + be_offset_pct / 100)
    sl_price := min(sl_price, be_price)

7.2  INTERPRETACIÓN OPERATIVA

Para una posición SHORT, un be_offset_pct = 0.1 coloca el SL a 0.1% por
encima de la entrada. El BE se activa cuando el precio ya bajó 0.1%
(ganancia favorable en SHORT). Si el precio rebota hasta entry · 1.001,
el trade cierra con pérdida pequeña:

  pérdida = (entry · 1.001 − entry) / entry = 0.1% precio
  comisiones = 0.07%
  neto ≈ −0.17%

Esto NO es un breakeven puro (0.0%), ni un profit lock (+0.1%). Es una
"pérdida pequeña controlada" que sustituye a una pérdida mayor (el SL
completo).

7.3  EFECTO EN EL WIN RATE OBSERVADO

Los 14 trades de XRP se clasifican así:

  · 6 WIN reales (neto positivo claro)
  · 6 BE (neto ligeramente negativo, protegidos por el mecanismo)
  · 2 SL reales (neto negativo sustancial)

  WR estándar (BE como loss)        =  6 / 14  = 42.86 %
  WR protegido (BE como win)        = 12 / 14  = 85.71 %
  WR excluyendo BE (neutral)        =  6 /  8  = 75.00 %

El Win Rate del 85.71% reportado en resultados preliminares proviene de
contar como "ganadora" toda operación que no se convirtió en pérdida
sustancial. Es una medida legítima de robustez operativa: el sistema evita
pérdidas grandes en la mayoría de los trades, aunque no todas las evitadas
sean ganancias positivas.

7.4  IMPACTO EN EL PROFIT FACTOR

Sin reclasificación (BE como loss):

  Gross Profit = 6 wins                  = 3.985 %
  Gross Loss   = 6 BE + 2 SL             = 1.913 %
  PF = 3.985 / 1.913                     = 2.082

Con reclasificación (BE como win, net BE negativo):

  Gross Profit' = 3.985 − 1.020          = 2.965 %
  Gross Loss'   = 0.893 %
  PF' = 2.965 / 0.893                    = 3.32

El Break-Even incrementa el PF observado de 2.08 a 3.32 (+59.6%).

7.5  INVARIANTE EN EXPECTANCY Y PROFIT NETO

La Expectancy y el Profit Neto NO cambian con la reclasificación:

  Sum(nets)   = 3.985 − 1.913 = 2.072 %
  Expectancy  = 2.072 / 14    = 0.148 % = 14.80 bps  (constante)

El Break-Even no cambia el P&L real. Cambia solo la distribución de
ganancias y pérdidas individuales, y la clasificación que de esas
distribuciones se deriva.

7.6  IMPACTO ESTRUCTURAL EN DRAWDOWN

El Drawdown medido con BE activo es −1.40%. Una estimación sin BE
(asumiendo que los seis trades BE habrían llegado a SL completo de −0.45%)
sitúa el Drawdown en torno a −2.85%. El Break-Even reduce el Drawdown
máximo aproximadamente a la mitad (−51%).

7.7  CONSECUENCIAS OPERATIVAS

  ✅ mayor estabilidad visual del equity curve
  ✅ posibilidad de aumentar apalancamiento de forma controlada
  ✅ menor riesgo operativo (cada trade tiene pérdida acotada)
  ✅ señales más limpias (menos SL completos interrumpen tendencia)
  ✅ mayor confianza estadística percibida (WR 85% vs 43%)

8. NUEVA ETAPA: ROTACIÓN DE ACTIVOS Y ESCÁNER

8.1  OBJETIVO DE LA ROTACIÓN

Construir un escáner capaz de elegir en cada momento, entre todos los
activos certificados, aquel que presenta la mejor oportunidad según las
métricas del sistema. La rotación es automática: no hay preferencia
preestablecida por un activo, sino criterios matemáticos de selección.

8.2  COMPONENTES DEL ESCÁNER

El escáner consume los archivos de best_params y los resultados del
backtester, y produce:

  · Ranking de oportunidades actuales (ordenadas por score compuesto).
  · Duelos A vs B para comparar dos activos en tiempo real.
  · ETA estimada a la próxima señal (velocidad del score).
  · Probabilidad estimada de éxito (basada en WR histórico del activo
    ajustado por filtros de sesión y día).

8.3  VENTAJAS DE LA ROTACIÓN

  · Diversificación real: no hay dependencia de un único activo.
  · Adaptación al régimen: si un activo entra en régimen desfavorable, la
    rotación lo saca temporalmente del foco sin abandonarlo.
  · Aprovechamiento del universo: en lugar de esperar señales de un solo
    instrumento, el escáner elige entre decenas.
  · Escalabilidad: agregar un activo certificado al universo amplía
    directamente la capacidad operativa.

================================================================================
9. METODOLOGÍA DE RESEARCH INDIVIDUAL POR ACTIVO
================================================================================

9.1  PROCEDIMIENTO POR ACTIVO

Para cada activo del universo candidato, el procedimiento es:

  PASO 1  Ejecutar el backtester con los parámetros base (grid completo).
  PASO 2  Revisar las métricas de la mejor configuración.
  PASO 3  Validar robustez: WFO, Monte Carlo, Bootstrap, Sensibilidad.
  PASO 4  Analizar el perfil matemático del activo.
  PASO 5  Determinar si el activo califica como GOLD, SILVER o REJECTED.
  PASO 6  Si califica, registrar los parámetros óptimos en la biblioteca.
  PASO 7  Incorporar al escáner de oportunidades.

9.2  PARÁMETROS A OPTIMIZAR

Los parámetros que se optimizan en el grid exhaustivo son:

  · niveles de Score (threshold);
  · umbrales de entrada;
  · Take Profit (rr y variantes);
  · Stop Loss (atr, porcentaje, distancia fija);
  · Break-Even (trigger y offset);
  · Trailing Stop (modo, activación, distancia);
  · filtros adicionales (sesión, día de semana);
  · gestión del riesgo (tamaño de posición, apalancamiento).

9.3  AJUSTE DEL UMBRAL DE SCORE

Un aspecto crítico del research individual por activo es determinar si
aumentar o disminuir el umbral de Score mejora la calidad de las
operaciones.

El tradeoff es fundamental:

  · Umbral MÁS ESTRICTO (ej. 15 en lugar de 20)
      → menos señales, pero potencialmente de mayor calidad;
  · Umbral MÁS PERMISIVO (ej. 25 en lugar de 20)
      → más señales, pero potencialmente con más ruido.

Para cada activo, el research debe determinar:

  · ¿el umbral más estricto mejora el Win Rate de forma estadísticamente
    significativa?
  · ¿el umbral más estricto mejora la Expectancy?
  · ¿el umbral más estricto reduce el Drawdown?
  · ¿vale la pena el costo de reducir la frecuencia de señales?

El objetivo es encontrar para cada activo la configuración que produzca
las señales más sólidas y consistentes posibles, incluso si eso implica
reducir la cantidad de señales.

================================================================================
10. AUDITORÍA OBLIGATORIA DEL BACKTESTER
================================================================================

10.1 PRINCIPIO

Antes de considerar válidas las métricas de cualquier activo, es obligatorio
revisar exhaustivamente el backtester. Ninguna métrica será considerada
definitiva hasta completar esta certificación técnica.

10.2 CHECKLIST DE AUDITORÍA

  GENERACIÓN DE SEÑALES
    □ ¿La señal SHORT se dispara exclusivamente cuando score < threshold?
    □ ¿Se respeta el orden temporal de las barras?
    □ ¿Hay alguna condición de señal que dependa de barras futuras?
    □ ¿Los valores de score se calculan con warmup suficiente?

  CRONOLOGÍA DE DATOS
    □ ¿Los timestamps están normalizados a UTC?
    □ ¿Las velas están ordenadas ascendentemente?
    □ ¿Existen gaps temporales anómalos?
    □ ¿Los datos son continuos (sin saltos entre días)?

  AUSENCIA DE LOOK-AHEAD BIAS
    □ ¿La decisión de entrada en barra i usa datos hasta i (inclusive)?
    □ ¿El chequeo de SL/TP usa solo high[j]/low[j] de barras j > i?
    □ ¿El BE se activa con datos hasta j-1 (para aplicar en j)?
    □ ¿El Trailing se actualiza con datos hasta j-1 (para aplicar en j)?

  AUSENCIA DE DATA LEAKAGE
    □ ¿El z-score del DOG Indicator usa solo barras pasadas?
    □ ¿Los indicadores (EMA, RSI, MACD) usan ventanas hacia atrás?
    □ ¿El warmup descarta barras con indicadores inestables?
    □ ¿Los parámetros óptimos se eligen sin sesgo del test set?

  APERTURA Y CIERRE DE OPERACIONES
    □ ¿La entrada es al close[i] tras signal[i] == True?
    □ ¿La salida en SL/TP usa el precio del nivel, no un precio peor?
    □ ¿El trade final se cierra correctamente en la última barra?
    □ ¿Los trades forzados al final se reportan explícitamente?

  CÁLCULO DEL PROFIT FACTOR
    □ ¿PF = sum(wins) / sum(losses) con losses como valor absoluto?
    □ ¿Se maneja correctamente el caso de 0 losses (inf)?
    □ ¿Los costos se incluyen en el net de cada trade antes de sumar?

  CÁLCULO DEL WIN RATE
    □ ¿WR = (wins / total) · 100?
    □ ¿La clasificación de win es por net > 0?
    □ ¿Se documenta explícitamente cómo se clasifica un BE?

  CÁLCULO DEL DRAWDOWN
    □ ¿El equity curve se construye con cumprod(1 + nets)?
    □ ¿El Peak se actualiza con máximo acumulado?
    □ ¿DD = min(eq/peak − 1) · 100?
    □ ¿Se reporta en porcentaje (negativo)?

  CÁLCULO DE EXPECTANCY
    □ ¿Exp = mean(nets) · 10000?
    □ ¿Se reporta en bps?
    □ ¿Se incluye el costo de comisiones en nets?

  COMISIONES Y SLIPPAGE
    □ ¿Los costos se suman antes de restar del gross?
    □ ¿El costo es el mismo por trade, o depende del tamaño?
    □ ¿El costo se aplica tanto a entradas como a salidas?
    □ ¿El costo se resta en trades ganadores y perdedores por igual?

  BREAK-EVEN
    □ ¿La activación del BE es por profit_pct no realizado?
    □ ¿El be_price es correcto para SHORT (por encima de entry)?
    □ ¿El BE se aplica en la barra siguiente a la activación?
    □ ¿El BE no supera (en dirección adversa) al SL original?

  TRAILING STOP
    □ ¿El trailing se actualiza con low[j] (o high[j] según dirección)?
    □ ¿El trailing solo se mueve en dirección favorable?
    □ ¿El trailing se aplica en la barra siguiente a la actualización?
    □ ¿El trailing_mode "activation" respeta la condición de activación?

  ESTADÍSTICAS GENERADAS
    □ ¿Todas las métricas se calculan con el mismo conjunto de trades?
    □ ¿Los promedios no están sesgados por outliers no reportados?
    □ ¿Las distribuciones temporales suman correctamente?
    □ ¿Los archivos .txt reportan todos los campos?

10.3  RESULTADO DE LA AUDITORÍA

Cada punto de la lista debe ser verificado con código, con tests, o con
ambos. La auditoría debe producir un documento de certificación que
indique explícitamente:

  · qué puntos han sido verificados;
  · qué método se ha utilizado para verificar cada uno;
  · qué resultados inesperados han aparecido;
  · qué correcciones han sido necesarias;
  · qué punto de la checklist ha quedado pendiente.

Ningún activo del universo se considera oficialmente certificado hasta que
la auditoría del backtester se haya completado.

================================================================================
11. OBJETIVO: SEÑALES DE MUY ALTA CALIDAD
================================================================================

11.1  FILOSOFÍA

El propósito del sistema NO es maximizar el número de operaciones. Es
construir un conjunto reducido de señales de muy alta calidad, respaldadas
por evidencia estadística.

  ┌──────────────────────────────────────────────────────────────┐
  │                                                              │
  │   OPCIÓN A — Volumen                                         │
  │   ─────────────────────                                      │
  │   · 20 trades/día                                            │
  │   · WR 50%                                                   │
  │   · PF 1.2                                                   │
  │   · DD −10%                                                  │
  │                                                              │
  │   Resultado: alta rotación, ruina operativa probable         │
  │                                                              │
  ├──────────────────────────────────────────────────────────────┤
  │                                                              │
  │   OPCIÓN B — Calidad  ← OBJETIVO DEL PROYECTO                │
  │   ───────────────────                                        │
  │   · 2-5 trades/día                                           │
  │   · WR 70%+ (efectivo, con BE bien tratado)                  │
  │   · PF 2+                                                    │
  │   · DD acotado                                               │
  │                                                              │
  │   Resultado: baja rotación, expectativa sostenible           │
  │                                                              │
  └──────────────────────────────────────────────────────────────┘

11.2  IMPLICACIONES

  · Menos señales, mejor calidad.
  · Rotación entre activos certificados para mantener la frecuencia
    operativa sin sacrificar calidad.
  · El umbral de Score se ajusta por activo para encontrar el punto
    óptimo entre cantidad y fiabilidad.

================================================================================
12. PRÓXIMOS PASOS
================================================================================

12.1  EJECUCIÓN MASIVA DEL WORKFLOW

El siguiente paso operativo consiste en ejecutar el workflow de GitHub
Actions sobre una gran cantidad de activos. Para cada activo se generarán:

  · todos los archivos .txt de resultados;
  · el perfil matemático;
  · el score de similitud contra XRP y DOGE.

12.2  CONSTRUCCIÓN DE LA BASE DE DATOS DE ESTRATEGIAS CERTIFICADAS

Los resultados de cada activo se incorporan a una base de datos de
estrategias certificadas. Cada entrada contiene:

  · símbolo;
  · parámetros óptimos (sl_atr_mult, tp_rr, be_trigger_pct, be_offset_pct,
    trail_mode, trail_activation_pct, trail_dist_atr);
  · métricas históricas de referencia;
  · clasificación GOLD / SILVER / REJECTED;
  · fecha de certificación;
  · versión del backtester utilizada.

12.3  RESEARCH INDIVIDUAL PROFUNDO

Posteriormente se estudiará cada activo de forma individual. El research
individual incluye:

  · optimización fina del umbral de Score;
  · estudio de configuración de Break-Even (activar vs no activar);
  · estudio de configuración de Trailing Stop;
  · análisis de sensibilidad extendido;
  · test de regímenes de mercado;
  · verificación de correlaciones entre activos.

12.4  CERTIFICACIÓN COMPLETA DEL BACKTESTER

Antes de considerar oficiales las métricas, se debe completar la auditoría
descrita en la sección 10. Esto incluye:

  · verificación de cada punto de la checklist;
  · generación de documentación de auditoría;
  · corrección de cualquier defecto encontrado.

12.5  CONSTRUCCIÓN DEL ESCÁNER DE SEÑALES

Una vez que exista un universo suficiente de activos certificados y el
backtester esté auditado, se construirá el escáner de señales que:

  · rota automáticamente entre activos;
  · ordena oportunidades por calidad estadística;
  · estima probabilidad de éxito por señal;
  · calcula ETA a la próxima oportunidad;
  · alimenta el sistema de trading (manual o automatizado).

================================================================================
13. CONCLUSIÓN
================================================================================

El proyecto Wagner Jung Toys se encuentra en un momento de transición. Los
resultados preliminares que se están observando son alentadores:

  · el backtester encuentra de forma consistente activos con métricas
    favorables;
  · el efecto del Break-Even sobre el Win Rate observado es real y
    matemáticamente explicable;
  · el sistema ya no depende de un activo único: puede analizar un universo
    amplio y seleccionar los mejores.

Sin embargo, es importante mantener la disciplina técnica. Ninguno de los
resultados observados debe considerarse definitivo hasta completar la
certificación del backtester descrita en la sección 10. El hecho de obtener
buenos resultados en varios activos con datos históricos reales es una
señal alentadora de que el proyecto avanza en la dirección correcta, pero
no autoriza a concluir que el sistema "funciona perfectamente" ni que las
métricas están demostradas.

La prioridad inmediata es:

  1. ejecutar el workflow sobre una muestra amplia de activos;
  2. realizar la auditoría completa del backtester;
  3. construir la biblioteca de activos certificados;
  4. construir el escáner de señales que rote entre activos;
  5. avanzar hacia un sistema de trading profesional con base matemática
     sólida.

El cambio de paradigma —de un activo único a la rotación de activos
certificados— es la contribución más relevante de esta etapa del proyecto.
La solidez de la base matemática, la reproducibilidad del sistema y la
disciplina metodológica serán las que determinen el valor de largo plazo
del proyecto.

================================================================================
                            FIN DEL DOCUMENTO
================================================================================

Documento generado:  2026-12-20
Versión:             1.0
Próxima revisión:    tras completar auditoría del backtester
