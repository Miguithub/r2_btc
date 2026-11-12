# r2_btc · Pronóstico multihorizonte de volatilidad de BTC

En cada origen de pronóstico, el notebook estima **cuánta varianza acumulará BTC** y **qué volatilidad local tendrá al final del horizonte**. Usa precios cada 10 segundos, emite un pronóstico cada minuto y evalúa cinco horizontes. La pregunta experimental es cuánto aportan Fourier, wavelets y la recuperación de episodios históricos frente a la persistencia, los modelos econométricos y una LSTM que observa únicamente la historia de RV.

**Rama:** `LSTM_agg`. [Notebook versionado](notebooks/LSTM_10seg_2325_v1.ipynb) · [Original editable en Colab](https://colab.research.google.com/drive/1xR3Nss5z0g-PPlC9nOTr1mfIahsef8dv). La copia incluye las salidas guardadas en Drive el 11 de noviembre de 2026. Los precios, pesos y archivos de resultados se gestionan en el Drive del usuario.

## Objetivos, unidades y tiempo

Sea $r_t=\log(P_t/P_{t-10s})$. Para cada horizonte $h$, el modelo produce dos cantidades:

| Objetivo | Etiqueta | Unidad publicada |
|---|---|---|
| RV acumulada | $Y_{t,h}=\sum_{j=1}^{h/10} r_{t+10j}^{2}$ | Retorno logarítmico al cuadrado |
| Spot local | $S_{t,h}=\sqrt{\frac{1}{60}\sum_{j=0}^{5}r_{t+h-10j}^{2}}$ | Retorno por raíz de segundo |

Los horizontes de **1, 2, 3, 5 y 10 minutos** equivalen a **6, 12, 18, 30 y 60 retornos**. La salida contiene cinco RV y luego cinco spots. El spot es una proxy retrospectiva sobre el último minuto de cada horizonte. Para $h=60$ s se cumple exactamente $Y_{t,60}=60S_{t,60}^{2}$. El canal Fourier es una entrada explicativa. Las etiquetas de los dos objetivos se calculan a partir de los precios.

El entrenamiento multiplica los retornos por 10 000 para trabajar en puntos básicos. Al exportar predicciones aplica los factores $10^{-8}$ para RV y $10^{-4}$ para spot. Las comparaciones deben mantener objetivo, horizonte, escala y orígenes comunes.

## Ejecutar desde un entorno nuevo

1. Abrir la copia de esta rama en Colab o el enlace al original. Usar **Python 3, TensorFlow 2.x y Keras 3**. Se necesitan NumPy, pandas, SciPy, DuckDB, PyArrow, PyWavelets e IPython. El notebook registra las versiones efectivas. En Colab, si faltan las bibliotecas auxiliares, una celda con `%pip install duckdb pyarrow PyWavelets` las instala.
2. Revisar `ROOT`, `CACHE10`, `RAW`, los límites de fechas y los grupos de configuración en la sección 1. La cuenta que ejecuta Colab necesita acceso al Parquet y espacio de escritura en la carpeta de resultados.
3. Para una primera comparación, fijar `RUN['experiments'] = ['E0', 'E1']` y `RUN['final'] = False`. Ejecutar las celdas de definiciones en orden y la prueba sintética de la sección 7. El desarrollo requiere precios reales y puede llevar tiempo.
4. En **Desarrollo · E0–E8**, descomentar `development = experiment(False)` y `e8(development)`. **La copia guardada tiene esas líneas comentadas y trae `RUN['final']=True`.** Ejecutar todo con esos valores puede iniciar el test final y después dejar el informe sin la variable `development`.
5. Seleccionar la configuración con los folds de desarrollo. Para el test reservado, activar `RUN['final']`, ejecutar **Test final y resolución secundaria** y después **Resultados de validación y test**. Tras reiniciar Colab, restablecer `development` con las rutas de las corridas de desarrollo antes de ejecutar el informe. Cada ruta debe identificar la carpeta que contiene los subdirectorios de modelos.
6. Para comparar resoluciones, usar `RUN_5S=True` después del desarrollo a 10 s y disponer de la fuente a 1 s. Para sensibilidad, descomentar también la llamada a `sensitivity()` bajo su interruptor.

### Datos y almacenamiento

| Variable | Ruta o función |
|---|---|
| `ROOT` | `/content/drive/MyDrive/Neural/BTC/LSTM+` |
| `CACHE10` | `ROOT/EDA_close_10s_resultados/BTC_close_derivadas_10s.parquet`, con `ts` y `close_ln` |
| `RAW` | `ROOT/BTC_1s_2023_2025.parquet`, con `timestamp` y `close`. Se puede indicar otra ruta mediante `BTC_PARQUET_PATH` |
| `OUT` | `ROOT/rv_forecasting`, raíz de cachés y corridas |
| `LOCAL` | `/content/rv_work`, espacio temporal de DuckDB |

A 10 s se prioriza el Parquet derivado. La lectura del crudo construye cierres a partir de segundos completos y válidos. Los timestamps se llevan a UTC y representan el límite derecho de la barra. Los huecos producen valores faltantes y se descartan secuencias incompletas. DuckDB lee columnas y rangos de tiempo, PyArrow conserva una partición Parquet por día y cada lote materializa sólo las ventanas que utiliza. El límite de **1 GB** se aplica a DuckDB; TensorFlow, NumPy y pandas consumen memoria adicional. La clave de la caché incluye información de la fuente y los parámetros de los estimadores. Al editar su implementación, actualizar también la versión de la caché para regenerar las particiones.

## Entradas y arquitectura

| Canal | Construcción por barra | Secuencia por defecto |
|---|---|---|
| RV | Retorno, cuadrado, sumas y logaritmos de RV a 1/5/10/30/60 min, dispersión y cambio de escala | 60 barras, 10 min |
| Fourier | Ventana histórica de 60 retornos, convolución con corte $N=8$, inversión de Fejér con $M=3$. Actualización cada 6 barras. Incluye estimación local, componente de nivel e indicador de estimación negativa | 36 barras, 6 min |
| Wavelet | MODWT causal con Daubechies `db4`, 4 niveles, filtros dilatados y energía media en 12 barras. Incluye energía y participación relativa por nivel | 36 barras, 6 min |

Los canales conservan información anterior al origen. Una secuencia RV de 10 minutos puede contener una estadística calculada con la hora anterior. El tamaño de la secuencia y el historial usado por cada feature cumplen funciones distintas.

Cada canal usa dos capas LSTM con compuertas sigmoid y candidata tanh. RV usa 24 unidades por capa; Fourier y wavelets, 16. El modelo resume las secuencias con atención temporal, proyecta a 24 dimensiones y concatena los canales activos. Las cabezas positivas producen RV y spot. La opción `coherent=True` acumula incrementos de RV para hacerla creciente con el horizonte. **E10** usa consultas por horizonte sobre estados locales y finales. Su parametrización asigna $60\hat S^2$ al minuto terminal de cada tramo y una tasa positiva al tiempo restante. Así impone también la identidad del primer minuto.

## Experimentos y referencias

| ID | Modelo o comparación |
|---|---|
| E0 | Persistencia, media histórica móvil, EWMA, HAR intradía, AR con orden por BIC y GARCH con $\alpha=0,07$, $\beta=0,90$ fijos y nivel estimado en entrenamiento |
| E1 | LSTM con RV histórica |
| E2 / E3 | RV + Fourier / RV + wavelets |
| E4 | RV + Fourier + wavelets. Referencia de las memorias |
| E5 | Memoria externa por similitud coseno entre embeddings del encoder E4 |
| E6 / E7 | Vecinos por raíz de Jensen–Shannon / KL dirigida de la consulta al candidato |
| Controles | Distancia euclídea entre histogramas, vecinos aleatorios, combinación JS/KL y segunda etapa con contexto nulo |
| E8 | Comparaciones de pérdida por pares frente a E4, en orígenes coincidentes de **RV** |
| E9 | Sensibilidad a lookback, vecinos, bins, suavizado, transformación del histograma y semillas |
| E10 | Atención interna específica por horizonte y relación estructural entre ambas salidas |

La memoria conserva hasta 256 candidatos recientes para cada consulta. Muestrea episodios cada 30 minutos y recupera hasta 5 vecinos con temperatura 0,25. El histograma usa hasta 8 bins definidos en entrenamiento y suavizado 0,5. El filtro temporal exige que el episodio recuperado y su desenlace estén disponibles antes del prefijo consultado. La segunda etapa combina el pronóstico base con información de vecinos mediante atención y una compuerta aprendida. El control `context_only` permite estimar cuánto añade sólo el ajuste de esa segunda etapa.

## Validación, métricas y resultados guardados

Los datos comienzan el **1 de enero de 2023**. La validación walk-forward empieza el **1 de julio de 2024**, con folds trimestrales y entrenamiento expansivo por defecto. El test abarca desde el **1 de enero de 2025** hasta el **1 de octubre de 2025**, exclusivo. Dentro de la historia de cada fold, los cortes al 75 %, 85 % y 95 % forman tramos para entrenamiento base, parada temprana, ajuste y validación de memoria. Se exige $t+\max(h)+600\,s<\text{fin del tramo}$. Escalado, bordes de histogramas y umbrales de régimen se estiman con entrenamiento.

La evaluación reporta MSE, RMSE, MAE, QLIKE, cociente de MSE frente a persistencia, $R^2$ de Nash–Sutcliffe y Durbin–Watson por objetivo y horizonte. Para spot, QLIKE se calcula sobre las cantidades al cuadrado. El diferencial de QLIKE usa errores estándar HAC por tiempo físico para contemplar el solapamiento entre pronósticos. Se desglosan los períodos de RV alta y baja y los extremos realizados. Un NSE positivo indica mejora frente a la media observada del tramo. La mejora frente a persistencia se lee en `ratio_mse` (<1) o en la diferencia de QLIKE (<0).

**Ejemplo leído de la tabla de test guardada para E4**, semilla 42, 393 031 orígenes por horizonte:

| Horizonte | NSE de RV | NSE de spot |
|---:|---:|---:|
| 1 min | 0,0607 | 0,5625 |
| 2 min | 0,1101 | 0,5318 |
| 3 min | 0,1187 | 0,5141 |
| 5 min | 0,1302 | 0,4845 |
| 10 min | 0,1114 | 0,4347 |

Estos valores corresponden a dos etiquetas con distinto grado de suavizado. Para atribuir una mejora a Fourier, wavelets o memoria, comparar modelos sobre la misma etiqueta y los mismos orígenes. Las salidas históricas de Colab pueden proceder de una configuración anterior a la que muestran las celdas editadas. El archivo de configuración de cada corrida permite identificarla.

## Configuración y artefactos

| Grupo | Qué controla |
|---|---|
| `DATA` | Resolución, horizontes, stride, lookbacks, splits, embargo, ventana móvil o expansiva y recursos de DuckDB |
| `EST` / `GARCH` | Ventanas de RV, Fourier, wavelets, histograma, órdenes candidatos de AR y parámetros fijos de GARCH |
| `CELL` / `ARCH` | Compuertas, inicialización, regularización, unidades, fusión, normalización, dropout y coherencia |
| `MEM` | Capacidad, admisibilidad, distancia, discretización, vecinos, temperatura y atención |
| `TRAIN` | Adam o AdamW, batch 64, hasta 12 épocas, tasa 0,001, clipping, parada temprana, precisión, semillas y pérdida por horizonte |
| `RUN` | Experimentos activos, sensibilidad y test final |

Las funciones principales son `feature_cache` (particiones diarias), `batches` (muestras), `network` y `memory_head` (modelos), `experiment` (corridas), `e8` (pares) y `sensitivity` (robustez). El flujo escribe:

- `features/<clave>/<día>.parquet` para reutilizar canales y etiquetas.
- `runs/<clave>/config.json` y `scaling.json` para identificar configuración y ajustes por fold.
- Por modelo, `pred.parquet`, `metrics.csv`, `resultados.csv` y `timing.json`. Para redes, también `model.json`, `best.weights.h5`, `history.csv` y `parameters.txt`. La validación interna del test final usa el subdirectorio `validation/`.
- `paired_vs_E4.csv` para comparaciones de RV y `resultados_validacion_test.csv` para el informe consolidado. La comparación secundaria escribe `paired_vs_10s.csv`.

### Comprobaciones y lectura metodológica

La sección sintética comprueba alineación de etiquetas, causalidad al perturbar datos futuros, estabilidad al reconstruir por tramos, positividad de las salidas, dimensiones, exclusión temporal en memoria y lectura de Parquet. La copia conserva el mensaje histórico de pruebas superadas. Esta publicación reproduce el archivo de Drive sin reentrenar los modelos.

El estimador Fourier y la elección de QLIKE se apoyan en las referencias del notebook. Ventanas, cortes concretos, tamaños de red y banco de memoria son decisiones experimentales del proyecto. [Mancino, Mariotti y Toscano](https://arxiv.org/pdf/2209.08967v1) · [Patton, comparación de pronósticos de volatilidad con proxies imperfectas](https://scholars.duke.edu/publication/792433)
