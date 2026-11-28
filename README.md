# BTC: pronóstico multihorizonte de varianza y volatilidad

Investigación con LSTM, Fourier, wavelets causales y memoria histórica para pronosticar la variación de Bitcoin. La rama principal contiene ahora los notebooks; la rama histórica `LSTM_agg` conserva su propia versión.

## Entradas

| Notebook | Alcance |
|---|---|
| [LSTM_10seg_2325_v1](notebooks/LSTM_10seg_2325_v1.ipynb) | Dos objetivos, volatilidad local y RV acumulada; horizontes de 1, 2, 3, 5 y 10 minutos |
| [BTC_LSTM_r2_5s_v1](notebooks/BTC_LSTM_r2_5s_v1.ipynb) | Variante de análisis y modelización con RV agregada cada 5 segundos |

La primera implementación trabaja con cierres a 10 segundos, canales de RV/Fourier/wavelets, baselines y variantes de atención. La MODWT utiliza filtros unilaterales; el experimento E10 relaciona el componente del último minuto con la varianza acumulada. Los objetivos y las unidades se detallan en las celdas del notebook.

## Reproducir un experimento

1. Abrir el notebook en Colab y guardar una copia.
2. Ejecutar las dependencias y revisar el panel `RUN`, las rutas y el calendario.
3. Para la versión de 10 s, proporcionar `BTC_1s_2023_2025.parquet` mediante la ruta prevista o `BTC_PARQUET_PATH`. Revisar también `CACHE10`: un caché antiguo debe corresponder a la misma fuente y configuración.
4. Empezar con los baselines y una arquitectura pequeña. TensorFlow/Keras pueden usar GPU, pero la preparación con DuckDB y PyArrow trabaja principalmente en CPU.
5. Comparar en validación walk-forward; mantener `RUN['final']=False` durante selección y activar la evaluación final sólo con las decisiones congeladas.

Las salidas incluyen predicciones y métricas por objetivo, horizonte y partición. `NSE_R2` es una métrica; `r2` en los datos es una contribución de varianza. No sumar volatilidades como si fueran varianzas.

## Estado

La sincronización de noviembre de 2026 incorpora las versiones de Drive y limpia sus salidas en las copias de GitHub. No se repitió el entrenamiento ni se publican métricas nuevas. El desempeño de las arquitecturas adicionales sigue dependiendo de una corrida comparable frente a los baselines.

El repositorio conserva su visibilidad privada. [Manifiesto de fuentes](docs/source_manifest.json) · [Dependencias orientativas](requirements.txt).

## Verificación de esta publicación

[Informe estático por archivo](docs/validation.json). Valida estructura y sintaxis; no sustituye la ejecución con datos ni la evaluación de los modelos.
