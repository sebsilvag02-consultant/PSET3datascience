# EDA 3 · Variables intermedias y depreciación a seis meses

## Contexto

El objetivo es una caída de al menos el 40 % respecto al valor inicial. Se seleccionó la valoración posterior del mismo jugador más cercana a `t + 6 meses` dentro de ±65 días y, en caso de empate, la más tardía. Se mantuvieron las ventanas históricas de los intermedios ya construidos. La reconstrucción parte de todas las valoraciones Gold y su auditoría registra la candidata elegida, el desfase y el motivo de falta de seguimiento. Las asociaciones numéricas usan Pearson punto-biserial como medida principal y Spearman como contraste.

## Hallazgos

- **La clase positiva es poco frecuente.** Hubo 26.376 positivos entre 484.577 etiquetas conocidas (5,44 %). Las 171.118 valoraciones restantes quedaron sin etiqueta. En la submuestra con intermedios del CSV de doce meses, la tasa fue 4,77 % sobre 383.058 valoraciones. En el desarrollo maduro de seis meses fue 5,34 % sobre 258.078.
- **La edad conservó una asociación positiva.** La correlación punto-biserial fue 0,152 en Gold y 0,159 en desarrollo maduro. La tasa pasó del 2,66 % en el grupo de hasta 21 años (129.664 valoraciones) al 13,10 % en el grupo de 30 a 45 años (79.754).
- **El cambio de minutos aportó una señal más clara que los minutos acumulados.** La asociación punto-biserial fue −0,095 para el cambio entre ventanas (126.976 pares, 26,20 % de cobertura), frente a −0,026 para los minutos de la ventana reciente (183.769 pares). En desarrollo maduro, el cambio de minutos conservó el signo con −0,090 (65.304 pares).
- **Los horizontes clasifican de manera distinta las mismas valoraciones.** Al cruzar las auditorías por jugador y fecha, hubo 383.058 valoraciones con ambas etiquetas. En esa muestra, el 4,77 % fue positivo a seis meses y el 14,06 % a doce meses. Hubo 15.458 positivos en ambos horizontes, 2.797 solo a seis meses y 38.406 solo a doce meses. Son resultados de dos valoraciones seleccionadas alrededor de fechas distintas.

## Cambio de hipótesis

1. **De un mismo resultado adelantado a un objetivo específico del horizonte.** Incluso al comparar las mismas filas, las etiquetas de seis y doce meses difieren. La hipótesis revisada es que cada horizonte identifica patrones de depreciación parcialmente compartidos y requiere evaluar su cobertura y prevalencia por separado.
2. **De nivel a trayectoria de exposición.** El cambio de minutos merece más atención que el nivel acumulado para estudiar depreciación a seis meses. Su cobertura exige comprobar si la asociación se sostiene por posición y época entre jugadores con ambas ventanas observadas.
3. **De una distribución única a muestras con seguimiento distinto.** La prevalencia cambia al limitarse a las filas que ya tenían intermedios de doce meses. Las comparaciones de variables de contexto deben indicar la población elegible antes de extrapolar sus resultados al conjunto Gold con seguimiento a seis meses.

Fuentes del análisis. [Notebook](../EDA%20jupiternotebooks/EDA_3.ipynb) · [Seguimiento](../output/eda3/seguimiento_6m.csv) · [Asociaciones](../output/eda3/asociaciones_numericas.csv) · [Auditoría de seis meses](../output/eda3/auditoria_target_6m.parquet) · [Resumen de auditoría de doce meses](../output/eda/tablas/auditoria_target_resumen.csv)
