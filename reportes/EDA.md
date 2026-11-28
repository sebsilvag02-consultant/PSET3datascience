# EDA 1 · Valoraciones, historial y depreciación a doce meses

## Contexto

La unidad de análisis es una valoración real de un jugador en la fecha `t`. El notebook estudia tres respuestas distintas. R1 es el valor en `t`. R2 es el cambio histórico de valor, calculado con una valoración próxima a `t − 12 meses` o con la última valoración disponible hasta esa fecha. R3 es `TARGET_DEPRECIACION_40`, que vale 1 si el valor futuro seleccionado cae al menos un 40 %. Para R3 se elige, entre las valoraciones posteriores del mismo jugador, la más cercana a `t + 12 meses` dentro de ±65 días. Las fechas sin seguimiento admisible quedan con etiqueta desconocida.

Gold contiene 655.695 valoraciones de 41.494 jugadores. La reconstrucción reprodujo las 450.078 etiquetas del CSV sin discrepancias. De ellas, 61.606 fueron positivas (13,69 %). Los intermedios deportivos usan dos ventanas sucesivas de doce meses anteriores a `t`. La evaluación temporal comienza el 22 de marzo de 2021 y el conjunto de desarrollo maduro conserva 240.228 observaciones cuyo valor futuro se observó antes de esa fecha.

## Hallazgos

- **Nivel actual.** Los minutos de los últimos doce meses se asociaron con un mayor valor en `t` (Spearman = 0,555, 231.603 pares de 27.455 jugadores). Su asociación con la etiqueta futura fue considerablemente menor (punto-biserial = 0,017, 165.524 pares).
- **Cambio histórico.** El aumento de minutos entre ventanas se asoció con un mayor cambio histórico del valor. Spearman fue 0,475 con la referencia del CSV (110.641 pares) y 0,440 con la última valoración disponible hasta el aniversario pasado (114.484 pares). Las ventanas deportivas y el cambio de valor cubren periodos relacionados, así que la comparación describe movimientos simultáneos.
- **Depreciación a doce meses.** La edad registró una correlación punto-biserial de 0,268 (450.078 pares, IC 95 % de 0,264 a 0,272 mediante remuestreo por jugador). El cambio de minutos tuvo una asociación negativa de −0,119 en las 115.538 filas con ambas ventanas observadas. La estatura quedó cerca de cero (−0,002, 442.846 pares).
- **Contexto del club.** La tasa observada pasó del 8,88 % en el bloque hasta P80 (156.187 valoraciones) al 18,30 % en P95–P97,5 (43.724). En P99–P100 fue 18,08 % (19.550). Los grupos se basan en proxies de jugadores observados y percentiles calibrados con criterios temporales.

## Cambio de hipótesis

1. **Exposición deportiva.** La hipótesis de una relación general entre más minutos y mejores perspectivas se divide por respuesta. Los minutos acumulados describen el nivel de valor y el cambio de minutos merece una prueba separada para depreciación futura.
2. **Contexto económico.** La hipótesis de un gradiente continuo por nivel del club pierde apoyo en la cola alta. La formulación revisada plantea una diferencia entre el bloque inferior y los niveles altos, seguida de una posible meseta que debe comprobarse dentro de cohortes comparables.
3. **Perfil del jugador.** La edad gana prioridad como variable descriptiva a doce meses. La estatura pierde prioridad como predictor individual de asociación lineal global. Ambas conclusiones quedan sujetas a validación temporal y al análisis de efectos compartidos entre jugadores del mismo club.

Fuentes del análisis. [Notebook](../EDA%20jupiternotebooks/EDA.ipynb) · [Auditoría del objetivo](../output/eda/tablas/auditoria_target_resumen.csv) · [Asociaciones](../output/eda/tablas/asociaciones_largas.csv) · [Tasas por categoría](../output/eda/tablas/contingencias_target_categoricas.csv) · [Partición temporal](../output/eda/tablas/particion_temporal.csv)
