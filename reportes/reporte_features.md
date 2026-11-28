# Variables derivadas para anticipar la depreciación

La predicción se emite al conocer la valoración del jugador en la fecha `t`. El objetivo identifica caídas de al menos el 40 % en la valoración seleccionada alrededor de `t + 12 meses`. Las tres variables de este informe ya forman parte de las 24 entradas de los cuatro modelos. Su evidencia exploratoria se complementa con correlaciones punto-biseriales calculadas sobre pares disponibles de entrenamiento y validación de la corrida original. [Definición y cobertura de las 24 variables](../modelos/variables.csv) · [Código de construcción](../modelos/entrenar.py)

## Cambio de minutos jugados

`minutes_total_delta` resta los minutos de `[t − 24 meses, t − 12 meses)` a los de `[t − 12 meses, t)`. Requiere partidos observados y minutos completos en ambas ventanas. Una caída de minutos produce un valor negativo.

- **Evidencia.** En el EDA original el cambio de minutos tuvo una asociación de −0,119 con la depreciación a doce meses (115.538 pares). La asociación de los minutos acumulados fue 0,017 (165.524 pares). Esto motivó incorporar la trayectoria de exposición además de su nivel. La asociación del cambio fue −0,108 en entrenamiento (33.910 pares) y −0,116 en validación (10.653 pares). El 78,86 % de las filas de entrenamiento carecía de ambas ventanas comparables, así que la evidencia corresponde al subconjunto observado. [Asociaciones del EDA](../output/eda/tablas/asociaciones_largas.csv) · [Cobertura](../modelos/variables.csv)
- **Disponibilidad en inferencia.** Todos los partidos utilizados son estrictamente anteriores a `t`. La variable permanece ausente cuando falta la cobertura requerida. [Auditoría temporal](../modelos/auditoria_temporal.json)
- **Codificación.** Numérica continua en minutos. El `Pipeline` agrega un indicador de ausencia, imputa la mediana del entrenamiento y escala la entrada para la regresión logística y la red neuronal.

## Cambio histórico del valor de mercado

`log_valuation_change_12m` calcula `ln(V(t) / V_ref)`. `V_ref` es la última valoración disponible en o antes de `t − 12 meses`. El cociente se calcula cuando esa referencia es positiva. El logaritmo representa el cambio proporcional en una escala común para jugadores con valores muy distintos.

- **Evidencia.** La asociación con la etiqueta futura fue −0,181 sobre 132.772 pares de entrenamiento y −0,141 sobre 31.364 de validación. La variable incorpora la trayectoria del valor además del precio de hoy. El modelo también recibe la antigüedad de la referencia para distinguir observaciones recientes de referencias más antiguas. [Definición y cobertura](../modelos/variables.csv)
- **Disponibilidad en inferencia.** `V(t)` está disponible porque la predicción se emite después de conocer la valoración de `t`. `V_ref` proviene del historial previo al corte. El valor futuro utilizado en la etiqueta pertenece a la auditoría. [Código de construcción](../modelos/entrenar.py) · [Auditoría temporal](../modelos/auditoria_temporal.json)
- **Codificación.** Numérica continua. Si falta la referencia o el valor histórico seleccionado carece de un valor positivo, se conserva el faltante para que el `Pipeline` lo trate junto con su indicador de ausencia.

## Valor económico observado del club sin el jugador

`club_log_ex_player_cur` aplica `log1p` a la suma de las últimas cotizaciones observables de los jugadores del club en el corte mensual, descontando la contribución del futbolista evaluado cuando estaba incluida. El proxy representa el contexto económico observado del club.

- **Evidencia.** El EDA original mostró una asociación de 0,099 con la depreciación futura (440.696 pares). El signo se sostuvo en entrenamiento (0,075, 156.633 pares) y validación (0,110, 35.117 pares). Al descontar al jugador, el proxy resume principalmente el valor observado de sus compañeros. [Asociaciones del EDA](../output/eda/tablas/asociaciones_largas.csv) · [Definición y cobertura](../modelos/variables.csv)
- **Disponibilidad en inferencia.** El club se identifica en la valoración de `t`. El primer día de su mes fija el corte y la agregación usa únicamente cotizaciones estrictamente anteriores a ese día, con antigüedad máxima de 365 días. Este diseño supone que los hechos se conocían en la fecha registrada, dado que las fuentes históricas carecen de fechas de publicación. [Auditoría temporal](../modelos/auditoria_temporal.json) · [Construcción del proxy](../eda_pipeline.py)
- **Codificación.** Numérica continua con `log1p`. El identificador del club sirve para unir registros y queda fuera de las entradas del modelo.

Las tres variables son numéricas y usan el tratamiento del modelo correspondiente. Para una categoría nominal futura con historial verificable, la rama categórica podrá aprender un `OneHotEncoder(handle_unknown="ignore")` dentro de cada fold. Las asociaciones observadas justifican probar estas variables. Su aporte incremental se mediría comparando el modelo completo con el modelo sin cada variable o familia en los mismos folds temporales. [Diseño de validación](reporte_preparacion_validacion.md)
