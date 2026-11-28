# EDA 4 · Calidad de Gold y relación con el objetivo original

## Contexto

El perfil cubre 172 columnas de diez archivos. Incluye las cuatro dimensiones, las cuatro tablas de hechos, la tabla ancha de eventos y el CSV etiquetado. Los tamaños, tipos, faltantes y estadísticas se analizaron en el grano original de cada fuente. La tabla ancha se perfila con cuantiles aproximados y las tablas de origen con cuantiles exactos.

El objetivo es `TARGET_DEPRECIACION_40` a doce meses. Las asociaciones se calcularon por jugador y fecha de valoración, con los hechos de partidos, eventos y transferencias agregados antes de `t`. Para la etiqueta 0/1, Pearson es la correlación punto-biserial y resume la diferencia estandarizada entre clases. Spearman permite verificar la asociación por rangos cuando la distribución es asimétrica.

## Hallazgos

- **La ausencia de datos depende de su origen.** La tabla ancha contiene 3.998.645 filas y 64 columnas. El importe de transferencia falta en las filas que corresponden a otros hechos y también en 61.515 de las 175.130 transferencias (35,13 %). En la dimensión de jugador, faltan el vencimiento del contrato en el 36,99 % y el pie en el 11,73 % de las filas.
- **Los criterios de atípicos señalan proporciones diferentes.** La mediana del valor de mercado fue 500.000 EUR en la tabla de valoraciones. El IQR marcó 91.324 valores (13,93 %) y `|Z| ≥ 3` marcó 11.522 (1,76 %). En goles por participación, ambos cuartiles fueron cero y el IQR marcó 161.459 registros (8,53 %), frente a 16.785 (0,89 %) con Z-score. En ese caso, el rango intercuartílico colapsado hace que un conteo positivo pueda quedar marcado por una regla estadística aunque sea plausible.
- **La etiqueta original es desbalanceada.** Hubo 388.472 negativos, 61.606 positivos (13,69 %) y 205.617 valoraciones Gold sin etiqueta en el CSV. La mediana de edad fue 28 años en positivos y 24 en negativos. La edad tuvo punto-biserial de 0,268 y Spearman de 0,250 en 450.078 pares.
- **La escala monetaria cambia la lectura lineal.** Para el valor en `t`, Pearson fue 0,022 en euros y 0,114 al aplicar `log1p`. Spearman fue 0,127 en ambas escalas porque la transformación preserva el orden.

## Cambio de hipótesis

1. **De faltante genérico a dos causas observables.** Parte de la ausencia se explica por campos que solo aplican a ciertos hechos. Otra parte ocurre dentro de la fuente donde el campo sí aplica. La hipótesis revisada debe distinguir ambos casos antes de evaluar imputación o indicadores de disponibilidad.
2. **De atípico estadístico a registro que requiere revisión contextual.** La diferencia entre IQR y Z-score indica que el número de alertas depende de la asimetría y de la masa en cero. Para decidir si un registro requiere corrección, se necesitan reglas de dominio acordes al dato, como la unidad monetaria o el significado del conteo deportivo.
3. **De asociación lineal única a sensibilidad por escala.** Para el valor monetario, la hipótesis debe especificar si interesa la relación en euros, en logaritmos o por rangos. La edad mostró una asociación positiva en ambas medidas y merece contraste por año, posición y cobertura.

Fuentes del análisis. [Notebook](../EDA%20jupiternotebooks/EDA_4.ipynb) · [Inventario](../output/eda4/inventario_tablas.csv) · [Faltantes por hecho](../output/eda4/faltantes_obt_por_hecho.csv) · [Atípicos](../output/eda4/atipicos_iqr_zscore.csv) · [Clases del objetivo](../output/eda4/distribucion_target_12m.csv) · [Asociaciones](../output/eda4/relacion_target_gold_numericas.csv)
