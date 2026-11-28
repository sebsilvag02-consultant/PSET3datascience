# Preparación de datos y validación temporal

El objetivo es predecir la depreciación a doce meses en observaciones cronológicamente posteriores a las usadas para ajustar el modelo. El control temporal aplica tanto a la disponibilidad de las variables en `t` como al cierre de la etiqueta. Una etiqueta se considera madura al cumplirse `t + 12 meses calendario + 65 días`, cuando cierra la búsqueda de la valoración futura más cercana al aniversario. [Comparación ejecutada](reporte_comparacion.md) · [Auditoría](../modelos/auditoria_temporal.json)

## Preparación ejecutada

Los cuatro modelos recibieron las mismas 24 entradas numéricas. El `Pipeline` de `modelos/entrenar.py` aprendió la imputación por mediana y los indicadores de ausencia solo con entrenamiento. La regresión logística y la red incluyeron `StandardScaler` ajustado con esas mismas filas. El árbol y CatBoost usaron las variables en su escala original. Los artefactos serializados contienen los pasos de preparación y el clasificador. La implementación ejecutada define la preparación directamente en el script y usa un `Pipeline` numérico; la versión con `ColumnTransformer` en `src/pipeline.py` forma parte del protocolo de la siguiente sección. [Código y transformaciones](../modelos/entrenar.py) · [Variables](../modelos/variables.csv)

## Partición ejecutada

| Conjunto | Regla cronológica | Valoraciones | Uso |
|---|---|---:|---|
| Entrenamiento | Observación y etiqueta cerradas antes del 1 de enero de 2019 | 160.389 | Ajuste de las transformaciones y candidatos |
| Validación | Observaciones desde el 1 de enero de 2019 y etiquetas cerradas antes del 22 de marzo de 2021 | 35.861 | Comparación de candidatos, hiperparámetros y umbrales |
| Prueba principal | Observaciones desde el 22 de marzo de 2021 con ventana completa al cierre de Gold | 158.846 | Evaluación de los cuatro modelos congelados |

La corrida usó un solo bloque de validación cronológica. En los límites se purgaron 37.527 filas de entrenamiento y 42.127 de validación cuyas etiquetas seguían abiertas. Las 15.328 observaciones de prueba con candidata observada y ventana incompleta se incluyeron únicamente en el análisis de sensibilidad. La corrida original evaluó a los cuatro modelos en prueba y esos resultados ya están disponibles. [Particiones y fechas máximas](../modelos/particiones_temporales.csv) · [Resultados de las muestras](../modelos/metricas.csv)

## Protocolo para la validación cruzada

La preparación se centralizará en `src/pipeline.py` con una función que construya un `Pipeline` de scikit-learn. Su primer paso será un `ColumnTransformer` con listas explícitas de columnas. El notebook de modelado importará esa función. Cada ajuste de la canalización incluirá las siguientes ramas.

- **Numérica.** `SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)`. Añadir `StandardScaler` para la regresión logística y la red neuronal. Las cuatro familias mantienen las mismas entradas de origen.
- **Categórica.** Al incorporar una categoría nominal disponible al corte, aplicar imputación con una categoría explícita de ausencia y `OneHotEncoder(handle_unknown="ignore")`. En la base actual todas las entradas son numéricas.

La separación exterior fija una única fecha entre desarrollo y prueba. En el bloque de desarrollo se usa `TimeSeriesSplit` sobre las **fechas únicas de valoración** ordenadas, con entrenamiento expansivo. Se asignan todas las observaciones del mismo día al mismo bloque. Antes de ajustar cada fold se retiran sus filas de entrenamiento cuya etiqueta cierre el día de inicio de validación o después. La purga se calcula por fecha calendario porque el panel tiene un número irregular de observaciones por día. El escalado, la imputación y una eventual codificación se aprenden dentro de cada fold.

La separación temporal reproduce una predicción sobre fechas futuras, con jugadores que pueden reaparecer. `GroupKFold` responde a una pregunta distinta sobre generalización a jugadores nuevos. Una división aleatoria o estratificada mezclaría fechas de valoración y podría permitir que el entrenamiento se beneficiara de información posterior al periodo de validación.

### Comprobación de cortes internos

Se comprobó el esquema sobre las 233.777 filas de desarrollo cuyas etiquetas habían cerrado antes del 22 de marzo de 2021. `TimeSeriesSplit(n_splits=3, test_size=352)` genera tres bloques de validación de 352 fechas únicas, comenzando en 2016. Los datos previos amplían el entrenamiento. La tabla verifica microdatos y fechas después de la purga, sin estimar modelos ni métricas de esos folds.

| Fold | Periodo de validación | Filas de ajuste tras purga | Filas de validación | Positivos en validación | Último cierre en ajuste |
|---|---|---:|---:|---:|---|
| 1 | 2016-01-01 a 2017-05-16 | 86.589 | 36.338 | 4.890 | 2015-12-31 |
| 2 | 2017-05-17 a 2018-09-04 | 119.187 | 40.592 | 5.342 | 2017-05-14 |
| 3 | 2018-09-06 a 2020-01-15 | 157.886 | 45.739 | 6.764 | 2018-09-05 |

Los hiperparámetros y los dos finalistas se elegirán por Average Precision media de los folds. Los umbrales operativos se fijarán con predicciones de validación interna. La evaluación confirmatoria requiere un **nuevo hold-out cronológico** con etiquetas maduras, reservado antes de consultar sus resultados. Se abrirá una sola vez con el ganador y el segundo de validación. El periodo de prueba ya consultado queda como comparación retrospectiva. [Definición de métricas](reporte_metricas.md)
