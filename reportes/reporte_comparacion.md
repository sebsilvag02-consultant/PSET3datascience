# Comparación de modelos de depreciación

**CatBoostClassifier** obtuvo el mayor Average Precision en la prueba con seguimiento completo (0.3678), frente a 0.3472 de Red neuronal sigmoide 8 × 10 y 0.1422 de la referencia constante. El modelo seleccionado por rendimiento en validación fue **CatBoostClassifier**.

## Objetivo y separación temporal

Se predice `TARGET_DEPRECIACION_40` del EDA original, una caída de al menos 40 % para la valoración posterior más cercana al aniversario de doce meses, dentro de ±65 días. Se usan únicamente filas con etiqueta conocida y la unidad es jugador × fecha de valoración.

- **Entrenamiento.** 160.389 observaciones con etiqueta cerrada antes del 2019-01-01. Se purgaron 37.527 filas por maduración.
- **Validación.** 35.861 observaciones desde el 2019-01-01 con etiqueta cerrada antes del 2021-03-22. Se purgaron 42.127 filas por maduración.
- **Prueba principal.** 158.846 observaciones desde el 2021-03-22, con 22.589 positivos (14.22%). El seguimiento alcanza el 2026-06-12. Las 15.328 filas de la cola con ventana aún abierta se incluyen solo en la sensibilidad `prueba_eda_completa` de la tabla de métricas.

La fecha de cierre de etiqueta es `t + 12 meses calendario + 65 días`. Esta regla permite que aparezca una valoración más cercana a la fecha objetivo durante toda la ventana. La división y las auditorías comprueban explícitamente el cierre y la fecha futura seleccionada. Las fechas, IDs, valor futuro, proporción futura, objetivo y marcas de partición se reservaron como metadatos de control o respuesta.

## Variables y ajuste

Los cuatro modelos usan las mismas 24 variables de entrada. Incluyen edad, valor en la fecha actual, historial disponible al corte, minutos y tasas de partidos, transferencias pasadas y proxies económicos mensuales que excluyen la contribución del jugador. Partidos y transferencias usan hechos estrictamente anteriores a la fecha de valoración. Los proxies usan contribuciones estrictamente anteriores al primer día del mes. Se excluyeron atributos de plantilla que solo existen como instantáneas actuales, identificadores y categorías económicas recalibradas.

La imputación por mediana, los indicadores de ausencia y el escalado de la red y la regresión se ajustaron exclusivamente en entrenamiento. La validación cronológica eligió hiperparámetros por Average Precision y umbrales que maximizaban F1. Para CatBoost, LogLoss en validación fijó la parada de las iteraciones de cada candidato. La etapa de prueba se ejecutó con los modelos y umbrales seleccionados, conservando el ajuste original sobre entrenamiento.

| Modelo | Configuración elegida |
|---|---|
| Regresión logística | C=0.1 |
| Árbol de decisión | max_depth=12, min_samples_leaf=300 |
| CatBoostClassifier | depth=5, learning_rate=0.07, max_iter=450, arboles_elegidos=28 |
| Red neuronal sigmoide 8 × 10 | epoca=24, learning_rate=0.0075, capas_ocultas=[10, 10, 10, 10, 10, 10, 10, 10], activacion=sigmoide, inicializacion=ortogonal centrada |

## Rendimiento en la prueba temporal

| Modelo | AP (IC 95 %) | ROC-AUC | F1 | Precisión | Exhaustividad | Brier | Umbral |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoostClassifier | 0.3678 [0.3595, 0.3766] | 0.7576 | 0.4163 | 0.3366 | 0.5454 | 0.1080 | 0.1649 |
| Red neuronal sigmoide 8 × 10 | 0.3472 [0.3388, 0.3559] | 0.7374 | 0.3893 | 0.3712 | 0.4093 | 0.1113 | 0.1601 |
| Regresión logística | 0.3394 [0.3304, 0.3473] | 0.7421 | 0.3953 | 0.3592 | 0.4394 | 0.1118 | 0.1597 |
| Árbol de decisión | 0.3378 [0.3289, 0.3471] | 0.7307 | 0.3975 | 0.3202 | 0.5240 | 0.1104 | 0.1450 |
| Referencia constante de entrenamiento | 0.1422 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.1222 | 0.5000 |

Average Precision resume la curva precisión–exhaustividad y es la métrica principal por la baja prevalencia. La referencia asigna a todas las filas la prevalencia de entrenamiento y usa 0,5 como umbral. El intervalo de AP remuestrea jugadores completos (120 réplicas con los modelos fijos). La tabla de métricas incluye diferencias pareadas de AP respecto al modelo elegido en validación, LogLoss y la matriz de confusión.

![Curvas de precisión–exhaustividad y calibración](../modelos/comparacion.png)

## Lectura y alcance

- CatBoostClassifier registró AP de 0.3470 en 2024 (36.690 filas) y de 0.5154 en 2025 (3.008 filas), los extremos registrados por año de prueba. El último año contiene solo las fechas con ventana de seguimiento completa.
- Se permiten jugadores repetidos en periodos distintos para representar predicción en fechas futuras de la misma población. El remuestreo por jugador capta esa dependencia dentro de prueba. La generalización a jugadores completamente nuevos y la dependencia entre jugadores del mismo club quedan abiertas.
- El EDA original ya describía parte del periodo de prueba. Esta comparación es retrospectiva y se separa cronológicamente durante el ajuste. Las fuentes registran fechas de los hechos y pueden contener correcciones o cargas tardías. Una validación prospectiva requeriría fechas de disponibilidad real.
- El rendimiento corresponde a valoraciones con seguimiento elegible según el objetivo. La tabla de sensibilidad conserva el segmento de evaluación original del EDA para mostrar cuánto cambia al añadir las valoraciones con candidata observada pero ventana aún abierta.

## Archivos y reproducción

Las cuatro canalizaciones `.joblib` reciben un `DataFrame` con las columnas de `variables.csv` y devuelven probabilidades con `predict_proba(X)[:, 1]`. Los umbrales están en `configuracion.json`. El archivo CatBoost nativo `.cbm` se acompaña de la canalización serializada que contiene su imputador.

Con los intermedios del EDA disponibles, instala `requirements-modelos.txt` y ejecuta `python modelos/entrenar.py` desde la raíz del proyecto.

[Métricas y umbrales](../modelos/metricas.csv) · [Métricas por año](../modelos/metricas_por_anio.csv) · [Particiones](../modelos/particiones_temporales.csv) · [Auditoría temporal](../modelos/auditoria_temporal.json) · [Variables](../modelos/variables.csv) · [Ajuste en validación](../modelos/ajuste_validacion.csv) · [Configuración](../modelos/configuracion.json) · [Predicciones de prueba](../modelos/predicciones_prueba.parquet)
