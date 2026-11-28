# Métricas técnicas y costo operativo de la depreciación

La comparación técnica mantiene **Average Precision (AP)** para las cuatro familias. La métrica de negocio mide las **caídas omitidas por cada 100 caídas reales**, el complemento del recall multiplicado por 100. Esto traduce el rendimiento a casos de depreciación grave que quedarían fuera de una revisión de riesgo.

## Métrica técnica

AP resume la relación entre precisión y recall a lo largo de los umbrales. Se usó para seleccionar candidatos en validación y es adecuada cuando la clase positiva representa una fracción pequeña del conjunto. La prueba principal incluyó 22.589 positivos de 158.846 valoraciones (14,22 %). La referencia de probabilidad constante obtuvo AP de 0,1422. ROC-AUC y Brier quedan como métricas complementarias para separación y error de probabilidad. [Métricas originales](../modelos/metricas.csv) · [Resultados por año](../modelos/metricas_por_anio.csv)

## Métrica de negocio

Se toma como supuesto operativo que el error más costoso es el **falso negativo**. Equivale a dejar fuera de revisión a un jugador cuya valoración finalmente cae al menos un 40 %. La métrica es `100 × FN / (VP + FN)`. Una cifra menor significa que se escapan menos caídas. La precisión y el número total de alertas cuantifican el costo operativo asociado al revisar más casos. Ambos acompañan la lectura del indicador de negocio para que alertar sobre todos los jugadores deje de ser una solución útil.

La corrida histórica eligió cada umbral maximizando F1 en validación. El indicador de caídas omitidas añade una lectura del riesgo de negocio a esos **umbrales congelados**. Para una evaluación futura, el umbral podrá elegirse en validación buscando el menor número de caídas omitidas con una capacidad máxima de revisión o una precisión mínima acordada. Los costos unitarios de cada error quedan por definir. [Umbrales congelados](../modelos/configuracion.json) · [Protocolo de validación](reporte_preparacion_validacion.md)

## Resultado de los dos finalistas

CatBoost y la red neuronal fueron primero y segundo por AP en la validación original, con 0,3583 y 0,3499 respectivamente. La tabla muestra sus cifras de la prueba retrospectiva ya ejecutada.

| Modelo | AP de prueba | Umbral | Caídas omitidas | Omitidas por 100 caídas | Precisión | Alertas |
|---|---:|---:|---:|---:|---:|---:|
| CatBoostClassifier | 0,3678 | 0,1649 | 10.268 | 45,46 | 33,66 % | 36.602 |
| Red neuronal sigmoide | 0,3472 | 0,1601 | 13.344 | 59,07 | 37,12 % | 24.908 |

CatBoost detectó 3.076 caídas adicionales frente a la red y generó 8.618 alertas falsas adicionales. Su ventaja en AP coincide con una mayor detección al umbral elegido, a cambio de más revisiones. La elección del umbral operativo depende de cuántas alertas pueda revisar el equipo. [Matriz de confusión y métricas](../modelos/metricas.csv)
