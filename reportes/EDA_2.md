# EDA 2 · Variables intermedias y valoración actual

## Contexto

El análisis explica diferencias en el valor de mercado en la fecha real de valoración. Se incluyeron 655.694 valoraciones positivas de 41.494 jugadores. Los intermedios deportivos y de perfil se evaluaron sobre Gold según su disponibilidad. El contexto económico, los eventos y las transferencias se evaluaron en las 450.078 valoraciones que ya tenían estos intermedios, procedentes de la base etiquetada a doce meses.

Spearman mide la asociación siguiendo el orden de los valores y es la medida principal ante una respuesta monetaria asimétrica. Pearson sobre `log1p(valor en EUR)` complementa la lectura lineal. Se excluyeron las variables calculadas directamente con el valor de la propia fecha para evitar relaciones circulares.

## Hallazgos

- **Los minutos recientes describen el nivel de valor.** Spearman fue 0,555 y Pearson fue 0,570 en 231.603 pares. La cobertura de esta comparación fue del 35,32 % de las valoraciones positivas. En las cuatro posiciones principales, Spearman se mantuvo positivo, entre 0,533 en defensa y 0,609 en portería.
- **Nivel y cambio de exposición cuentan historias distintas.** El cambio de minutos entre ventanas tuvo Spearman de 0,097 (156.522 pares), por debajo de los minutos acumulados. Las contribuciones por 90 minutos registraron Spearman de 0,343 y Pearson de 0,072 sobre los mismos 231.603 pares. La relación observada se aprecia mejor en el orden de las valoraciones que en una relación lineal sobre el logaritmo.
- **El contexto del club conserva asociación al descontar al jugador.** El proxy económico del club, excluida la contribución previa del propio jugador cuando estaba presente, tuvo Spearman de 0,470 (440.696 pares). El cambio de ese proxy tuvo Spearman de 0,094 (382.364 pares). Esta comparación corresponde a la submuestra con intermedios del CSV y puede compartir variación por año, liga y exposición.

## Cambio de hipótesis

1. **De mejora reciente a exposición acumulada.** Para estudiar cuánto vale un jugador en `t`, los datos dan más apoyo al nivel de exposición de los últimos doce meses que a la mejora entre ventanas. Conviene contrastar edad, minutos y posición dentro del mismo periodo.
2. **De rendimiento lineal a asociación por rangos.** La diferencia entre Pearson y Spearman para las contribuciones por 90 orienta la hipótesis hacia relaciones distintas según el rango de rendimiento y los minutos observados. Los resultados por posición y quintil permiten explorar esa forma.
3. **De crecimiento del club a nivel de contexto.** La asociación descriptiva se concentra en el nivel económico observado del club. Queda abierta la hipótesis de si aporta información adicional al comparar jugadores de edad y exposición similares en ligas y periodos comparables.

Fuentes del análisis. [Notebook](../EDA%20jupiternotebooks/EDA_2.ipynb) · [Muestras](../output/eda2/muestras.csv) · [Asociaciones numéricas](../output/eda2/asociaciones_numericas.csv) · [Respuesta por quintil](../output/eda2/respuesta_por_quintil.csv)
