# Hallazgos del EDA Pset3

La base etiquetada conservó **450,078** filas y claves únicas. La reconstrucción del target coincidió en **450,078** casos; hubo 0 discrepancias y 0 etiquetas sin reconstrucción.

1. En R1 (todas las valoraciones Gold), la asociación monotónica global más grande entre las features comparadas y log1p(valor en t) fue **minutes_total_cur**: Spearman=0.555, N=231,603, jugadores=27,455. Es descriptiva y mezcla años y observaciones repetidas.

2. Para R3, la asociación punto-biserial global de mayor magnitud fue **age_completed**: r=0.268, N=450,078. IC95 bootstrap por jugador=[0.264, 0.272] cuando ese IC fue una comparación principal; las asociaciones de entidad conservan dependencia compartida no resuelta.

3. La tasa de depreciación por nivel de club fue de 8.9% en **1 resto <=P80** (N=156,187) y 18.3% en **5 P95-P97.5** (N=43,724). Los percentiles son relativos a una calibración temporal y no importes constantes.

Hipótesis con poco apoyo lineal: **height_in_cm** quedó cerca de cero frente a R3 (r=-0.002, N=442,846); esto no prueba ausencia de relación no lineal o por cohortes.

## Consecuencias para modelado

- Mantener el split temporal y la regla de maduración; no usar el periodo reservado para ajustar cortes o K.
- Tratar faltantes y ausencia de registros como estados distintos; no imputar automáticamente con cero.
- Revisar estabilidad por año/posición y redundancias antes de seleccionar variables; no seleccionar solo por correlación.
- Las asociaciones son descriptivas, no efectos causales de rendimiento, club o transferencia.

## Limitaciones pendientes

La fecha del hecho es un proxy de disponibilidad: no hay timestamp de publicación. Las dimensiones del jugador son snapshots. Los proxies económicos suman jugadores observados, no plantillas oficiales. Gold no identifica finales/fases decisivas con fiabilidad; por eso no se construyó `aporte_importantes`. El bootstrap por jugador no elimina dependencia entre jugadores del mismo club/competición, y los grupos con 1–2 ligas no admiten precisión inferencial.