# PSET3 Data Science

El proyecto analiza las valoraciones de futbolistas y compara cuatro modelos para anticipar una caída de al menos el 40 % en el valor de mercado a doce meses. Incluye el EDA, sus análisis complementarios y una evaluación cronológica de la red neuronal, el árbol, la regresión logística y CatBoost.

- [Notebooks del EDA](EDA%20jupiternotebooks/)
- [Reportes del proyecto](reportes/)
- [Comparación de los cuatro modelos](reportes/reporte_comparacion.md)
- [Auditoría de la separación temporal](modelos/auditoria_temporal.json)

## CSV necesarios

Coloca estos **nueve archivos** en la raíz del proyecto, junto a `eda_pipeline.py`. Usa una misma versión de las tablas Gold y del CSV etiquetado para conservar la correspondencia entre jugador, fecha de valoración y etiqueta.

| Grupo | Archivos | Uso |
|---|---|---|
| Dimensiones Gold | `dim_player.csv`, `dim_club.csv`, `dim_competition.csv`, `dim_date.csv` | Contexto de jugadores, clubes, competiciones y calendario |
| Hechos Gold | `fact_player_valuation.csv`, `fact_player_match.csv`, `fact_match_event.csv`, `fact_transfer.csv` | Valoraciones, participaciones, eventos y transferencias |
| Etiquetas | `modelo_etiquetado(1).csv` o `modelo_etiquetado.csv` | Base de referencia del objetivo a doce meses. Basta con una copia. |

`obt_football_events.csv` es un archivo adicional que **solo necesita el EDA 4** para perfilar la tabla ancha de eventos. La generación de los intermedios, el EDA 2, el EDA 3 y el entrenamiento pueden ejecutarse con los nueve archivos anteriores. Conserva localmente los CSV grandes que aparecen en `.gitignore` para ejecutar las etapas que los usan. [Reglas de exclusión](.gitignore) · [Configuración de rutas](eda_pipeline.py) · [Inventario del EDA](output/eda/tablas/inventario_fuentes.csv)

## Reproducción local

Usa Python 3.12 y ejecuta los comandos desde la raíz del proyecto. Reserva varios GiB de espacio para los CSV, el entorno y la base analítica. Ejemplo en PowerShell.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-eda.txt -r modelos/requirements-modelos.txt

# Genera los intermedios Parquet y DuckDB en output/eda/intermedios/.
.\.venv\Scripts\python.exe build_notebook.py --execute

# Ejecuta los análisis complementarios que necesites.
.\.venv\Scripts\python.exe run_eda_followups.py 2 3
# Requiere además obt_football_events.csv.
.\.venv\Scripts\python.exe run_eda_followups.py 4

# Entrena y compara los cuatro modelos con los intermedios del EDA original.
.\.venv\Scripts\python.exe modelos/entrenar.py
```

En Linux o macOS, crea el entorno con `python3.12 -m venv .venv` y usa `.venv/bin/python` para los demás comandos. Los generadores ejecutan sus notebooks desde la raíz y guardan allí las copias de trabajo. Los notebooks de entrega se conservan en [`EDA jupiternotebooks/`](EDA%20jupiternotebooks/). Las tablas y figuras se escriben en `output/`. Los modelos entrenados, métricas y el reporte regenerado se escriben en `modelos/`.

## Archivos grandes y primer push

Las reglas de exclusión cubren el entorno local, los intermedios regenerables y los CSV grandes. Los archivos que superan el límite de 100 MiB por archivo de GitHub son los siguientes. [Límites de archivos en GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

| Archivo | Tamaño local aproximado |
|---|---:|
| `obt_football_events.csv` | 1.808 MiB |
| `output/eda/intermedios/eda.duckdb` | 1.649 MiB |
| `fact_player_match.csv` | 170 MiB |
| `fact_match_event.csv` | 147 MiB |

El CSV etiquetado también se excluye porque supera el umbral de advertencia de 50 MiB de GitHub. Los intermedios se reconstruyen con `build_notebook.py --execute`.

Al preparar estos archivos, el commit local `2536340` ya contenía los cuatro archivos por encima del límite. `.gitignore` se aplica a archivos sin seguimiento. Para publicar, el historial enviado debe quedar libre de esos blobs, por ejemplo al preparar una rama limpia. Un commit posterior que retire los archivos del árbol conserva los blobs en sus commits anteriores. [Archivos grandes en el historial](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github#removing-files-from-a-repository-s-history)

Comprueba si todavía hay archivos ignorados bajo seguimiento y cuál es el historial que se enviaría.

```powershell
git status --short --branch
git ls-files -ci --exclude-standard
git log --oneline --decorate
```
