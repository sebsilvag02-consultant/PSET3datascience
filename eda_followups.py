"""Análisis complementarios de valor actual, depreciación y fuentes Gold."""

from __future__ import annotations

import json
import re
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata


ROOT = Path(__file__).resolve().parent
PREVIOUS = ROOT / 'output' / 'eda'
INTER = PREVIOUS / 'intermedios'
TARGET = 'target_depreciacion_40'
TARGET6 = 'target_depreciacion_40_6m'
SHARED_KEYS = {'player_id', 'observation_date', 'valuation_year', 'position'}
CONFIG = json.loads((PREVIOUS / 'config_eda.json').read_text(encoding='utf-8'))
TOLERANCE = int(CONFIG['future_tolerance_days'])
EVAL_START = pd.Timestamp(CONFIG['evaluation_start'])
CATEGORIES = {
    'position', 'sub_position', 'foot', 'age_group', 'sports_availability',
    'foot_position_interaction', 'age_position_interaction', 'performance_position_interaction',
    'club_group_p80_cur', 'club_group_p80_py', 'competition_group4_cur',
    'competition_group4_py', 'club_level_transition', 'competition_level_transition',
    'foot_csv', 'position_csv', 'sub_position_csv',
}
CURRENT_VALUE_DERIVATIVES = {
    'market_value_in_eur', 'log_market_value', 'variacion_previa_12m_pct',
    'history_compat_change_pct', 'valuation_change_asof_pct',
}
METADATA = {
    'temporal_partition', 'development_mature', 'evaluation', 'valuation_year',
    'valuation_quarter', 'valuation_month', 'calibration_clubs', 'calibration_competitions',
}
FOCUS = {
    'age_completed', 'n_matches_cur', 'minutes_total_cur', 'minutes_total_delta',
    'contributions_per90_cur', 'club_log_ex_player_cur', 'competition_log_ex_player_cur',
    'n_transfers_cur', 'event_primary_count_cur', 'log_market_value', 'market_value_in_eur',
    'stature_cm', 'club_stadium_seats_snapshot',
}


def folder(eda: int) -> Path:
    out = ROOT / 'output' / f'eda{eda}'
    out.mkdir(parents=True, exist_ok=True)
    return out


def export(df: pd.DataFrame, out: Path, name: str) -> pd.DataFrame:
    df.to_csv(out / f'{name}.csv', index=False, encoding='utf-8-sig')
    return df


def sql_path(path: Path) -> str:
    return "'" + path.as_posix().replace("'", "''") + "'"


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def parquet(name: str) -> str:
    return f'read_parquet({sql_path(INTER / (name + ".parquet"))})'


def conn() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(config={'threads': 4, 'memory_limit': '3GB'})


def feature_family(name: str) -> str:
    if re.search(r'transfer|fee', name):
        return 'Transferencias'
    if name.startswith(('club_', 'competition_', 'country_', 'own_')):
        return 'Contexto económico / entidad'
    if re.search(r'^event_|^events_', name):
        return 'Eventos'
    if re.search(r'valor|valuation_change|history|contribution_cur|market_value', name):
        return 'Historial de valoración'
    if re.search(r'match|minutes|goals|assists|win|start|captain|card|discipline|per90|contributions|appearance|_window', name):
        return 'Rendimiento / cobertura'
    return 'Perfil y disponibilidad'


def select_features(schema: list[tuple[str, str]], eda: int) -> pd.DataFrame:
    rows = []
    for name, dtype in schema:
        if name in SHARED_KEYS and name != 'position':
            reason = 'clave o eje de estratificación'
        elif re.search(r'(^|_)(future|futura|futuro|target|horizonte)(_|$)|^proporcion_valor', name):
            reason = 'etiqueta o información futura'
        elif re.search(r'(^|_)(id|date|key)(_|$)', name) or name in METADATA:
            reason = 'identificador, fecha o control de calibración/partición'
        elif eda == 2 and name in CURRENT_VALUE_DERIVATIVES:
            reason = 'idéntica o derivada de la valoración que se explica'
        elif name in CATEGORIES:
            reason = 'categórica'
        elif re.search(r'INT|DOUBLE|DECIMAL|FLOAT|REAL|BOOLEAN', dtype):
            reason = 'numérica'
        else:
            reason = 'texto fuera del conjunto de categorías analizadas'
        rows.append({'variable': name, 'tipo': dtype, 'familia': feature_family(name), 'tratamiento': reason})
    return pd.DataFrame(rows)


def load_intermediates(eda: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Proyecta las features auditadas y alinea las bases por jugador-fecha."""
    with conn() as db:
        gold = parquet('base_r1_gold')
        labeled = parquet('base_eda_etiquetada')
        gold_schema = db.execute(f'DESCRIBE SELECT * FROM {gold}').fetchall()
        label_schema = db.execute(f'DESCRIBE SELECT * FROM {labeled}').fetchall()
        gold_names = {row[0] for row in gold_schema}
        all_schema = [(row[0], row[1]) for row in gold_schema]
        all_schema.extend((row[0], row[1]) for row in label_schema if row[0] not in gold_names)
        features = select_features(all_schema, eda)
        features['alcance_origen'] = np.where(features.variable.isin(gold_names), 'Gold', 'intermedios CSV 12m')
        eligible = features[features.tratamiento.isin(['numérica', 'categórica'])].variable.tolist()
        select = [f'g.{ident(c)}' for c in sorted(SHARED_KEYS | {'market_value_in_eur', 'log_market_value'})]
        for name in eligible:
            if name in SHARED_KEYS or name in {'market_value_in_eur', 'log_market_value'}:
                continue
            alias = 'g' if name in gold_names else 'e'
            select.append(f'{alias}.{ident(name)}')
        select.append('(e.player_id IS NOT NULL) AS tiene_intermedios_csv_12m')
        if eda == 3:
            select.append(f'u.{TARGET6}')
            select.append('u.particion_6m')
        audit = build_target6(db) if eda == 3 else pd.DataFrame()
        six_join = 'LEFT JOIN auditoria_6m u USING(player_id, observation_date)' if eda == 3 else ''
        df = db.execute(f'''
            SELECT {', '.join(select)} FROM {gold} g
            LEFT JOIN {labeled} e USING(player_id, observation_date) {six_join}
        ''').df()
        expected = db.execute(f'SELECT count(*) FROM {gold}').fetchone()[0]
        if len(df) != expected or df.duplicated(['player_id', 'observation_date']).any():
            raise ValueError('La unión alteró el grano jugador-fecha de Gold.')
    return df, features, audit


def build_target6(db: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    gold = parquet('base_valuaciones_gold')
    db.execute(f'''
        CREATE TEMP TABLE valuations6 AS
        SELECT player_id, observation_date::DATE AS observation_date, market_value_in_eur
        FROM {gold}
    ''')
    db.execute(f'''
        CREATE TEMP TABLE auditoria_6m AS
        WITH base AS (
          SELECT *, (observation_date + INTERVAL 6 MONTH)::DATE AS objetivo_6m
          FROM valuations6
        ), candidates AS (
          SELECT b.*, f.observation_date AS fecha_futura_6m, f.market_value_in_eur AS valor_futuro_6m,
                 date_diff('day', b.objetivo_6m, f.observation_date) AS desfase_6m_dias,
                 count(f.observation_date) OVER w AS candidatas_6m
          FROM base b LEFT JOIN valuations6 f
            ON b.player_id = f.player_id AND b.observation_date < f.observation_date
            AND f.observation_date BETWEEN b.objetivo_6m - {TOLERANCE} AND b.objetivo_6m + {TOLERANCE}
          WINDOW w AS (PARTITION BY b.player_id, b.observation_date)
          QUALIFY row_number() OVER (PARTITION BY b.player_id, b.observation_date
              ORDER BY abs(desfase_6m_dias) NULLS LAST, fecha_futura_6m DESC NULLS LAST)=1
        ), ratio AS (
          SELECT *, CASE WHEN market_value_in_eur>0 AND isfinite(market_value_in_eur)
               AND isfinite(valor_futuro_6m) AND valor_futuro_6m>=0
               THEN valor_futuro_6m/market_value_in_eur END AS proporcion_6m
          FROM candidates
        )
        SELECT *, 100 * (proporcion_6m-1) AS cambio_pct_6m,
          (proporcion_6m<=0.60)::INTEGER AS {TARGET6},
          CASE WHEN proporcion_6m IS NULL THEN 'sin etiqueta'
               WHEN observation_date>=DATE '{EVAL_START.date()}' THEN 'evaluación'
               WHEN fecha_futura_6m<DATE '{EVAL_START.date()}' THEN 'desarrollo maduro'
               ELSE 'desarrollo con solapamiento' END AS particion_6m,
          CASE WHEN proporcion_6m IS NOT NULL THEN 'con seguimiento'
               WHEN market_value_in_eur IS NULL OR market_value_in_eur<=0 THEN 'valor base no positivo o faltante'
               WHEN fecha_futura_6m IS NOT NULL THEN 'valor futuro no válido'
               WHEN objetivo_6m+{TOLERANCE}>(SELECT max(observation_date) FROM valuations6)
                 THEN 'sin candidata y ventana posterior al fin de Gold'
               ELSE 'sin candidata dentro de la ventana' END AS estado_seguimiento
        FROM ratio
    ''')
    audit = db.execute('SELECT * FROM auditoria_6m ORDER BY player_id, observation_date').df()
    known = audit.dropna(subset=[TARGET6])
    if (known.fecha_futura_6m <= known.observation_date).any() or (known.desfase_6m_dias.abs() > TOLERANCE).any():
        raise ValueError('La reconstrucción a seis meses salió de la ventana permitida.')
    db.execute(f"COPY auditoria_6m TO {sql_path(folder(3) / 'auditoria_target_6m.parquet')} (FORMAT PARQUET, COMPRESSION ZSTD)")
    return audit


def finite(series: pd.Series) -> np.ndarray:
    return series.to_numpy(dtype='float64', na_value=np.nan)


def correlation(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean()
    y = y - y.mean()
    denominator = np.sqrt(np.dot(x, x) * np.dot(y, y))
    return float(np.dot(x, y) / denominator) if denominator else np.nan


def numeric_associations(df: pd.DataFrame, names: list[str], response: str, scope: str,
                         binary: bool, group: str = 'global', level: str = 'todas') -> list[dict]:
    rows = []
    y0 = finite(df[response])
    players = df.player_id.to_numpy()
    for name in names:
        x0 = finite(df[name])
        use = np.isfinite(x0) & np.isfinite(y0)
        x, y = x0[use], y0[use]
        n = len(x)
        n_players = len(np.unique(players[use]))
        positives = int(y.sum()) if binary else None
        negatives = n - positives if binary else None
        reason = None
        if n < 3:
            reason = 'menos de tres pares válidos'
        elif x.min() == x.max() or y.min() == y.max():
            reason = 'variable constante o respuesta de una sola clase'
        primary = 'Pearson punto-biserial' if binary else 'Spearman'
        pearson = correlation(x, y) if reason is None else np.nan
        spearman = correlation(rankdata(x), rankdata(y)) if reason is None else np.nan
        rows.append({'variable': name, 'familia': feature_family(name), 'respuesta': response,
                     'muestra': scope, 'cohorte': group, 'nivel': level, 'metodo_principal': primary,
                     'pearson': pearson, 'spearman': spearman,
                     'estimacion_principal': pearson if binary else spearman,
                     'n_elegibles': len(df), 'n_pares': n, 'n_jugadores': n_players,
                     'cobertura': n / len(df) if len(df) else np.nan, 'positivos': positives,
                     'negativos': negatives,
                     'soporte_bajo': n < 100 or n_players < 30 or (binary and min(positives, negatives) < 10),
                     'motivo_no_calculable': reason})
    return rows


def category_associations(df: pd.DataFrame, names: list[str], response: str, scope: str,
                          binary: bool) -> list[dict]:
    rows = []
    for name in names:
        values = df[[name, 'player_id', response]].dropna(subset=[response]).copy()
        values[name] = values[name].fillna('(sin dato)')
        overall = values[response].mean()
        for level, group in values.groupby(name, observed=True):
            y = group[response]
            n = len(group)
            players = group.player_id.nunique()
            positives = int(y.sum()) if binary else None
            rows.append({'variable': name, 'familia': feature_family(name), 'nivel': level,
                         'respuesta': response, 'muestra': scope, 'n': n, 'n_jugadores': players,
                         'fraccion': n / len(values), 'media': y.mean(), 'mediana': y.median(),
                         'q25': y.quantile(.25), 'q75': y.quantile(.75),
                         'positivos': positives, 'negativos': n - positives if binary else None,
                         'diferencia_pp_vs_global': 100 * (y.mean() - overall) if binary else None,
                         'soporte_bajo': n < 100 or players < 30 or (binary and min(positives, n-positives) < 10)})
    return rows


def strongest(table: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    relevant = table[(table.cohorte == 'global') & ~table.soporte_bajo].dropna(subset=['estimacion_principal'])
    return relevant.sort_values('estimacion_principal', key=lambda x: x.abs(), ascending=False).head(n)


def bands(df: pd.DataFrame, features: list[str], response: str) -> pd.DataFrame:
    rows = []
    for feature in features:
        pairs = df[[feature, response, 'player_id']].replace([np.inf, -np.inf], np.nan).dropna()
        if pairs[feature].nunique() < 2:
            continue
        pairs['banda'] = pd.qcut(pairs[feature], 5, duplicates='drop')
        for interval, group in pairs.groupby('banda', observed=True):
            rows.append({'variable': feature, 'banda': str(interval), 'n': len(group),
                         'jugadores': group.player_id.nunique(), 'media_respuesta': group[response].mean(),
                         'mediana_respuesta': group[response].median()})
    return pd.DataFrame(rows)


def save_figure(fig, out: Path, name: str) -> None:
    fig.savefig(out / f'{name}.png', dpi=145, bbox_inches='tight')
    plt.close(fig)


def association_figures(df: pd.DataFrame, table: pd.DataFrame, out: Path, response: str) -> list[str]:
    chart_files = []
    choices = strongest(table[table.muestra.str.startswith('Gold')], 12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = np.where(choices.estimacion_principal >= 0, '#266b88', '#bb5945')
    ax.barh(choices.variable, choices.estimacion_principal, color=colors)
    ax.axvline(0, color='#333333', linewidth=.8)
    ax.set(xlabel=choices.metodo_principal.iloc[0], title='Asociaciones globales en Gold con soporte suficiente')
    save_figure(fig, out, 'asociaciones_globales')
    chart_files.append('asociaciones_globales.png')
    if response == 'log_market_value':
        pairs = df[['minutes_total_cur', response]].dropna()
        fig, ax = plt.subplots(figsize=(8.5, 4.4))
        plot = ax.hexbin(pairs.minutes_total_cur, pairs[response], gridsize=44, mincnt=1, bins='log', cmap='viridis')
        fig.colorbar(plot, ax=ax, label='Conteo por celda (escala log)')
        ax.set(xlabel='Minutos en los 12 meses anteriores', ylabel='log(1 + valor EUR)',
               title=f'Exposición y valoración actual · {len(pairs):,} pares')
        save_figure(fig, out, 'minutos_y_valor')
        chart_files.append('minutos_y_valor.png')
    return chart_files


def analyze_intermediates(eda: int) -> dict:
    out = folder(eda)
    df, inventory, audit = load_intermediates(eda)
    response = 'log_market_value' if eda == 2 else TARGET6
    binary = eda == 3
    eligible = df[df[response].notna() & (df.market_value_in_eur > 0)]
    groups = [(eligible, 'Gold con respuesta'),
              (eligible[eligible.tiene_intermedios_csv_12m], 'Intermedios del CSV 12m con respuesta')]
    if binary:
        groups.append((eligible[eligible.particion_6m == 'desarrollo maduro'], 'Gold · desarrollo maduro 6m'))
    numeric_rows, category_rows, support = [], [], []
    for subset, scope in groups:
        included = inventory if not scope.startswith('Gold') else inventory[inventory.alcance_origen == 'Gold']
        names = included[included.tratamiento == 'numérica'].variable.tolist()
        categories = included[included.tratamiento == 'categórica'].variable.tolist()
        numeric_rows.extend(numeric_associations(subset, names, response, scope, binary))
        category_rows.extend(category_associations(subset, categories, response, scope, binary))
        for col in ['valuation_year', 'position']:
            for level, part in subset.groupby(col, dropna=False, observed=True):
                numeric_rows.extend(numeric_associations(part, [n for n in names if n in FOCUS],
                                                         response, scope, binary, col, str(level)))
        support.append({'muestra': scope, 'filas': len(subset), 'jugadores': subset.player_id.nunique(),
                        'positivos': int(subset[response].sum()) if binary else None,
                        'tasa_positivos': subset[response].mean() if binary else None})
    associations = export(pd.DataFrame(numeric_rows), out, 'asociaciones_numericas')
    categorical = export(pd.DataFrame(category_rows), out, 'asociaciones_categoricas')
    export(inventory, out, 'inventario_variables')
    support_df = export(pd.DataFrame(support), out, 'muestras')
    band_features = ['age_completed', 'minutes_total_cur', 'n_matches_cur', 'contributions_per90_cur']
    if binary:
        band_features.append('log_market_value')
    export(bands(eligible, band_features, response), out, 'respuesta_por_quintil')
    figures = association_figures(eligible, associations, out, response)
    result = {'muestras': support_df, 'asociaciones': associations, 'categorias': categorical, 'figuras': figures}
    if binary:
        result.update(report_target6(df, audit, out))
    else:
        descriptive = eligible.groupby('valuation_year').market_value_in_eur.agg(['size', 'mean', 'median', 'min', 'max'])
        export(descriptive.reset_index(), out, 'valoracion_eur_por_anio')
        fig, ax = plt.subplots(figsize=(8.5, 4))
        ax.hist(eligible.log_market_value, bins=50, color='#266b88')
        ax.set(xlabel='log(1 + valor EUR)', ylabel='Valoraciones', title='Distribución de las valoraciones Gold en su fecha')
        save_figure(fig, out, 'distribucion_valor_actual')
        figures.append('distribucion_valor_actual.png')
        result['por_anio'] = descriptive.reset_index()
    return result


def report_target6(df: pd.DataFrame, audit: pd.DataFrame, out: Path) -> dict:
    partition = audit.groupby('particion_6m')[TARGET6].agg(filas='size', conocidas='count', positivos='sum', tasa='mean')
    follow_up = audit.estado_seguimiento.value_counts().rename_axis('estado').reset_index(name='filas')
    coverage = df.groupby('valuation_year')[TARGET6].agg(gold='size', conocidas='count', positivos='sum', tasa='mean').reset_index()
    coverage['cobertura'] = coverage.conocidas / coverage.gold
    coverage['negativos'] = coverage.conocidas - coverage.positivos
    export(coverage, out, 'target_6m_por_anio')
    export(partition.reset_index(), out, 'particiones_6m')
    export(follow_up, out, 'seguimiento_6m')
    known = audit.dropna(subset=[TARGET6])
    class_details = known.groupby(TARGET6).agg(
        filas=('player_id', 'size'), jugadores=('player_id', 'nunique'),
        mediana_dias_desfase=('desfase_6m_dias', 'median'), mediana_cambio_pct=('cambio_pct_6m', 'median'),
    ).reset_index()
    export(class_details, out, 'caracteristicas_clases_6m')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(coverage.valuation_year, coverage.cobertura, label='Cobertura')
    axes[0].plot(coverage.valuation_year, coverage.tasa, label='Positivos entre etiquetas conocidas')
    axes[0].set(xlabel='Año de la valoración base', ylabel='Proporción', title='Depreciación a seis meses')
    axes[0].legend()
    offsets = known.desfase_6m_dias.value_counts().sort_index()
    axes[1].bar(offsets.index, offsets.values, color='#266b88')
    axes[1].set(xlabel='Días respecto a t + 6 meses', ylabel='Valoraciones', title='Desfase de la valoración seleccionada')
    save_figure(fig, out, 'cobertura_y_desfase_6m')
    return {'seguimiento': follow_up, 'particiones': partition.reset_index(), 'por_anio': coverage,
            'clases': class_details, 'figuras_target': ['cobertura_y_desfase_6m.png']}


def format_n(value: int) -> str:
    return f'{int(value):,}'.replace(',', '.')


def association_text(table: pd.DataFrame, feature: str, scope: str) -> str:
    row = table[(table.muestra == scope) & (table.cohorte == 'global') & (table.variable == feature)].iloc[0]
    return f"{row.metodo_principal} = {row.estimacion_principal:.3f}, con {format_n(row.n_pares)} pares"


def interpret_intermediates(result: dict, eda: int) -> str:
    n = result['muestras'].iloc[0]
    assoc = result['asociaciones']
    gold = 'Gold con respuesta'
    restricted = 'Intermedios del CSV 12m con respuesta'
    if eda == 2:
        minutes = association_text(assoc, 'minutes_total_cur', gold)
        clubs = association_text(assoc, 'club_log_ex_player_cur', restricted)
        narrative = (
            f'De las {format_n(n.filas)} valoraciones positivas en Gold, los minutos observados en los '
            f'12 meses previos se asociaron con el valor actual ({minutes}). Para las filas cubiertas por '
            f'los intermedios adicionales, el valor observado del club, descontando al jugador, mostró '
            f'la asociación {clubs}. Las dos asociaciones tienen distinta cobertura y pueden compartir '
            'variación por año, liga o exposición.'
        )
    else:
        age = association_text(assoc, 'age_completed', gold)
        minutes = association_text(assoc, 'minutes_total_delta', gold)
        unknown = result['seguimiento'].query("estado != 'con seguimiento'").filas.sum()
        narrative = (
            f'La prevalencia de la clase positiva a seis meses fue {n.tasa_positivos:.2%} '
            f'({format_n(n.positivos)} de {format_n(n.filas)} etiquetas conocidas). '
            f'Quedaron {format_n(unknown)} valoraciones sin etiqueta. '
            f'En la población Gold con seguimiento, la asociación de la edad fue {age}. '
            f'Para el cambio de minutos entre ventanas fue {minutes}. '
            'El conteo de pares permite evaluar cuánto restringe la comparación entre ventanas.'
        )
    report = '## Lectura de resultados\n\n' + narrative
    (folder(eda) / 'hallazgos.md').write_text(report + '\n', encoding='utf-8')
    return report


CALENDAR = {'YEAR', 'QUARTER', 'MONTH', 'DAY', 'DAY_OF_WEEK', 'WEEK_OF_YEAR'}


def csv_source(path: Path, table: str) -> str:
    # Las columnas solo pobladas por transferencias pueden aparecer como texto en la muestra inicial de la OBT.
    types = ", types={'TRANSFER_FEE':'DOUBLE'}" if table == 'obt_football_events' else ''
    return (f"read_csv({sql_path(path)}, header=true, delim=',', sample_size=50000, "
            f"nullstr=['', '\\N']{types})")


def profile_role(name: str, dtype: str) -> str:
    if re.search(r'(^|_)(ID|KEY|CODE)(_|$)', name):
        return 'identificador o código'
    if dtype.startswith(('DATE', 'TIME')):
        return 'fecha'
    if name in CALENDAR or name.removeprefix('EVENT_') in CALENDAR:
        return 'calendario'
    if dtype == 'BOOLEAN' or name.startswith(('TIENE_', 'TARGET_')):
        return 'binaria'
    if re.search(r'INT|DOUBLE|DECIMAL|FLOAT|REAL', dtype):
        return 'numérica'
    if 'DESCRIPTION' in name or name.endswith('URL'):
        return 'texto libre'
    return 'categórica'


def profile_table(db: duckdb.DuckDBPyConnection, table: str, path: Path) -> tuple:
    source = csv_source(path, table)
    schema = db.execute(f'DESCRIBE SELECT * FROM {source}').fetchall()
    measures = []
    expressions = ['count(*) AS filas']
    for idx, (name, dtype, *_) in enumerate(schema):
        col = ident(name)
        role = profile_role(name, dtype)
        expr = {'n': f'count({col})', 'distintos_aprox': f'approx_count_distinct({col})'}
        if role in {'numérica', 'calendario', 'binaria'}:
            num = f'try_cast({col} AS DOUBLE)'
            clean = f'CASE WHEN isfinite({num}) THEN {num} END'
            expr.update(n_finitos=f'count({clean})', ceros=f'count_if(({clean})=0)',
                        negativos=f'count_if(({clean})<0)', min=f'min({clean})',
                        max=f'max({clean})', media=f'avg({clean})', sd=f'stddev_samp({clean})')
            quantile = 'approx_quantile' if table == 'obt_football_events' else 'quantile_cont'
            for key, q in [('q01', .01), ('q25', .25), ('mediana', .5), ('q75', .75), ('q99', .99)]:
                expr[key] = f'{quantile}({clean}, {q})'
        elif role == 'fecha':
            expr.update(min=f'min({col})', max=f'max({col})')
        elif role == 'categórica':
            expr.update(frecuentes_aprox=f'approx_top_k({col}, 5)')
        expressions.extend(f'{sql} AS c{idx}_{key}' for key, sql in expr.items())
        measures.append((idx, name, dtype, role, expr))
    raw = db.execute(f'SELECT {", ".join(expressions)} FROM {source}')
    stats = dict(zip([c[0] for c in raw.description], raw.fetchone()))
    rows, descriptive, limits, checks = [], [], [], []
    n = stats['filas']
    for idx, name, dtype, role, expr in measures:
        values = {key: stats[f'c{idx}_{key}'] for key in expr}
        key = {'tabla': table, 'variable': name, 'tipo_duckdb': dtype, 'rol': role}
        observed = values['n']
        rows.append({**key, 'filas': n, 'observados': observed, 'faltantes': n-observed,
                     'fraccion_faltante': (n-observed) / n if n else np.nan,
                     'distintos_aprox': values['distintos_aprox'],
                     'no_finitos': observed-values['n_finitos'] if 'n_finitos' in values else None})
        if len(expr) > 2:
            descriptive.append({**key, **values, 'cuantiles': (
                ('aproximados' if table == 'obt_football_events' else 'exactos') if 'q25' in values else None)})
        if role != 'numérica' or not values['n_finitos']:
            continue
        q1, q3, mean, sd = (values[k] for k in ['q25', 'q75', 'media', 'sd'])
        iqr = q3 - q1
        lo, hi = q1 - 1.5*iqr, q3 + 1.5*iqr
        col = ident(name)
        check = {
            'iqr': f'count_if(isfinite({col}) AND ({col}<{lo} OR {col}>{hi}))',
            'whislo': f'min({col}) FILTER (WHERE {col} BETWEEN {lo} AND {hi})',
            'whishi': f'max({col}) FILTER (WHERE {col} BETWEEN {lo} AND {hi})',
            'z': f'count_if(isfinite({col}) AND abs(({col}-{mean})/{sd})>=3)' if sd and sd > 0 else 'NULL',
        }
        # Restar una media negativa exige paréntesis en SQL.
        if sd and sd > 0:
            check['z'] = f'count_if(isfinite({col}) AND abs(({col}-({mean}))/{sd})>=3)'
        checks.extend(f'{sql} AS c{idx}_{label}' for label, sql in check.items())
        limits.append((idx, {**key, **values, 'iqr': iqr, 'iqr_nulo': iqr == 0,
                             'limite_iqr_inferior': lo, 'limite_iqr_superior': hi}))
    outliers = []
    if checks:
        query = db.execute(f'SELECT {", ".join(checks)} FROM {source}')
        counts = dict(zip([c[0] for c in query.description], query.fetchone()))
        for idx, values in limits:
            n_iqr, n_z, lo, hi = (counts[f'c{idx}_{k}'] for k in ['iqr', 'z', 'whislo', 'whishi'])
            count = values['n_finitos']
            outliers.append({**values, 'n_iqr': n_iqr, 'fraccion_iqr': n_iqr / count,
                             'n_z3': n_z, 'fraccion_z3': n_z / count if n_z is not None else np.nan,
                             'whislo': lo, 'whishi': hi})
    table_summary = {'tabla': table, 'archivo': path.name, 'bytes': path.stat().st_size,
                     'filas': n, 'columnas': len(schema), 'celdas_faltantes': sum(r['faltantes'] for r in rows)}
    return table_summary, rows, descriptive, outliers


def profile_gold() -> dict:
    out = folder(4)
    inventory, columns, descriptive, outliers = [], [], [], []
    inputs = dict(CONFIG['paths'])
    inputs['obt_football_events'] = 'obt_football_events.csv'
    inputs['csv_objetivo_12m'] = inputs.pop('labels')
    with conn() as db:
        for name, filename in inputs.items():
            path = ROOT / filename
            if name == 'csv_objetivo_12m' and not path.exists():
                path = ROOT / 'modelo_etiquetado.csv'
            print(f'Perfilando {name}', flush=True)
            table, col, desc, extreme = profile_table(db, name, path)
            inventory.append(table)
            columns.extend(col)
            descriptive.extend(desc)
            outliers.extend(extreme)
        obt = csv_source(ROOT / inputs['obt_football_events'], 'obt_football_events')
        use = ['PLAYER_HEIGHT_IN_CM', 'MARKET_VALUE_IN_EUR', 'TRANSFER_FEE', 'MINUTE',
               'MINUTES_PLAYED', 'IS_STARTER', 'GOALS', 'PLAYER_ASSIST_ID']
        counts = ', '.join(f'count(*)-count({ident(c)}) AS {ident(c)}' for c in use)
        missing_by_fact = db.execute(f'''
            SELECT SOURCE_FACT, count(*) AS filas, {counts} FROM {obt} GROUP BY 1 ORDER BY 1
        ''').df().melt(id_vars=['SOURCE_FACT', 'filas'], var_name='variable', value_name='faltantes')
        missing_by_fact['fraccion_faltante'] = missing_by_fact.faltantes / missing_by_fact.filas
    export(missing_by_fact, out, 'faltantes_obt_por_hecho')
    result = {
        'tablas': export(pd.DataFrame(inventory), out, 'inventario_tablas'),
        'columnas': export(pd.DataFrame(columns), out, 'tipos_y_faltantes_por_columna'),
        'descriptivas': export(pd.DataFrame(descriptive), out, 'estadistica_descriptiva'),
        'atipicos': export(pd.DataFrame(outliers), out, 'atipicos_iqr_zscore'),
        'faltantes_obt': missing_by_fact,
    }
    result['figuras'] = profile_figures(result, out)
    return result


def profile_figures(profile: dict, out: Path) -> list[str]:
    missing = profile['columnas'].groupby('tabla').agg(missing=('faltantes', 'sum'), total=('filas', 'sum'))
    missing = (missing.missing / missing.total).sort_values()
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(missing.index, missing * 100, color='#266b88')
    ax.set(xlabel='Celdas faltantes (%)', title='Disponibilidad por tabla en su grano original')
    save_figure(fig, out, 'faltantes_por_tabla')
    choices = [
        ('fact_player_valuation', 'MARKET_VALUE_IN_EUR'), ('fact_transfer', 'TRANSFER_FEE'),
        ('fact_player_match', 'MINUTES_PLAYED'), ('fact_player_match', 'GOALS'),
        ('fact_match_event', 'MINUTE'), ('dim_player', 'HEIGHT_IN_CM'),
    ]
    by_name = profile['atipicos'].set_index(['tabla', 'variable'])
    fig, axes = plt.subplots(3, 2, figsize=(12, 8), layout='constrained')
    for ax, key in zip(axes.flat, choices):
        row = by_name.loc[key]
        scale = 1e6 if key[1] in {'MARKET_VALUE_IN_EUR', 'TRANSFER_FEE'} else 1
        summary = {k: row[v] / scale for k, v in {
            'med': 'mediana', 'q1': 'q25', 'q3': 'q75', 'whislo': 'whislo', 'whishi': 'whishi'
        }.items()}
        # Se dibuja el resumen completo y se anotan los extremos para que la caja conserve legibilidad.
        ax.bxp([summary], orientation='horizontal', showfliers=False, patch_artist=True,
               boxprops={'facecolor': '#9bc6d8'}, medianprops={'color': '#193a4c'})
        ax.set_yticks([])
        unit = ' (millones EUR)' if scale == 1e6 else ''
        ax.set_title(f'{key[1]}{unit}', fontsize=10)
        ax.set_xlabel(f'IQR {row.fraccion_iqr:.1%} · |z| ≥ 3 {row.fraccion_z3:.1%} · n={int(row.n_finitos):,}',
                      fontsize=9)
    fig.suptitle('Diagramas de caja Gold · extremos fuera de la caja resumidos por conteo')
    save_figure(fig, out, 'diagramas_de_caja_iqr')
    return ['faltantes_por_tabla.png', 'diagramas_de_caja_iqr.png']


GOLD_TARGET_FEATURES = {
    'fact_player_valuation': ['market_value_in_eur', 'log_market_value'],
    'dim_player (instantánea)': ['age_completed', 'stature_cm', 'position', 'sub_position', 'foot'],
    'dim_club (instantánea)': ['club_stadium_seats_snapshot'],
    'dim_competition (instantánea)': ['competition_type', 'competition_sub_type', 'competition_country'],
    'fact_player_match (previo a t)': [
        'n_matches_cur', 'n_matches_prev', 'minutes_total_cur', 'minutes_total_prev',
        'minutes_total_delta', 'goals_total_cur', 'assists_total_cur', 'yellow_cards_total_cur',
        'red_cards_total_cur', 'win_rate_cur', 'starter_rate_cur', 'captain_rate_cur', 'contributions_per90_cur',
    ],
    'fact_transfer (previo a t)': ['n_transfers_cur', 'days_since_last_transfer', 'transfer_fee_total_cur'],
    'fact_match_event (previo a t)': ['event_primary_count_cur', 'event_goals_primary_cur',
                                      'event_assist_role_cur', 'event_cards_primary_cur', 'event_sub_in_cur'],
}


def gold_target_analysis() -> dict:
    out = folder(4)
    sources = {feature: source for source, features in GOLD_TARGET_FEATURES.items() for feature in features}
    categories = ['position', 'sub_position', 'foot', 'competition_type', 'competition_sub_type', 'competition_country']
    numeric = [feature for feature in sources if feature not in categories]
    from_eda = [feature for source, features in GOLD_TARGET_FEATURES.items()
                if '(previo a t)' in source for feature in features]
    cols = ', '.join(f'e.{ident(c)}' for c in from_eda)
    original = ROOT / CONFIG['paths']['labels']
    if not original.exists():
        original = ROOT / 'modelo_etiquetado.csv'
    with conn() as db:
        labels = csv_source(original, 'csv_objetivo_12m')
        club = csv_source(ROOT / CONFIG['paths']['dim_club'], 'dim_club')
        competition = csv_source(ROOT / CONFIG['paths']['dim_competition'], 'dim_competition')
        gold_base = parquet('base_valuaciones_gold')
        enriched = parquet('base_eda_etiquetada')
        df = db.execute(f'''
            SELECT l.PLAYER_ID AS player_id, l.VALUATION_DATE::DATE AS observation_date,
               year(l.VALUATION_DATE)::INTEGER AS valuation_year, l.TARGET_DEPRECIACION_40 AS {TARGET},
               g.market_value_in_eur, g.log_market_value, g.age_completed,
               g.height_in_cm AS stature_cm, g.position, g.sub_position, g.foot,
               c.STADIUM_SEATS AS club_stadium_seats_snapshot, k.TYPE AS competition_type,
               k.SUB_TYPE AS competition_sub_type, k.COUNTRY_NAME AS competition_country,
               {cols}
            FROM {labels} l
            LEFT JOIN {gold_base} g ON g.player_id=l.PLAYER_ID AND g.observation_date=l.VALUATION_DATE
            LEFT JOIN {enriched} e ON e.player_id=l.PLAYER_ID AND e.observation_date=l.VALUATION_DATE
            LEFT JOIN {club} c ON c.CLUB_ID=g.club_id
            LEFT JOIN {competition} k ON k.COMPETITION_ID=g.competition_id
        ''').df()
        count_labels = db.execute(f'SELECT count(*) FROM {labels}').fetchone()[0]
        size_gold = db.execute(f'SELECT count(*) FROM {gold_base}').fetchone()[0]
        by_year = db.execute(f'''
            SELECT year(g.observation_date) AS anio, count(*) AS gold,
              count(l.TARGET_DEPRECIACION_40) AS etiquetadas,
              sum(l.TARGET_DEPRECIACION_40) AS positivas,
              avg(l.TARGET_DEPRECIACION_40) AS tasa_positivos,
              count(l.TARGET_DEPRECIACION_40)/count(*) AS cobertura
            FROM {gold_base} g LEFT JOIN {labels} l
              ON g.player_id=l.PLAYER_ID AND g.observation_date=l.VALUATION_DATE
            GROUP BY 1 ORDER BY 1
        ''').df()
        audit = db.execute(f'''
            SELECT count(*) AS auditadas, count(*) FILTER (WHERE coincide_target) AS coincidencias,
                   count(*) FILTER (WHERE coincide_target IS FALSE) AS discrepancias
            FROM {parquet('auditoria_target')}
        ''').df()
    if len(df) != count_labels or df.duplicated(['player_id', 'observation_date']).any():
        raise ValueError('La asociación original debe preservar las claves del CSV etiquetado.')
    if not df[TARGET].isin([0, 1]).all():
        raise ValueError('El archivo original contiene una clase distinta de 0/1 o un faltante.')
    if by_year.etiquetadas.sum() != count_labels:
        raise ValueError('Hay etiquetas del CSV fuera de la base Gold.')
    scope = 'CSV original con etiqueta Gold 12m'
    rows = numeric_associations(df, numeric, TARGET, scope, binary=True)
    for group, part in df.groupby('valuation_year'):
        rows.extend(numeric_associations(part, [c for c in numeric if c in FOCUS], TARGET, scope,
                                         binary=True, group='valuation_year', level=str(group)))
    associations = pd.DataFrame(rows)
    associations['fuente'] = associations.variable.map(sources)
    export(associations, out, 'relacion_target_gold_numericas')
    categorical = pd.DataFrame(category_associations(df, categories, TARGET, scope, binary=True))
    categorical['fuente'] = categorical.variable.map(sources)
    export(categorical, out, 'relacion_target_gold_categoricas')
    export(bands(df, [name for name in numeric if name in FOCUS], TARGET), out, 'target_por_quintil_gold')
    classes = df.groupby(TARGET).agg(filas=('player_id', 'size'), jugadores=('player_id', 'nunique'),
                                    mediana_valor_eur=('market_value_in_eur', 'median'),
                                    mediana_edad=('age_completed', 'median')).reset_index()
    classes['proporcion_etiquetadas'] = classes.filas / count_labels
    follow_up = pd.DataFrame([{'valoraciones_gold': size_gold, 'etiquetadas': count_labels,
                               'sin_etiqueta_csv': size_gold - count_labels,
                               'cobertura_csv': count_labels / size_gold}])
    export(classes, out, 'distribucion_target_12m')
    export(by_year, out, 'target_12m_por_anio')
    export(follow_up, out, 'cobertura_csv_target_12m')
    export(audit, out, 'auditoria_original_12m')
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout='constrained')
    heights = classes.filas / 1000
    axes[0].bar(['0 · caída < 40 %', '1 · caída ≥ 40 %'], heights, color=['#266b88', '#bb5945'])
    axes[0].bar_label(axes[0].containers[0], labels=classes.proporcion_etiquetadas.map('{:.1%}'.format), padding=4)
    axes[0].set(ylim=(0, heights.max() * 1.14), ylabel='Miles de valoraciones', title='Clases entre etiquetas conocidas')
    axes[1].plot(by_year.anio, by_year.cobertura, label='Cobertura del CSV')
    axes[1].plot(by_year.anio, by_year.tasa_positivos, label='Tasa de positivos')
    axes[1].set(xlabel='Año de la valoración base', ylabel='Proporción', title='Seguimiento y objetivo a 12 meses')
    axes[1].legend()
    save_figure(fig, out, 'distribucion_target_12m')
    return {'clases': classes, 'seguimiento': follow_up, 'asociaciones': associations,
            'categorias': categorical, 'figuras': ['distribucion_target_12m.png']}


def interpret_gold(profile: dict, result: dict) -> str:
    positives = result['clases'].query(f'{TARGET} == 1').iloc[0]
    unknown = result['seguimiento'].iloc[0].sin_etiqueta_csv
    value_outliers = profile['atipicos'].query("tabla == 'fact_player_valuation' and variable == 'MARKET_VALUE_IN_EUR'").iloc[0]
    age = association_text(result['asociaciones'], 'age_completed', 'CSV original con etiqueta Gold 12m')
    narrative = (
        f'La clase positiva representa {positives.proporcion_etiquetadas:.2%} de las etiquetas conocidas '
        f'({format_n(positives.filas)} casos). Quedan {format_n(unknown)} fechas Gold sin etiqueta en el CSV. '
        f'El IQR marcó {format_n(value_outliers.n_iqr)} valoraciones monetarias '
        f'({value_outliers.fraccion_iqr:.2%}) y el Z-score marcó {format_n(value_outliers.n_z3)} '
        f'({value_outliers.fraccion_z3:.2%}). La diferencia muestra la sensibilidad del conteo al criterio '
        f'en una distribución monetaria asimétrica. La asociación entre edad y la etiqueta original fue {age}.'
    )
    report = '## Lectura de resultados\n\n' + narrative
    (folder(4) / 'hallazgos.md').write_text(report + '\n', encoding='utf-8')
    return report
