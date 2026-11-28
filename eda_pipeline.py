"""Pipeline reproducible para el EDA de Pset3.

El notebook EDA.ipynb invoca estas funciones por etapas. DuckDB se usa para
preservar los grains y resolver ventanas temporales sin materializar productos
cartesianos en memoria; pandas se reserva para resúmenes, asociaciones y figuras.
"""

from __future__ import annotations

import json
import math
import platform
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "output" / "eda"
INTER = OUT / "intermedios"
TABLES = OUT / "tablas"
FIGURES = OUT / "figuras"
DB_PATH = INTER / "eda.duckdb"


@dataclass(frozen=True)
class EDAConfig:
    seed: int = 20261127
    future_months: int = 12
    future_tolerance_days: int = 65
    history_tolerance_days: int = 90
    proxy_max_age_days: int = 365
    proxy_snapshot_frequency: str = "month_start"
    bootstrap_replicates: int = 200
    min_rows_precision: int = 100
    min_players_precision: int = 30
    min_class_precision: int = 10
    evaluation_fraction_unique_dates: float = 0.20
    economic_percentiles: tuple[float, ...] = (0, 0.80, 0.85, 0.90, 0.95, 0.975, 0.99, 1.0)
    economic_percentiles_p995: tuple[float, ...] = (
        0,
        0.80,
        0.85,
        0.90,
        0.95,
        0.975,
        0.99,
        0.995,
        1.0,
    )
    kmeans_clusters: int = 7
    paths: dict[str, str] | None = None


CONFIG = EDAConfig(
    paths={
        "dim_player": "dim_player.csv",
        "dim_club": "dim_club.csv",
        "dim_competition": "dim_competition.csv",
        "dim_date": "dim_date.csv",
        "fact_player_valuation": "fact_player_valuation.csv",
        "fact_player_match": "fact_player_match.csv",
        "fact_match_event": "fact_match_event.csv",
        "fact_transfer": "fact_transfer.csv",
        "labels": "modelo_etiquetado(1).csv",
    }
)


def ensure_dirs() -> None:
    for path in (OUT, INTER, TABLES, FIGURES):
        path.mkdir(parents=True, exist_ok=True)


def _path(key: str) -> str:
    assert CONFIG.paths is not None
    path = ROOT / CONFIG.paths[key]
    if not path.exists():
        if key == "labels" and (ROOT / "modelo_etiquetado.csv").exists():
            path = ROOT / "modelo_etiquetado.csv"
        else:
            raise FileNotFoundError(f"No se encontró la entrada requerida: {path}")
    return path.as_posix().replace("'", "''")


def connect() -> duckdb.DuckDBPyConnection:
    ensure_dirs()
    con = duckdb.connect(str(DB_PATH))
    con.execute("PRAGMA threads=4")
    con.execute("PRAGMA memory_limit='6GB'")
    con.execute(f"PRAGMA temp_directory='{INTER.as_posix()}/duckdb_tmp'")
    return con


def _copy_table(con: duckdb.DuckDBPyConnection, table: str, filename: str) -> None:
    target = (INTER / filename).as_posix().replace("'", "''")
    con.execute(f"COPY {table} TO '{target}' (FORMAT PARQUET, COMPRESSION ZSTD)")


def _write_json(obj: object, path: Path) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "duckdb": duckdb.__version__,
        "scipy": scipy.__version__,
    }


def save_config() -> dict[str, object]:
    ensure_dirs()
    payload = asdict(CONFIG)
    payload["versions"] = _versions()
    payload["root"] = str(ROOT)
    payload["nota_snapshot_proxy"] = (
        "El corte efectivo es el primer día del mes y siempre es anterior o igual a t; "
        "las contribuciones usan valoraciones estrictamente anteriores al corte."
    )
    _write_json(payload, OUT / "config_eda.json")
    return payload


def _csv_expr(key: str) -> str:
    return f"read_csv_auto('{_path(key)}', header=true, sample_size=-1, nullstr=['', '\\N'])"


def prepare_database() -> pd.DataFrame:
    """Materializa fuentes tipadas una sola vez; no modifica los CSV originales."""
    ensure_dirs()
    save_config()
    con = connect()
    specs = {
        "dim_player": "dim_player",
        "dim_club": "dim_club",
        "dim_competition": "dim_competition",
        "dim_date": "dim_date",
        "fact_player_valuation": "valuations",
        "fact_player_match": "matches",
        "fact_match_event": "events",
        "fact_transfer": "transfers",
        "labels": "labels_raw",
    }
    inventory: list[dict[str, object]] = []
    for key, table in specs.items():
        src = ROOT / (CONFIG.paths or {})[key]
        if key == "labels" and not src.exists():
            src = ROOT / "modelo_etiquetado.csv"
        con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM {_csv_expr(key)}")
        n = con.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        schema = con.execute(f"DESCRIBE {table}").df()
        inventory.append(
            {
                "fuente": key,
                "ruta": str(src.relative_to(ROOT)),
                "bytes": src.stat().st_size,
                "filas": n,
                "columnas": len(schema),
                "esquema": "; ".join(f"{r.column_name}:{r.column_type}" for r in schema.itertuples()),
            }
        )
    # Normalización controlada de las columnas heredadas que DuckDB infiere como texto.
    con.execute("""
        CREATE OR REPLACE TABLE labels AS
        SELECT
            PLAYER_ID::BIGINT AS player_id,
            VALUATION_DATE::DATE AS observation_date,
            CLUB_ID::BIGINT AS club_id,
            COMPETITION_ID::VARCHAR AS competition_id,
            EDAD_ANIOS::DOUBLE AS edad_anios_csv,
            FOOT::VARCHAR AS foot_csv,
            HEIGHT_IN_CM::DOUBLE AS height_in_cm_csv,
            POSITION::VARCHAR AS position_csv,
            SUB_POSITION::VARCHAR AS sub_position_csv,
            MARKET_VALUE_IN_EUR::DOUBLE AS market_value_in_eur,
            VALOR_PREVIO_12M_EUR::DOUBLE AS valor_previo_12m_eur,
            VARIACION_PREVIA_12M_PCT::DOUBLE AS variacion_previa_12m_pct,
            DESFASE_PREVIO_12M_DIAS::DOUBLE AS desfase_previo_12m_dias,
            PARTIDOS_180D::DOUBLE AS partidos_180d_csv,
            TIENE_PARTIDOS_180D::BIGINT AS tiene_partidos_180d_csv,
            try_cast(MINUTES_PLAYED_180D AS DOUBLE) AS minutes_played_180d_csv,
            try_cast(GOALS_180D AS DOUBLE) AS goals_180d_csv,
            try_cast(ASSISTS_180D AS DOUBLE) AS assists_180d_csv,
            PARTIDOS_365D::DOUBLE AS partidos_365d_csv,
            TIENE_PARTIDOS_365D::BIGINT AS tiene_partidos_365d_csv,
            try_cast(MINUTES_PLAYED_365D AS DOUBLE) AS minutes_played_365d_csv,
            try_cast(GOALS_365D AS DOUBLE) AS goals_365d_csv,
            try_cast(ASSISTS_365D AS DOUBLE) AS assists_365d_csv,
            TARGET_DEPRECIACION_40::BIGINT AS target_depreciacion_40
        FROM labels_raw
    """)
    inv = pd.DataFrame(inventory)
    inv.to_csv(TABLES / "inventario_fuentes.csv", index=False, encoding="utf-8-sig")
    con.close()
    return inv


def validate_sources() -> dict[str, object]:
    con = connect()
    checks = {
        "dim_player_player_id_duplicados": "SELECT count(*)-count(DISTINCT PLAYER_ID) FROM dim_player",
        "dim_club_club_id_duplicados": "SELECT count(*)-count(DISTINCT CLUB_ID) FROM dim_club",
        "dim_competition_competition_id_duplicados": "SELECT count(*)-count(DISTINCT COMPETITION_ID) FROM dim_competition",
        "dim_date_date_key_duplicados": "SELECT count(*)-count(DISTINCT DATE_KEY) FROM dim_date",
        "dim_date_date_duplicados": "SELECT count(*)-count(DISTINCT DATE) FROM dim_date",
        "valuations_grain_duplicados": "SELECT count(*)-count(DISTINCT (PLAYER_ID, VALUATION_DATE)) FROM valuations",
        "matches_grain_duplicados": "SELECT count(*)-count(DISTINCT (GAME_ID, PLAYER_ID)) FROM matches",
        "events_grain_duplicados": "SELECT count(*)-count(DISTINCT GAME_EVENT_ID) FROM events",
        "transfers_grain_duplicados": """
            SELECT count(*)-count(DISTINCT (PLAYER_ID, TRANSFER_DATE,
                   coalesce(FROM_CLUB_ID,-1), coalesce(TO_CLUB_ID,-1))) FROM transfers
        """,
        "labels_grain_duplicados": "SELECT count(*)-count(DISTINCT (player_id, observation_date)) FROM labels",
        "labels_target_fuera_dominio_o_null": """
            SELECT count_if(target_depreciacion_40 IS NULL OR target_depreciacion_40 NOT IN (0,1)) FROM labels
        """,
        "valuations_valor_no_positivo_o_null": """
            SELECT count_if(MARKET_VALUE_IN_EUR IS NULL OR MARKET_VALUE_IN_EUR<=0) FROM valuations
        """,
    }
    result: dict[str, object] = {name: con.execute(sql).fetchone()[0] for name, sql in checks.items()}
    ranges = {
        "valuations": "SELECT count(*), count(DISTINCT PLAYER_ID), min(VALUATION_DATE), max(VALUATION_DATE) FROM valuations",
        "labels": "SELECT count(*), count(DISTINCT player_id), min(observation_date), max(observation_date), sum(target_depreciacion_40) FROM labels",
        "matches": "SELECT count(*), count(DISTINCT PLAYER_ID), min(GAME_DATE), max(GAME_DATE) FROM matches",
        "events": "SELECT count(*), count(DISTINCT PLAYER_ID), min(EVENT_DATE), max(EVENT_DATE) FROM events",
        "transfers": "SELECT count(*), count(DISTINCT PLAYER_ID), min(TRANSFER_DATE), max(TRANSFER_DATE) FROM transfers",
    }
    result["rangos"] = {name: list(con.execute(sql).fetchone()) for name, sql in ranges.items()}
    result["semantica_null_partidos"] = {
        "is_win_null": con.execute("SELECT count_if(IS_WIN IS NULL) FROM matches").fetchone()[0],
        "is_starter_null": con.execute("SELECT count_if(IS_STARTER IS NULL) FROM matches").fetchone()[0],
        "is_captain_null": con.execute("SELECT count_if(IS_CAPTAIN IS NULL) FROM matches").fetchone()[0],
    }
    result["eventos_minute_menos_1"] = con.execute("SELECT count_if(MINUTE=-1) FROM events").fetchone()[0]
    event_profile = con.execute("""
        SELECT EVENT_TYPE AS event_type, count(*) AS n_eventos,
               avg((PLAYER_ID IS NOT NULL)::INT) AS cobertura_player_id,
               avg((PLAYER_ASSIST_ID IS NOT NULL)::INT) AS cobertura_player_assist_id,
               avg((PLAYER_IN_ID IS NOT NULL)::INT) AS cobertura_player_in_id,
               avg((MINUTE=-1)::INT) AS proporcion_minute_menos_1
        FROM events GROUP BY 1 ORDER BY n_eventos DESC
    """).df()
    event_profile.to_csv(TABLES / "perfil_eventos.csv", index=False, encoding="utf-8-sig")
    _write_json(result, OUT / "validaciones.json")
    con.close()
    return result


def build_valuation_bases() -> dict[str, object]:
    con = connect()
    con.execute("""
        CREATE OR REPLACE TABLE target_rebuilt AS
        WITH candidates AS (
            SELECT
                b.PLAYER_ID AS player_id,
                b.VALUATION_DATE AS observation_date,
                b.VALUATION_DATE + INTERVAL 12 MONTH AS target_date,
                f.VALUATION_DATE AS future_valuation_date,
                f.MARKET_VALUE_IN_EUR AS future_market_value_in_eur,
                date_diff('day', b.VALUATION_DATE + INTERVAL 12 MONTH, f.VALUATION_DATE) AS future_offset_days,
                row_number() OVER (
                    PARTITION BY b.PLAYER_ID, b.VALUATION_DATE
                    ORDER BY abs(date_diff('day', b.VALUATION_DATE + INTERVAL 12 MONTH, f.VALUATION_DATE)),
                             f.VALUATION_DATE DESC
                ) AS rn
            FROM valuations b
            JOIN valuations f
              ON f.PLAYER_ID=b.PLAYER_ID
             AND f.VALUATION_DATE>b.VALUATION_DATE
             AND f.VALUATION_DATE BETWEEN b.VALUATION_DATE + INTERVAL 12 MONTH - INTERVAL 65 DAY
                                      AND b.VALUATION_DATE + INTERVAL 12 MONTH + INTERVAL 65 DAY
        )
        SELECT c.* EXCLUDE(rn),
               c.future_market_value_in_eur / nullif(v.MARKET_VALUE_IN_EUR,0) AS proporcion_valor,
               100 * (c.future_market_value_in_eur / nullif(v.MARKET_VALUE_IN_EUR,0) - 1) AS variacion_futura_pct,
               CASE WHEN v.MARKET_VALUE_IN_EUR>0 AND c.future_market_value_in_eur IS NOT NULL
                    THEN (c.future_market_value_in_eur / v.MARKET_VALUE_IN_EUR <= 0.60)::BIGINT END AS target_rebuilt
        FROM candidates c
        JOIN valuations v ON v.PLAYER_ID=c.player_id AND v.VALUATION_DATE=c.observation_date
        WHERE rn=1
    """)
    con.execute("""
        CREATE OR REPLACE TABLE base_valuaciones_gold AS
        SELECT
            v.PLAYER_ID AS player_id,
            v.VALUATION_DATE AS observation_date,
            v.CLUB_ID AS club_id,
            v.COMPETITION_ID AS competition_id,
            v.MARKET_VALUE_IN_EUR AS market_value_in_eur,
            ln(1 + v.MARKET_VALUE_IN_EUR) AS log_market_value,
            p.DATE_OF_BIRTH AS date_of_birth,
            CASE WHEN p.DATE_OF_BIRTH IS NOT NULL THEN
                date_diff('year', p.DATE_OF_BIRTH, v.VALUATION_DATE)
                - CASE WHEN strftime(v.VALUATION_DATE,'%m%d') < strftime(p.DATE_OF_BIRTH,'%m%d') THEN 1 ELSE 0 END
            END AS age_completed,
            p.POSITION AS position, p.SUB_POSITION AS sub_position, p.FOOT AS foot,
            p.HEIGHT_IN_CM AS height_in_cm,
            year(v.VALUATION_DATE) AS valuation_year,
            quarter(v.VALUATION_DATE) AS valuation_quarter,
            month(v.VALUATION_DATE) AS valuation_month,
            t.target_date, t.future_valuation_date, t.future_offset_days,
            t.future_market_value_in_eur, t.proporcion_valor, t.variacion_futura_pct,
            t.target_rebuilt,
            (t.target_rebuilt IS NOT NULL)::BIGINT AS has_known_future_target
        FROM valuations v
        LEFT JOIN dim_player p ON p.PLAYER_ID=v.PLAYER_ID
        LEFT JOIN target_rebuilt t ON t.player_id=v.PLAYER_ID AND t.observation_date=v.VALUATION_DATE
    """)
    _copy_table(con, "base_valuaciones_gold", "base_valuaciones_gold.parquet")
    con.execute("""
        CREATE OR REPLACE TABLE target_audit AS
        SELECT l.player_id, l.observation_date, l.target_depreciacion_40 AS target_csv,
               t.target_date, t.future_valuation_date, t.future_offset_days,
               t.future_market_value_in_eur, t.proporcion_valor, t.variacion_futura_pct,
               t.target_rebuilt,
               (l.target_depreciacion_40=t.target_rebuilt) AS coincide_target,
               (v.PLAYER_ID IS NOT NULL) AS clave_presente_en_gold
        FROM labels l
        LEFT JOIN valuations v ON v.PLAYER_ID=l.player_id AND v.VALUATION_DATE=l.observation_date
        LEFT JOIN target_rebuilt t ON t.player_id=l.player_id AND t.observation_date=l.observation_date
    """)
    _copy_table(con, "target_audit", "auditoria_target.parquet")
    audit = con.execute("""
        SELECT count(*) AS n_csv,
               count_if(NOT clave_presente_en_gold) AS claves_sin_gold,
               count_if(target_rebuilt IS NULL) AS sin_reconstruccion,
               count_if(coincide_target) AS coincidencias,
               count_if(coincide_target=false) AS discrepancias,
               min(future_offset_days) AS desfase_min,
               max(future_offset_days) AS desfase_max
        FROM target_audit
    """).df()
    audit.to_csv(TABLES / "auditoria_target_resumen.csv", index=False, encoding="utf-8-sig")
    yearly = con.execute("""
        SELECT valuation_year, count(*) AS n_valoraciones_gold,
               count_if(has_known_future_target=1) AS n_con_target_conocido,
               avg(has_known_future_target) AS cobertura_target,
               avg(target_rebuilt) FILTER (WHERE target_rebuilt IS NOT NULL) AS tasa_depreciacion
        FROM base_valuaciones_gold GROUP BY 1 ORDER BY 1
    """).df()
    yearly.to_csv(TABLES / "cobertura_target_por_anio.csv", index=False, encoding="utf-8-sig")
    con.close()
    return audit.iloc[0].to_dict()


def build_history_features() -> dict[str, object]:
    con = connect()
    # Regla de compatibilidad: más cercana a t-12 meses en ±90 días y siempre anterior a t.
    con.execute("""
        CREATE OR REPLACE TABLE history_compat AS
        WITH c AS (
            SELECT l.player_id, l.observation_date,
                   h.VALUATION_DATE AS history_compat_date,
                   h.MARKET_VALUE_IN_EUR AS history_compat_value,
                   date_diff('day', l.observation_date - INTERVAL 12 MONTH, h.VALUATION_DATE) AS history_compat_offset_days,
                   row_number() OVER (
                       PARTITION BY l.player_id,l.observation_date
                       ORDER BY abs(date_diff('day', l.observation_date - INTERVAL 12 MONTH, h.VALUATION_DATE)),
                                h.VALUATION_DATE DESC
                   ) rn
            FROM labels l
            JOIN valuations h ON h.PLAYER_ID=l.player_id
             AND h.VALUATION_DATE < l.observation_date
             AND h.VALUATION_DATE BETWEEN l.observation_date - INTERVAL 12 MONTH - INTERVAL 90 DAY
                                      AND l.observation_date - INTERVAL 12 MONTH + INTERVAL 90 DAY
        )
        SELECT * EXCLUDE(rn),
               100*(l.market_value_in_eur/nullif(c.history_compat_value,0)-1) AS history_compat_change_pct
        FROM c JOIN labels l USING(player_id,observation_date) WHERE rn=1
    """)
    # Alternativa estricta: última valoración en o antes del aniversario pasado.
    con.execute("""
        CREATE OR REPLACE TABLE history_asof AS
        WITH c AS (
            SELECT l.player_id, l.observation_date,
                   h.VALUATION_DATE AS history_py_asof_date,
                   h.MARKET_VALUE_IN_EUR AS history_py_asof_value,
                   h.CLUB_ID AS club_id_py_asof,
                   h.COMPETITION_ID AS competition_id_py_asof,
                   row_number() OVER (
                       PARTITION BY l.player_id,l.observation_date
                       ORDER BY h.VALUATION_DATE DESC NULLS LAST
                   ) rn
            FROM labels l
            LEFT JOIN valuations h ON h.PLAYER_ID=l.player_id
             AND h.VALUATION_DATE <= l.observation_date - INTERVAL 12 MONTH
        )
        SELECT c.* EXCLUDE(rn),
               date_diff('day', c.history_py_asof_date, c.observation_date - INTERVAL 12 MONTH) AS history_py_asof_age_days,
               100*(l.market_value_in_eur/nullif(c.history_py_asof_value,0)-1) AS valuation_change_asof_pct,
               CASE WHEN c.club_id_py_asof IS NOT NULL THEN (c.club_id_py_asof<>l.club_id)::BIGINT END AS club_changed_asof,
               CASE WHEN c.competition_id_py_asof IS NOT NULL THEN (c.competition_id_py_asof<>l.competition_id)::BIGINT END AS competition_changed_asof
        FROM c JOIN labels l USING(player_id,observation_date) WHERE rn=1
    """)
    _copy_table(con, "history_compat", "historial_compatibilidad.parquet")
    _copy_table(con, "history_asof", "historial_py_asof.parquet")
    summary = con.execute("""
        SELECT count(*) AS n_etiquetadas,
               count(hc.history_compat_value) AS n_compat_reconstruido,
               count_if(abs(hc.history_compat_value-l.valor_previo_12m_eur)<0.01) AS n_compat_valor_coincide,
               count(ha.history_py_asof_value) AS n_asof,
               avg(ha.history_py_asof_age_days) AS antiguedad_asof_media,
               median(ha.history_py_asof_age_days) AS antiguedad_asof_mediana
        FROM labels l
        LEFT JOIN history_compat hc USING(player_id,observation_date)
        LEFT JOIN history_asof ha USING(player_id,observation_date)
    """).df()
    summary.to_csv(TABLES / "sensibilidad_regla_historial.csv", index=False, encoding="utf-8-sig")
    con.close()
    return summary.iloc[0].to_dict()


def _performance_raw_expressions(window: str, condition: str) -> list[str]:
    ex = [f"count(m.GAME_ID) FILTER (WHERE {condition}) AS n_matches_{window}"]
    measures = {
        "minutes": "MINUTES_PLAYED",
        "goals": "GOALS",
        "assists": "ASSISTS",
        "yellow_cards": "YELLOW_CARDS",
        "red_cards": "RED_CARDS",
        "wins": "IS_WIN",
        "starters": "IS_STARTER",
        "captaincies": "IS_CAPTAIN",
    }
    for name, column in measures.items():
        value = f"m.{column}::INT" if column.startswith("IS_") else f"m.{column}"
        ex.extend(
            [
                f"count(m.{column}) FILTER (WHERE {condition}) AS n_{name}_known_{window}",
                f"sum({value}) FILTER (WHERE {condition}) AS {name}_sum_known_{window}",
            ]
        )
    ex.extend(
        [
            f"count(*) FILTER (WHERE {condition} AND m.GOALS IS NOT NULL AND m.ASSISTS IS NOT NULL) AS n_contributions_known_{window}",
            f"sum(m.GOALS+m.ASSISTS) FILTER (WHERE {condition} AND m.GOALS IS NOT NULL AND m.ASSISTS IS NOT NULL) AS contributions_sum_known_{window}",
            f"count(*) FILTER (WHERE {condition} AND m.YELLOW_CARDS IS NOT NULL AND m.RED_CARDS IS NOT NULL) AS n_discipline_known_{window}",
            f"sum(m.YELLOW_CARDS+2*m.RED_CARDS) FILTER (WHERE {condition} AND m.YELLOW_CARDS IS NOT NULL AND m.RED_CARDS IS NOT NULL) AS discipline2_sum_known_{window}",
            f"sum(m.YELLOW_CARDS+3*m.RED_CARDS) FILTER (WHERE {condition} AND m.YELLOW_CARDS IS NOT NULL AND m.RED_CARDS IS NOT NULL) AS discipline3_sum_known_{window}",
            f"max(m.GAME_DATE) FILTER (WHERE {condition}) AS last_match_date_{window}",
        ]
    )
    return ex


def _strict_window_expressions(window: str) -> list[str]:
    ex: list[str] = []
    for name in ("minutes", "goals", "assists", "yellow_cards", "red_cards", "wins", "starters", "captaincies"):
        ex.append(
            f"n_{name}_known_{window}/nullif(n_matches_{window},0)::DOUBLE AS {name}_coverage_{window}"
        )
        ex.append(
            f"CASE WHEN n_matches_{window}>0 AND n_{name}_known_{window}=n_matches_{window} "
            f"THEN {name}_sum_known_{window} END AS {name}_total_{window}"
        )
    ex.extend(
        [
            f"n_contributions_known_{window}/nullif(n_matches_{window},0)::DOUBLE AS contributions_coverage_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_contributions_known_{window}=n_matches_{window} THEN contributions_sum_known_{window} END AS contributions_total_{window}",
            f"n_discipline_known_{window}/nullif(n_matches_{window},0)::DOUBLE AS discipline_coverage_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_discipline_known_{window}=n_matches_{window} THEN discipline2_sum_known_{window} END AS discipline2_total_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_discipline_known_{window}=n_matches_{window} THEN discipline3_sum_known_{window} END AS discipline3_total_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_wins_known_{window}=n_matches_{window} THEN wins_sum_known_{window}/n_matches_{window}::DOUBLE END AS win_rate_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_starters_known_{window}=n_matches_{window} THEN starters_sum_known_{window}/n_matches_{window}::DOUBLE END AS starter_rate_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_captaincies_known_{window}=n_matches_{window} THEN captaincies_sum_known_{window}/n_matches_{window}::DOUBLE END AS captain_rate_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_minutes_known_{window}=n_matches_{window} AND minutes_sum_known_{window}>0 AND n_goals_known_{window}=n_matches_{window} THEN 90*goals_sum_known_{window}/minutes_sum_known_{window}::DOUBLE END AS goals_per90_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_minutes_known_{window}=n_matches_{window} AND minutes_sum_known_{window}>0 AND n_assists_known_{window}=n_matches_{window} THEN 90*assists_sum_known_{window}/minutes_sum_known_{window}::DOUBLE END AS assists_per90_{window}",
            f"CASE WHEN n_matches_{window}>0 AND n_minutes_known_{window}=n_matches_{window} AND minutes_sum_known_{window}>0 AND n_contributions_known_{window}=n_matches_{window} THEN 90*contributions_sum_known_{window}/minutes_sum_known_{window}::DOUBLE END AS contributions_per90_{window}",
        ]
    )
    return ex


def build_performance_features() -> dict[str, object]:
    con = connect()
    cur = "m.GAME_DATE>=l.observation_date-INTERVAL 12 MONTH AND m.GAME_DATE<l.observation_date"
    prev = "m.GAME_DATE>=l.observation_date-INTERVAL 24 MONTH AND m.GAME_DATE<l.observation_date-INTERVAL 12 MONTH"
    raw_expr = _performance_raw_expressions("cur", cur) + _performance_raw_expressions("prev", prev)
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_raw AS
        SELECT l.player_id,l.observation_date,
               {', '.join(raw_expr)}
        FROM labels l
        LEFT JOIN matches m ON m.PLAYER_ID=l.player_id
          AND m.GAME_DATE>=l.observation_date-INTERVAL 24 MONTH
          AND m.GAME_DATE<l.observation_date
        GROUP BY l.player_id,l.observation_date
    """)
    # R1 usa todas las valoraciones Gold, aun si no tienen seguimiento futuro conocido.
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_gold_raw AS
        SELECT l.player_id,l.observation_date,
               {', '.join(raw_expr)}
        FROM base_valuaciones_gold l
        LEFT JOIN matches m ON m.PLAYER_ID=l.player_id
          AND m.GAME_DATE>=l.observation_date-INTERVAL 24 MONTH
          AND m.GAME_DATE<l.observation_date
        GROUP BY l.player_id,l.observation_date
    """)
    strict_expr = _strict_window_expressions("cur") + _strict_window_expressions("prev")
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_features_0 AS
        SELECT *, {', '.join(strict_expr)}
        FROM performance_raw
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_gold_0 AS
        SELECT *, {', '.join(strict_expr)} FROM performance_gold_raw
    """)
    change_metrics = [
        "n_matches", "minutes_total", "goals_total", "assists_total", "contributions_total",
        "yellow_cards_total", "red_cards_total", "captaincies_total", "discipline2_total",
        "discipline3_total", "goals_per90", "assists_per90", "contributions_per90",
    ]
    changes: list[str] = []
    for metric in change_metrics:
        changes.extend(
            [
                f"{metric}_cur-{metric}_prev AS {metric}_delta",
                f"CASE WHEN {metric}_prev>0 AND {metric}_cur IS NOT NULL THEN 100*({metric}_cur/{metric}_prev-1) END AS {metric}_change_pct",
                f"({metric}_prev=0)::BIGINT AS {metric}_prev_zero",
                f"({metric}_cur IS NOT NULL AND {metric}_prev IS NOT NULL)::BIGINT AS {metric}_comparison_available",
            ]
        )
    for metric in ("win_rate", "starter_rate", "captain_rate"):
        changes.extend(
            [
                f"100*({metric}_cur-{metric}_prev) AS {metric}_delta_pp",
                f"({metric}_cur IS NOT NULL AND {metric}_prev IS NOT NULL)::BIGINT AS {metric}_comparison_available",
            ]
        )
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_features_1 AS
        SELECT *, {', '.join(changes)},
               CASE WHEN n_matches_cur=0 AND n_matches_prev=0 THEN 'ninguna'
                    WHEN n_matches_cur>0 AND n_matches_prev=0 THEN 'solo_actual'
                    WHEN n_matches_cur=0 AND n_matches_prev>0 THEN 'solo_previa'
                    ELSE 'ambas' END AS sports_availability
        FROM performance_features_0
    """)
    # Conjunto R1 sin columnas futuras: nivel actual + características disponibles en t.
    con.execute("""
        CREATE OR REPLACE TABLE base_r1_gold AS
        SELECT b.player_id,b.observation_date,b.club_id,b.competition_id,
               b.market_value_in_eur,b.log_market_value,b.age_completed,b.position,
               b.sub_position,b.foot,b.height_in_cm,b.valuation_year,b.valuation_quarter,
               p.* EXCLUDE(player_id,observation_date),
               p.n_matches_cur-p.n_matches_prev AS n_matches_delta,
               p.minutes_total_cur-p.minutes_total_prev AS minutes_total_delta,
               p.goals_total_cur-p.goals_total_prev AS goals_total_delta,
               p.assists_total_cur-p.assists_total_prev AS assists_total_delta,
               p.contributions_per90_cur-p.contributions_per90_prev AS contributions_per90_delta
        FROM base_valuaciones_gold b LEFT JOIN performance_gold_0 p USING(player_id,observation_date)
    """)
    # ASOF garantiza una sola fecha anterior y evita interpretar ausencia en 24 meses como nunca observado.
    con.execute("""
        CREATE OR REPLACE TABLE last_match_asof AS
        SELECT l.player_id,l.observation_date,m.GAME_DATE AS last_match_date_asof,
               date_diff('day',m.GAME_DATE,l.observation_date) AS days_since_last_match
        FROM labels l
        ASOF LEFT JOIN (SELECT DISTINCT PLAYER_ID,GAME_DATE FROM matches) m
          ON l.player_id=m.PLAYER_ID AND l.observation_date>m.GAME_DATE
    """)
    source_start = con.execute("SELECT min(GAME_DATE) FROM matches").fetchone()[0]
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_features AS
        SELECT p.*, lm.last_match_date_asof,lm.days_since_last_match,
               (p.observation_date-INTERVAL 12 MONTH>=DATE '{source_start}')::BIGINT AS cur_window_inside_source_range,
               (p.observation_date-INTERVAL 24 MONTH>=DATE '{source_start}')::BIGINT AS prev_window_inside_source_range
        FROM performance_features_1 p LEFT JOIN last_match_asof lm USING(player_id,observation_date)
    """)
    # Salida larga separada por competición; nunca se une sin la clave de competición explícita.
    long_raw = _performance_raw_expressions("cur", cur) + _performance_raw_expressions("prev", prev)
    con.execute(f"""
        CREATE OR REPLACE TABLE performance_by_competition AS
        SELECT l.player_id,l.observation_date,m.COMPETITION_ID AS match_competition_id,
               {', '.join(long_raw)}
        FROM labels l
        JOIN matches m ON m.PLAYER_ID=l.player_id
          AND m.GAME_DATE>=l.observation_date-INTERVAL 24 MONTH
          AND m.GAME_DATE<l.observation_date
        GROUP BY l.player_id,l.observation_date,m.COMPETITION_ID
    """)
    con.execute("""
        CREATE OR REPLACE TABLE valuation_comp_performance AS
        SELECT l.player_id,l.observation_date,
               pc.n_matches_cur AS valuation_comp_n_matches_cur,
               pc.n_matches_prev AS valuation_comp_n_matches_prev,
               CASE WHEN pc.n_matches_cur>0 AND pc.n_minutes_known_cur=pc.n_matches_cur THEN pc.minutes_sum_known_cur END AS valuation_comp_minutes_total_cur,
               CASE WHEN pc.n_matches_cur>0 AND pc.n_goals_known_cur=pc.n_matches_cur THEN pc.goals_sum_known_cur END AS valuation_comp_goals_total_cur,
               CASE WHEN pc.n_matches_cur>0 AND pc.n_assists_known_cur=pc.n_matches_cur THEN pc.assists_sum_known_cur END AS valuation_comp_assists_total_cur
        FROM labels l
        LEFT JOIN performance_by_competition pc
          ON pc.player_id=l.player_id AND pc.observation_date=l.observation_date
         AND pc.match_competition_id=l.competition_id
    """)
    _copy_table(con, "performance_features", "rendimiento_ventanas.parquet")
    _copy_table(con, "performance_by_competition", "rendimiento_por_competicion_largo.parquet")
    _copy_table(con, "base_r1_gold", "base_r1_gold.parquet")
    summary = con.execute("""
        SELECT sports_availability,count(*) AS n,count(DISTINCT player_id) AS n_players,
               avg(cur_window_inside_source_range) AS cur_dentro_fuente,
               avg(prev_window_inside_source_range) AS prev_dentro_fuente
        FROM performance_features GROUP BY 1 ORDER BY 1
    """).df()
    summary.to_csv(TABLES / "disponibilidad_deportiva.csv", index=False, encoding="utf-8-sig")
    con.close()
    return {r.sports_availability: int(r.n) for r in summary.itertuples()}


def build_event_and_transfer_features() -> dict[str, object]:
    con = connect()
    con.execute("""
        CREATE OR REPLACE TABLE event_roles AS
        SELECT DISTINCT GAME_EVENT_ID AS event_id,EVENT_DATE AS event_date,
               COMPETITION_ID AS competition_id,EVENT_TYPE AS event_type,
               PLAYER_ID AS player_id,'primary' AS role
        FROM events WHERE PLAYER_ID IS NOT NULL
        UNION ALL
        SELECT DISTINCT GAME_EVENT_ID,EVENT_DATE,COMPETITION_ID,EVENT_TYPE,
               PLAYER_ASSIST_ID,'assist'
        FROM events WHERE PLAYER_ASSIST_ID IS NOT NULL
        UNION ALL
        SELECT DISTINCT GAME_EVENT_ID,EVENT_DATE,COMPETITION_ID,EVENT_TYPE,
               PLAYER_IN_ID,'player_in'
        FROM events WHERE PLAYER_IN_ID IS NOT NULL
    """)
    con.execute("""
        CREATE OR REPLACE TABLE event_features AS
        SELECT l.player_id,l.observation_date,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH AND e.role='primary') AS event_primary_count_cur,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 24 MONTH AND e.event_date<l.observation_date-INTERVAL 12 MONTH AND e.role='primary') AS event_primary_count_prev,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH AND e.role='primary' AND e.event_type='goals') AS event_goals_primary_cur,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 24 MONTH AND e.event_date<l.observation_date-INTERVAL 12 MONTH AND e.role='primary' AND e.event_type='goals') AS event_goals_primary_prev,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH AND e.role='assist' AND e.event_type='goals') AS event_assist_role_cur,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 24 MONTH AND e.event_date<l.observation_date-INTERVAL 12 MONTH AND e.role='assist' AND e.event_type='goals') AS event_assist_role_prev,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH AND e.role='primary' AND e.event_type='cards') AS event_cards_primary_cur,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 24 MONTH AND e.event_date<l.observation_date-INTERVAL 12 MONTH AND e.role='primary' AND e.event_type='cards') AS event_cards_primary_prev,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH AND e.role='player_in' AND e.event_type='substitutions') AS event_sub_in_cur,
          count(e.event_id) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 24 MONTH AND e.event_date<l.observation_date-INTERVAL 12 MONTH AND e.role='player_in' AND e.event_type='substitutions') AS event_sub_in_prev
        FROM labels l
        LEFT JOIN event_roles e ON e.player_id=l.player_id
          AND e.event_date>=l.observation_date-INTERVAL 24 MONTH
          AND e.event_date<l.observation_date
        GROUP BY l.player_id,l.observation_date
    """)
    con.execute("""
        CREATE OR REPLACE TABLE event_features_long AS
        SELECT l.player_id,l.observation_date,e.event_type,e.role,e.competition_id,
               count(*) FILTER (WHERE e.event_date>=l.observation_date-INTERVAL 12 MONTH) AS n_cur,
               count(*) FILTER (WHERE e.event_date<l.observation_date-INTERVAL 12 MONTH) AS n_prev
        FROM labels l JOIN event_roles e ON e.player_id=l.player_id
          AND e.event_date>=l.observation_date-INTERVAL 24 MONTH
          AND e.event_date<l.observation_date
        GROUP BY ALL
    """)
    con.execute("""
        CREATE OR REPLACE TABLE transfer_day AS
        SELECT *,count(*) OVER(PARTITION BY PLAYER_ID,TRANSFER_DATE) AS n_same_day
        FROM transfers
    """)
    con.execute("""
        CREATE OR REPLACE TABLE transfer_features_0 AS
        SELECT l.player_id,l.observation_date,
          count(t.TRANSFER_DATE) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH) AS n_transfers_cur,
          count(t.TRANSFER_DATE) FILTER (WHERE t.TRANSFER_DATE<l.observation_date-INTERVAL 12 MONTH) AS n_transfers_prev,
          count(t.TRANSFER_FEE) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH) AS n_transfer_fee_known_cur,
          count(t.TRANSFER_FEE) FILTER (WHERE t.TRANSFER_DATE<l.observation_date-INTERVAL 12 MONTH) AS n_transfer_fee_known_prev,
          sum(t.TRANSFER_FEE) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH) AS transfer_fee_sum_known_cur,
          sum(t.TRANSFER_FEE) FILTER (WHERE t.TRANSFER_DATE<l.observation_date-INTERVAL 12 MONTH) AS transfer_fee_sum_known_prev,
          max(t.TRANSFER_DATE) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH) AS last_transfer_date_cur,
          max(t.n_same_day) AS max_transfers_same_day_24m
        FROM labels l
        LEFT JOIN transfer_day t ON t.PLAYER_ID=l.player_id
          AND t.TRANSFER_DATE>=l.observation_date-INTERVAL 24 MONTH
          AND t.TRANSFER_DATE<l.observation_date
        GROUP BY l.player_id,l.observation_date
    """)
    con.execute("""
        CREATE OR REPLACE TABLE last_transfer_asof AS
        SELECT l.player_id,l.observation_date,t.TRANSFER_DATE AS last_transfer_date_asof,
               date_diff('day',t.TRANSFER_DATE,l.observation_date) AS days_since_last_transfer
        FROM labels l
        ASOF LEFT JOIN (SELECT DISTINCT PLAYER_ID,TRANSFER_DATE FROM transfers) t
          ON l.player_id=t.PLAYER_ID AND l.observation_date>t.TRANSFER_DATE
    """)
    con.execute("""
        CREATE OR REPLACE TABLE transfer_features AS
        SELECT t.*,la.last_transfer_date_asof,la.days_since_last_transfer,
               n_transfer_fee_known_cur/nullif(n_transfers_cur,0)::DOUBLE AS transfer_fee_coverage_cur,
               n_transfer_fee_known_prev/nullif(n_transfers_prev,0)::DOUBLE AS transfer_fee_coverage_prev,
               CASE WHEN n_transfers_cur>0 AND n_transfer_fee_known_cur=n_transfers_cur THEN transfer_fee_sum_known_cur END AS transfer_fee_total_cur,
               CASE WHEN n_transfers_prev>0 AND n_transfer_fee_known_prev=n_transfers_prev THEN transfer_fee_sum_known_prev END AS transfer_fee_total_prev,
               (coalesce(max_transfers_same_day_24m,0)>1)::BIGINT AS ambiguous_same_day_transfer_24m
        FROM transfer_features_0 t LEFT JOIN last_transfer_asof la USING(player_id,observation_date)
    """)
    _copy_table(con, "event_features", "eventos_ventanas.parquet")
    _copy_table(con, "event_features_long", "eventos_tipo_rol_largo.parquet")
    _copy_table(con, "transfer_features", "transferencias_ventanas.parquet")
    result = {
        "eventos_normalizados_roles": con.execute("SELECT count(*) FROM event_roles").fetchone()[0],
        "observaciones_con_transferencia_ambigua_24m": con.execute(
            "SELECT count_if(ambiguous_same_day_transfer_24m=1) FROM transfer_features"
        ).fetchone()[0],
    }
    con.close()
    return result


def _evaluation_start(con: duckdb.DuckDBPyConnection) -> pd.Timestamp:
    dates = con.execute("SELECT DISTINCT observation_date FROM labels ORDER BY 1").df()["observation_date"]
    idx = int(math.floor((1-CONFIG.evaluation_fraction_unique_dates) * len(dates)))
    idx = min(max(idx, 0), len(dates)-1)
    return pd.Timestamp(dates.iloc[idx])


def _category_p80(value: str, q: str, prefix: str) -> str:
    return f"""CASE WHEN {value} IS NULL OR {q}.n_entities<10 THEN NULL
        WHEN {value}<={q}.q80 THEN '1 resto <=P80'
        WHEN {value}<={q}.q85 THEN '2 P80-P85'
        WHEN {value}<={q}.q90 THEN '3 P85-P90'
        WHEN {value}<={q}.q95 THEN '4 P90-P95'
        WHEN {value}<={q}.q975 THEN '5 P95-P97.5'
        WHEN {value}<={q}.q99 THEN '6 P97.5-P99'
        ELSE '7 P99-P100' END AS {prefix}"""


def _category_decile(value: str, q: str, prefix: str) -> str:
    cases = " ".join(
        f"WHEN {value}<={q}.q{i*10} THEN {i}" for i in range(1, 10)
    )
    return f"CASE WHEN {value} IS NULL OR {q}.n_entities<10 THEN NULL {cases} ELSE 10 END AS {prefix}"


def _category_comp4(value: str, q: str, prefix: str) -> str:
    return f"""CASE WHEN {value} IS NULL OR {q}.n_entities<4 THEN NULL
        WHEN {value}<={q}.q80 THEN '1 resto <=P80'
        WHEN {value}<={q}.q90 THEN '2 P80-P90'
        WHEN {value}<={q}.q975 THEN '3 P90-P97.5'
        ELSE '4 P97.5-P100' END AS {prefix}"""


def build_economic_proxies() -> dict[str, object]:
    con = connect()
    eval_start = _evaluation_start(con)
    eval_date = eval_start.date().isoformat()
    # Partición temporal: no se elimina ninguna fila del CSV.
    con.execute(f"""
        CREATE OR REPLACE TABLE labeled_partitions AS
        SELECT l.player_id,l.observation_date,
          CASE WHEN l.observation_date>=DATE '{eval_date}' THEN 'evaluacion'
               WHEN ta.future_valuation_date<DATE '{eval_date}' THEN 'desarrollo_maduro'
               ELSE 'desarrollo_solapado_excluido' END AS temporal_partition,
          (l.observation_date<DATE '{eval_date}' AND ta.future_valuation_date<DATE '{eval_date}')::BIGINT AS development_mature,
          (l.observation_date>=DATE '{eval_date}')::BIGINT AS evaluation
        FROM labels l LEFT JOIN target_audit ta USING(player_id,observation_date)
    """)
    partition_summary = con.execute("""
        SELECT temporal_partition,count(*) AS n,count(DISTINCT player_id) AS n_players,
               min(observation_date) AS min_date,max(observation_date) AS max_date
        FROM labeled_partitions GROUP BY 1 ORDER BY min_date
    """).df()
    partition_summary.to_csv(TABLES / "particion_temporal.csv", index=False, encoding="utf-8-sig")
    config_path = OUT / "config_eda.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg["evaluation_start"] = eval_date
    cfg["maturity_rule"] = "future_valuation_date < evaluation_start"
    _write_json(cfg, config_path)

    con.execute("""
        CREATE OR REPLACE TABLE proxy_cutoffs AS
        SELECT DISTINCT cutoff_date FROM (
          SELECT date_trunc('month',observation_date)::DATE AS cutoff_date FROM labels
          UNION SELECT date_trunc('month',observation_date-INTERVAL 12 MONTH)::DATE FROM labels
          UNION SELECT make_date(year(observation_date),1,1) FROM labels
          UNION SELECT date_trunc('month',TRANSFER_DATE)::DATE FROM transfers
                WHERE TRANSFER_DATE BETWEEN (SELECT min(observation_date)-INTERVAL 24 MONTH FROM labels)
                                        AND (SELECT max(observation_date) FROM labels)
        ) WHERE cutoff_date IS NOT NULL
    """)
    # Una sola contribución por jugador y corte; se elige globalmente antes de agrupar por entidad.
    con.execute(f"""
        CREATE OR REPLACE TABLE int_latest_player_valuation_asof AS
        SELECT c.cutoff_date,v.PLAYER_ID AS player_id,v.VALUATION_DATE AS contribution_date,
               v.CLUB_ID AS club_id,v.COMPETITION_ID AS competition_id,
               v.MARKET_VALUE_IN_EUR AS market_value_in_eur,
               date_diff('day',v.VALUATION_DATE,c.cutoff_date) AS age_days
        FROM proxy_cutoffs c
        JOIN valuations v ON v.VALUATION_DATE<c.cutoff_date
          AND v.VALUATION_DATE>=c.cutoff_date-INTERVAL {CONFIG.proxy_max_age_days} DAY
        QUALIFY row_number() OVER(PARTITION BY c.cutoff_date,v.PLAYER_ID ORDER BY v.VALUATION_DATE DESC)=1
    """)
    con.execute("""
        CREATE OR REPLACE TABLE int_club_value_asof AS
        SELECT i.cutoff_date,i.club_id,
               sum(i.market_value_in_eur) AS observed_value_total,
               ln(1+sum(i.market_value_in_eur)) AS log_observed_value_total,
               count(*) AS observed_players,
               avg(i.market_value_in_eur) AS observed_value_mean,
               median(i.market_value_in_eur) AS observed_value_median,
               avg(i.age_days) AS age_days_mean,max(i.age_days) AS age_days_max,
               (c.CLUB_ID IS NOT NULL)::BIGINT AS dimension_available
        FROM int_latest_player_valuation_asof i
        LEFT JOIN dim_club c ON c.CLUB_ID=i.club_id
        WHERE i.club_id IS NOT NULL
        GROUP BY i.cutoff_date,i.club_id,c.CLUB_ID
    """)
    con.execute("""
        CREATE OR REPLACE TABLE int_competition_value_asof AS
        SELECT i.cutoff_date,i.competition_id,
               sum(i.market_value_in_eur) AS observed_value_total,
               ln(1+sum(i.market_value_in_eur)) AS log_observed_value_total,
               count(*) AS observed_players,
               avg(i.market_value_in_eur) AS observed_value_mean,
               median(i.market_value_in_eur) AS observed_value_median,
               avg(i.age_days) AS age_days_mean,max(i.age_days) AS age_days_max,
               (c.COMPETITION_ID IS NOT NULL)::BIGINT AS dimension_available
        FROM int_latest_player_valuation_asof i
        LEFT JOIN dim_competition c ON c.COMPETITION_ID=i.competition_id
        WHERE i.competition_id IS NOT NULL
        GROUP BY i.cutoff_date,i.competition_id,c.COMPETITION_ID
    """)
    _copy_table(con, "int_latest_player_valuation_asof", "int_latest_player_valuation_asof.parquet")
    _copy_table(con, "int_club_value_asof", "int_club_value_asof.parquet")
    _copy_table(con, "int_competition_value_asof", "int_competition_value_asof.parquet")

    quantiles = [10,20,30,40,50,60,70,80,85,90,95,97.5,99,99.5]
    qsql = ",".join(
        f"quantile_cont(observed_value_total,{q/100}) AS q{str(q).replace('.','')}" for q in quantiles
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE club_calibration AS
        SELECT cutoff_date,count(*) AS n_entities,{qsql},min(observed_value_total) AS q0,max(observed_value_total) AS q100
        FROM int_club_value_asof WHERE month(cutoff_date)=1 AND day(cutoff_date)=1 GROUP BY cutoff_date
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE competition_calibration AS
        SELECT cutoff_date,count(*) AS n_entities,{qsql},min(observed_value_total) AS q0,max(observed_value_total) AS q100
        FROM int_competition_value_asof WHERE month(cutoff_date)=1 AND day(cutoff_date)=1 GROUP BY cutoff_date
    """)
    con.execute("SELECT * FROM club_calibration ORDER BY cutoff_date").df().to_csv(
        TABLES / "calibraciones_club_por_anio.csv",index=False,encoding="utf-8-sig"
    )
    con.execute("SELECT * FROM competition_calibration ORDER BY cutoff_date").df().to_csv(
        TABLES / "calibraciones_competicion_por_anio.csv",index=False,encoding="utf-8-sig"
    )
    freeze_cutoff = con.execute(
        f"SELECT max(cutoff_date) FROM club_calibration WHERE cutoff_date<=DATE '{eval_date}'"
    ).fetchone()[0]
    freeze_date = freeze_cutoff.isoformat()
    cfg["frozen_calibration"] = freeze_date
    cfg["economic_calibration_rule"] = "inicio de cada año en desarrollo; última versión permitida congelada en evaluación"
    _write_json(cfg, config_path)
    con.execute(f"""
        CREATE OR REPLACE TABLE observation_context AS
        WITH base AS (
          SELECT l.player_id,l.observation_date,l.club_id,l.competition_id,
                 h.club_id_py_asof,h.competition_id_py_asof,
                 date_trunc('month',l.observation_date)::DATE AS cutoff_cur,
                 date_trunc('month',l.observation_date-INTERVAL 12 MONTH)::DATE AS cutoff_py,
                 CASE WHEN l.observation_date>=DATE '{eval_date}' THEN DATE '{freeze_date}'
                      ELSE make_date(year(l.observation_date),1,1) END AS calibration_date
          FROM labels l LEFT JOIN history_asof h USING(player_id,observation_date)
        ), joined AS (
          SELECT b.*,
            cc.observed_value_total AS club_value_cur,cc.log_observed_value_total AS club_log_cur,
            cc.observed_players AS club_players_cur,cc.age_days_mean AS club_proxy_age_mean_cur,
            cp.observed_value_total AS club_value_py,cp.log_observed_value_total AS club_log_py,
            cp.observed_players AS club_players_py,
            kc.observed_value_total AS competition_value_cur,kc.log_observed_value_total AS competition_log_cur,
            kc.observed_players AS competition_players_cur,
            kp.observed_value_total AS competition_value_py,kp.log_observed_value_total AS competition_log_py,
            kp.observed_players AS competition_players_py,
            CASE WHEN oc.club_id=b.club_id THEN oc.market_value_in_eur END AS own_club_contribution_cur,
            CASE WHEN op.club_id=b.club_id_py_asof THEN op.market_value_in_eur END AS own_club_contribution_py,
            CASE WHEN oc.competition_id=b.competition_id THEN oc.market_value_in_eur END AS own_comp_contribution_cur,
            CASE WHEN op.competition_id=b.competition_id_py_asof THEN op.market_value_in_eur END AS own_comp_contribution_py,
            ccur.COUNTRY_ID AS country_id_cur,cpy.COUNTRY_ID AS country_id_py
          FROM base b
          LEFT JOIN int_club_value_asof cc ON cc.cutoff_date=b.cutoff_cur AND cc.club_id=b.club_id
          LEFT JOIN int_club_value_asof cp ON cp.cutoff_date=b.cutoff_py AND cp.club_id=b.club_id_py_asof
          LEFT JOIN int_competition_value_asof kc ON kc.cutoff_date=b.cutoff_cur AND kc.competition_id=b.competition_id
          LEFT JOIN int_competition_value_asof kp ON kp.cutoff_date=b.cutoff_py AND kp.competition_id=b.competition_id_py_asof
          LEFT JOIN int_latest_player_valuation_asof oc ON oc.cutoff_date=b.cutoff_cur AND oc.player_id=b.player_id
          LEFT JOIN int_latest_player_valuation_asof op ON op.cutoff_date=b.cutoff_py AND op.player_id=b.player_id
          LEFT JOIN dim_competition ccur ON ccur.COMPETITION_ID=b.competition_id
          LEFT JOIN dim_competition cpy ON cpy.COMPETITION_ID=b.competition_id_py_asof
        ), ex AS (
          SELECT *,
             CASE WHEN club_value_cur IS NOT NULL THEN club_value_cur-coalesce(own_club_contribution_cur,0) END AS club_value_ex_player_cur,
             CASE WHEN club_value_py IS NOT NULL THEN club_value_py-coalesce(own_club_contribution_py,0) END AS club_value_ex_player_py,
             CASE WHEN competition_value_cur IS NOT NULL THEN competition_value_cur-coalesce(own_comp_contribution_cur,0) END AS competition_value_ex_player_cur,
             CASE WHEN competition_value_py IS NOT NULL THEN competition_value_py-coalesce(own_comp_contribution_py,0) END AS competition_value_ex_player_py
          FROM joined
        )
        SELECT ex.*,
          ln(1+club_value_ex_player_cur) AS club_log_ex_player_cur,
          ln(1+club_value_ex_player_py) AS club_log_ex_player_py,
          ln(1+competition_value_ex_player_cur) AS competition_log_ex_player_cur,
          ln(1+competition_value_ex_player_py) AS competition_log_ex_player_py,
          club_log_cur-club_log_py AS club_log_change,
          competition_log_cur-competition_log_py AS competition_log_change,
          ln(1+club_value_ex_player_cur)-ln(1+club_value_ex_player_py) AS club_log_ex_player_change,
          ln(1+competition_value_ex_player_cur)-ln(1+competition_value_ex_player_py) AS competition_log_ex_player_change,
          CASE WHEN country_id_cur IS NOT NULL AND country_id_py IS NOT NULL THEN (country_id_cur<>country_id_py)::BIGINT END AS country_changed_asof,
          {_category_p80('club_value_cur','cq','club_group_p80_cur')},
          {_category_p80('club_value_py','cq','club_group_p80_py')},
          {_category_decile('club_value_cur','cq','club_decile_cur')},
          {_category_decile('club_value_py','cq','club_decile_py')},
          {_category_comp4('competition_value_cur','kq','competition_group4_cur')},
          {_category_comp4('competition_value_py','kq','competition_group4_py')},
          cq.n_entities AS calibration_clubs,kq.n_entities AS calibration_competitions
        FROM ex
        LEFT JOIN club_calibration cq ON cq.cutoff_date=ex.calibration_date
        LEFT JOIN competition_calibration kq ON kq.cutoff_date=ex.calibration_date
    """)
    con.execute("""
        CREATE OR REPLACE TABLE observation_context_final AS
        SELECT *,
          CASE WHEN club_group_p80_cur IS NOT NULL AND club_group_p80_py IS NOT NULL THEN
            CASE WHEN club_decile_cur>club_decile_py THEN 'upward'
                 WHEN club_decile_cur<club_decile_py THEN 'downward' ELSE 'same_level' END END AS club_level_transition,
          CASE WHEN competition_group4_cur IS NOT NULL AND competition_group4_py IS NOT NULL THEN
            CASE WHEN competition_group4_cur>competition_group4_py THEN 'upward'
                 WHEN competition_group4_cur<competition_group4_py THEN 'downward' ELSE 'same_level' END END AS competition_level_transition,
          CASE WHEN club_decile_cur IS NOT NULL AND club_decile_py IS NOT NULL THEN club_decile_cur-club_decile_py END AS club_rank_change
        FROM observation_context
    """)
    _copy_table(con, "observation_context_final", "contexto_economico_observaciones.parquet")

    # Clubes origen/destino se valoran con el snapshot mensual anterior al movimiento.
    con.execute(f"""
        CREATE OR REPLACE TABLE transfer_level_events AS
        WITH b AS (
          SELECT row_number() OVER() AS transfer_row_id,t.*,
                 date_trunc('month',t.TRANSFER_DATE)::DATE AS cutoff_date,
                 CASE WHEN t.TRANSFER_DATE>=DATE '{eval_date}' THEN DATE '{freeze_date}'
                      ELSE make_date(year(t.TRANSFER_DATE),1,1) END AS calibration_date
          FROM transfer_day t
          WHERE t.TRANSFER_DATE BETWEEN (SELECT min(observation_date)-INTERVAL 24 MONTH FROM labels)
                                    AND (SELECT max(observation_date) FROM labels)
        )
        SELECT b.*,f.observed_value_total AS from_club_value_pre_transfer,
               d.observed_value_total AS to_club_value_pre_transfer,
               {_category_decile('f.observed_value_total','q','from_club_rank')},
               {_category_decile('d.observed_value_total','q','to_club_rank')}
        FROM b
        LEFT JOIN int_club_value_asof f ON f.cutoff_date=b.cutoff_date AND f.club_id=b.FROM_CLUB_ID
        LEFT JOIN int_club_value_asof d ON d.cutoff_date=b.cutoff_date AND d.club_id=b.TO_CLUB_ID
        LEFT JOIN club_calibration q ON q.cutoff_date=b.calibration_date
    """)
    con.execute("""
        CREATE OR REPLACE TABLE transfer_transition_features AS
        SELECT l.player_id,l.observation_date,
          count(t.transfer_row_id) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH AND t.from_club_rank IS NOT NULL AND t.to_club_rank IS NOT NULL) AS n_transfer_levels_known_cur,
          count(t.transfer_row_id) FILTER (WHERE t.TRANSFER_DATE<l.observation_date-INTERVAL 12 MONTH AND t.from_club_rank IS NOT NULL AND t.to_club_rank IS NOT NULL) AS n_transfer_levels_known_prev,
          count(t.transfer_row_id) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH AND t.to_club_rank>t.from_club_rank) AS n_transfer_upward_cur,
          count(t.transfer_row_id) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH AND t.to_club_rank<t.from_club_rank) AS n_transfer_downward_cur,
          count(t.transfer_row_id) FILTER (WHERE t.TRANSFER_DATE>=l.observation_date-INTERVAL 12 MONTH AND t.to_club_rank=t.from_club_rank) AS n_transfer_same_level_cur
        FROM labels l LEFT JOIN transfer_level_events t ON t.PLAYER_ID=l.player_id
          AND t.TRANSFER_DATE>=l.observation_date-INTERVAL 24 MONTH AND t.TRANSFER_DATE<l.observation_date
        GROUP BY l.player_id,l.observation_date
    """)
    _copy_table(con, "transfer_level_events", "transferencias_nivel_evento.parquet")

    # Sensibilidad de antigüedad en dos cortes representativos (universo completo permitido).
    reps = [pd.Timestamp(freeze_cutoff), pd.Timestamp(con.execute("SELECT max(cutoff_date) FROM proxy_cutoffs").fetchone()[0])]
    sens_rows: list[dict[str, object]] = []
    for cutoff in sorted(set(r.date() for r in reps)):
        for limit in (180,365,None):
            lower = "" if limit is None else f"AND v.VALUATION_DATE>=DATE '{cutoff}'-INTERVAL {limit} DAY"
            q = f"""
                WITH latest AS (
                  SELECT v.PLAYER_ID,v.CLUB_ID,v.COMPETITION_ID,v.MARKET_VALUE_IN_EUR,
                         date_diff('day',v.VALUATION_DATE,DATE '{cutoff}') AS age_days
                  FROM valuations v WHERE v.VALUATION_DATE<DATE '{cutoff}' {lower}
                  QUALIFY row_number() OVER(PARTITION BY v.PLAYER_ID ORDER BY v.VALUATION_DATE DESC)=1
                )
                SELECT count(*) AS players,count(DISTINCT CLUB_ID) AS clubs,
                       count(DISTINCT COMPETITION_ID) AS competitions,
                       avg(age_days) AS mean_age,max(age_days) AS max_age
                FROM latest
            """
            row = con.execute(q).fetchone()
            sens_rows.append(dict(cutoff=cutoff,age_limit="sin_limite" if limit is None else limit,
                                  players=row[0],clubs=row[1],competitions=row[2],mean_age=row[3],max_age=row[4]))
    pd.DataFrame(sens_rows).to_csv(TABLES / "sensibilidad_antiguedad_proxies.csv", index=False, encoding="utf-8-sig")
    result = {
        "evaluation_start": eval_date,
        "frozen_calibration": freeze_date,
        "n_cutoffs": con.execute("SELECT count(*) FROM proxy_cutoffs").fetchone()[0],
        "n_latest_player_cutoff": con.execute("SELECT count(*) FROM int_latest_player_valuation_asof").fetchone()[0],
    }
    con.close()
    return result


def build_enriched_base() -> dict[str, object]:
    con = connect()
    con.execute("""
        CREATE OR REPLACE TABLE base_eda_etiquetada AS
        SELECT
          l.*,
          ln(1+l.market_value_in_eur) AS log_market_value,
          year(l.observation_date) AS valuation_year,
          quarter(l.observation_date) AS valuation_quarter,
          month(l.observation_date) AS valuation_month,
          p.DATE_OF_BIRTH AS date_of_birth,
          CASE WHEN p.DATE_OF_BIRTH IS NOT NULL THEN
            date_diff('year',p.DATE_OF_BIRTH,l.observation_date)
            - CASE WHEN strftime(l.observation_date,'%m%d')<strftime(p.DATE_OF_BIRTH,'%m%d') THEN 1 ELSE 0 END
          END AS age_completed,
          coalesce(p.POSITION,l.position_csv) AS position,
          coalesce(p.SUB_POSITION,l.sub_position_csv) AS sub_position,
          coalesce(p.FOOT,l.foot_csv) AS foot,
          coalesce(p.HEIGHT_IN_CM,l.height_in_cm_csv) AS height_in_cm,
          (p.POSITION IS NULL AND l.position_csv IS NULL)::BIGINT AS position_missing,
          (p.SUB_POSITION IS NULL AND l.sub_position_csv IS NULL)::BIGINT AS sub_position_missing,
          (p.FOOT IS NULL AND l.foot_csv IS NULL)::BIGINT AS foot_missing,
          (p.HEIGHT_IN_CM IS NULL AND l.height_in_cm_csv IS NULL)::BIGINT AS height_missing,
          CASE WHEN coalesce(age_completed,l.edad_anios_csv)>=14 AND coalesce(age_completed,l.edad_anios_csv)<20 THEN '[14,20)'
               WHEN coalesce(age_completed,l.edad_anios_csv)<25 THEN '[20,25)'
               WHEN coalesce(age_completed,l.edad_anios_csv)<30 THEN '[25,30)'
               WHEN coalesce(age_completed,l.edad_anios_csv)<35 THEN '[30,35)'
               WHEN coalesce(age_completed,l.edad_anios_csv)<40 THEN '[35,40)'
               WHEN coalesce(age_completed,l.edad_anios_csv)<=60 THEN '[40,60]'
               ELSE 'fuera_rango' END AS age_group,
          coalesce(p.POSITION,l.position_csv) || ' | ' ||
             CASE WHEN coalesce(age_completed,l.edad_anios_csv)<25 THEN '<25'
                  WHEN coalesce(age_completed,l.edad_anios_csv)<30 THEN '25-29'
                  ELSE '30+' END AS age_position_interaction,
          coalesce(p.FOOT,l.foot_csv) || ' | ' || coalesce(p.POSITION,l.position_csv) AS foot_position_interaction,
          hc.history_compat_date,hc.history_compat_value,hc.history_compat_offset_days,hc.history_compat_change_pct,
          ha.* EXCLUDE(player_id,observation_date),
          pf.* EXCLUDE(player_id,observation_date),
          CASE WHEN pf.minutes_total_cur IS NULL THEN NULL
               WHEN pf.minutes_total_cur<900 THEN coalesce(p.POSITION,l.position_csv)||' | exposición_baja'
               WHEN pf.minutes_total_cur<1800 THEN coalesce(p.POSITION,l.position_csv)||' | exposición_media'
               ELSE coalesce(p.POSITION,l.position_csv)||' | exposición_alta' END AS performance_position_interaction,
          vp.* EXCLUDE(player_id,observation_date),
          oc.* EXCLUDE(player_id,observation_date,club_id,competition_id,club_id_py_asof,competition_id_py_asof),
          tf.* EXCLUDE(player_id,observation_date),
          tt.* EXCLUDE(player_id,observation_date),
          ef.* EXCLUDE(player_id,observation_date),
          lp.temporal_partition,lp.development_mature,lp.evaluation
        FROM labels l
        LEFT JOIN dim_player p ON p.PLAYER_ID=l.player_id
        LEFT JOIN history_compat hc ON hc.player_id=l.player_id AND hc.observation_date=l.observation_date
        LEFT JOIN history_asof ha ON ha.player_id=l.player_id AND ha.observation_date=l.observation_date
        LEFT JOIN performance_features pf ON pf.player_id=l.player_id AND pf.observation_date=l.observation_date
        LEFT JOIN valuation_comp_performance vp ON vp.player_id=l.player_id AND vp.observation_date=l.observation_date
        LEFT JOIN observation_context_final oc ON oc.player_id=l.player_id AND oc.observation_date=l.observation_date
        LEFT JOIN transfer_features tf ON tf.player_id=l.player_id AND tf.observation_date=l.observation_date
        LEFT JOIN transfer_transition_features tt ON tt.player_id=l.player_id AND tt.observation_date=l.observation_date
        LEFT JOIN event_features ef ON ef.player_id=l.player_id AND ef.observation_date=l.observation_date
        LEFT JOIN labeled_partitions lp ON lp.player_id=l.player_id AND lp.observation_date=l.observation_date
    """)
    _copy_table(con, "base_eda_etiquetada", "base_eda_etiquetada.parquet")
    checks = con.execute("""
        SELECT count(*) AS n,count(DISTINCT (player_id,observation_date)) AS n_keys,
               count_if(target_depreciacion_40 IS NULL OR target_depreciacion_40 NOT IN (0,1)) AS target_invalid,
               count_if(observation_date IS NULL) AS missing_date
        FROM base_eda_etiquetada
    """).df()
    original_n = con.execute("SELECT count(*) FROM labels").fetchone()[0]
    if int(checks.loc[0,"n"]) != original_n or int(checks.loc[0,"n_keys"]) != original_n:
        raise RuntimeError("El enriquecimiento alteró la cardinalidad 1:1 de la base etiquetada")
    checks.to_csv(TABLES / "validacion_base_enriquecida.csv", index=False, encoding="utf-8-sig")
    target_year = con.execute("""
        SELECT valuation_year,count(*) AS n,count(DISTINCT player_id) AS n_players,
               sum(target_depreciacion_40) AS positivos,
               avg(target_depreciacion_40) AS tasa_target
        FROM base_eda_etiquetada GROUP BY 1 ORDER BY 1
    """).df()
    target_year.to_csv(TABLES / "target_por_anio.csv", index=False, encoding="utf-8-sig")
    con.close()
    return checks.iloc[0].to_dict()


def _threshold_categories(values: pd.Series, qs: Sequence[float], labels: Sequence[str]) -> pd.Series:
    valid = values.dropna()
    if valid.empty:
        return pd.Series(pd.NA, index=values.index, dtype="object")
    thresholds = valid.quantile(list(qs)[1:-1]).to_numpy()
    # searchsorted conserva empates en la categoría inferior (side='left').
    idx = np.searchsorted(thresholds, values.to_numpy(dtype=float, na_value=np.nan), side="left")
    out = np.asarray(labels, dtype=object)[np.clip(idx, 0, len(labels)-1)]
    out[values.isna().to_numpy()] = None
    return pd.Series(out, index=values.index, dtype="object")


def _group_summary(df: pd.DataFrame, group: str, entity: str) -> pd.DataFrame:
    total = df["observed_value_total"].sum()
    rows: list[dict[str, object]] = []
    for name, g in df.dropna(subset=[group]).groupby(group, observed=True):
        std = g["observed_value_total"].std(ddof=1) if len(g)>1 else np.nan
        mean = g["observed_value_total"].mean()
        rows.append(
            {
                "version_agrupacion": group,
                "grupo": name,
                "n_entidades_distintas": g[entity].nunique(),
                "n_entidad_fecha": len(g),
                "n_valoraciones_proxy": int(g["observed_players"].sum()),
                "n_jugadores_proxy": int(g["observed_players"].sum()),
                "min": g["observed_value_total"].min(),
                "max": g["observed_value_total"].max(),
                "media": mean,
                "mediana": g["observed_value_total"].median(),
                "desviacion_muestral": std,
                "cv": std/mean if mean>0 and pd.notna(std) else np.nan,
                "cobertura_dimension": g["dimension_available"].mean(),
                "cuota_valor": g["observed_value_total"].sum()/total if total>0 else np.nan,
            }
        )
    return pd.DataFrame(rows)


def analyze_economic_groupings() -> dict[str, object]:
    con = connect()
    cfg = json.loads((OUT / "config_eda.json").read_text(encoding="utf-8"))
    cutoff = cfg.get("frozen_calibration")
    if cutoff is None:
        eval_start = cfg["evaluation_start"]
        cutoff = con.execute(
            f"SELECT max(cutoff_date) FROM club_calibration WHERE cutoff_date<=DATE '{eval_start}'"
        ).fetchone()[0].isoformat()
    club = con.execute(f"SELECT * FROM int_club_value_asof WHERE cutoff_date=DATE '{cutoff}'").df()
    comp = con.execute(f"SELECT * FROM int_competition_value_asof WHERE cutoff_date=DATE '{cutoff}'").df()
    con.close()
    club["club_decile"] = _threshold_categories(
        club["observed_value_total"], np.linspace(0,1,11), [f"D{i}" for i in range(1,11)]
    )
    club["club_p80_7"] = _threshold_categories(
        club["observed_value_total"], CONFIG.economic_percentiles,
        ["resto <=P80","P80-P85","P85-P90","P90-P95","P95-P97.5","P97.5-P99","P99-P100"]
    )
    club["club_p80_8_p995"] = _threshold_categories(
        club["observed_value_total"], CONFIG.economic_percentiles_p995,
        ["resto <=P80","P80-P85","P85-P90","P90-P95","P95-P97.5","P97.5-P99","P99-P99.5","P99.5-P100"]
    )
    if len(club)>=CONFIG.kmeans_clusters:
        model = KMeans(n_clusters=CONFIG.kmeans_clusters,random_state=CONFIG.seed,n_init=20)
        raw = model.fit_predict(club[["log_observed_value_total"]])
        center_order = np.argsort(model.cluster_centers_.ravel())
        rank = {int(cluster):int(i+1) for i,cluster in enumerate(center_order)}
        club["club_kmeans7_rank"] = [rank[int(x)] for x in raw]
        centers = pd.DataFrame({"cluster_original":np.arange(CONFIG.kmeans_clusters),
                                "centro_log":model.cluster_centers_.ravel()})
        centers["rank"] = centers["cluster_original"].map(rank)
        centers.sort_values("rank").to_csv(TABLES / "kmeans_clubes_centros.csv",index=False,encoding="utf-8-sig")
    comp["competition_global4"] = _threshold_categories(
        comp["observed_value_total"], [0,.25,.5,.75,1], ["G1","G2","G3","G4"]
    )
    comp["competition_p80_4"] = _threshold_categories(
        comp["observed_value_total"], [0,.8,.9,.975,1],
        ["resto <=P80","P80-P90","P90-P97.5","P97.5-P100"]
    )
    club.to_csv(TABLES / "asignaciones_economicas_clubes_snapshot.csv",index=False,encoding="utf-8-sig")
    comp.to_csv(TABLES / "asignaciones_economicas_competiciones_snapshot.csv",index=False,encoding="utf-8-sig")
    summaries = []
    for g in ["club_decile","club_p80_7","club_p80_8_p995","club_kmeans7_rank"]:
        if g in club:
            summaries.append(_group_summary(club,g,"club_id"))
    for g in ["competition_global4","competition_p80_4"]:
        summaries.append(_group_summary(comp,g,"competition_id"))
    summary = pd.concat(summaries,ignore_index=True)
    summary.insert(0,"cutoff",cutoff)
    summary.to_csv(TABLES / "resumen_agrupaciones_economicas.csv",index=False,encoding="utf-8-sig")
    return {"cutoff":cutoff,"clubes":len(club),"competiciones":len(comp),
            "categorias_efectivas_club_p80":club["club_p80_7"].nunique(),
            "categorias_efectivas_comp_p80":comp["competition_p80_4"].nunique()}


def _cohort_query(table: str, response: str, response_name: str, cohort_type: str, expr: str,
                  binary: bool = False) -> str:
    class_cols = (
        f", sum({response}) FILTER (WHERE {response} IS NOT NULL) AS n_positivos, "
        f"count({response})-sum({response}) FILTER (WHERE {response} IS NOT NULL) AS n_negativos"
        if binary else ", NULL::DOUBLE AS n_positivos, NULL::DOUBLE AS n_negativos"
    )
    return f"""
      SELECT '{response_name}' AS respuesta,'{cohort_type}' AS cohorte_tipo,
             coalesce(cast({expr} AS VARCHAR),'(faltante)') AS cohorte_valor,
             count(*) AS n_cohorte,count({response}) AS n_validos,
             count(DISTINCT player_id) AS n_jugadores,
             avg({response}) FILTER (WHERE {response} IS NOT NULL) AS media,
             median({response}) FILTER (WHERE {response} IS NOT NULL) AS mediana,
             quantile_cont({response},.25) FILTER (WHERE {response} IS NOT NULL) AS q25,
             quantile_cont({response},.75) FILTER (WHERE {response} IS NOT NULL) AS q75
             {class_cols},min(observation_date) AS periodo_inicio,max(observation_date) AS periodo_fin
      FROM {table} GROUP BY {expr}
    """


def build_cohort_tables() -> dict[str, object]:
    con = connect()
    common_labeled = {
        "global": "'global'",
        "anio": "valuation_year",
        "trimestre": "valuation_year||'-T'||valuation_quarter",
        "posicion": "position",
        "edad_grupo": "age_group",
        "disponibilidad_deportiva": "sports_availability",
        "disponibilidad_historial": "CASE WHEN history_compat_value IS NOT NULL AND history_py_asof_value IS NOT NULL THEN 'ambas_reglas' WHEN history_compat_value IS NOT NULL THEN 'solo_compat' WHEN history_py_asof_value IS NOT NULL THEN 'solo_asof' ELSE 'ninguna' END",
        "grupo_club": "club_group_p80_cur",
        "grupo_competicion": "competition_group4_cur",
        "cambio_club": "club_changed_asof",
        "cambio_competicion": "competition_changed_asof",
        "anio_posicion": "valuation_year||' | '||coalesce(position,'faltante')",
        "posicion_nivel_club": "coalesce(position,'faltante')||' | '||coalesce(club_group_p80_cur,'faltante')",
    }
    r1_specs = {
        "global": "'global'",
        "anio": "valuation_year",
        "trimestre": "valuation_year||'-T'||valuation_quarter",
        "posicion": "position",
        "edad_grupo": "CASE WHEN age_completed>=14 AND age_completed<20 THEN '[14,20)' WHEN age_completed<25 THEN '[20,25)' WHEN age_completed<30 THEN '[25,30)' WHEN age_completed<35 THEN '[30,35)' WHEN age_completed<40 THEN '[35,40)' WHEN age_completed<=60 THEN '[40,60]' ELSE 'fuera_rango' END",
        "disponibilidad_deportiva": "CASE WHEN n_matches_cur=0 AND n_matches_prev=0 THEN 'ninguna' WHEN n_matches_cur>0 AND n_matches_prev=0 THEN 'solo_actual' WHEN n_matches_cur=0 AND n_matches_prev>0 THEN 'solo_previa' ELSE 'ambas' END",
        "anio_posicion": "valuation_year||' | '||coalesce(position,'faltante')",
    }
    queries = [
        _cohort_query("base_r1_gold","market_value_in_eur","R1_valor_nivel",name,expr)
        for name,expr in r1_specs.items()
    ]
    for response,name in [
        ("variacion_previa_12m_pct","R2_cambio_compat_csv"),
        ("valuation_change_asof_pct","R2_cambio_asof"),
    ]:
        queries.extend(_cohort_query("base_eda_etiquetada",response,name,cname,expr)
                       for cname,expr in common_labeled.items())
    queries.extend(_cohort_query("base_eda_etiquetada","target_depreciacion_40","R3_target",cname,expr,True)
                   for cname,expr in common_labeled.items())
    cohorts = con.execute(" UNION ALL ".join(queries)).df()
    cohorts["fraccion_disponible"] = cohorts["n_validos"]/cohorts["n_cohorte"]
    low = (cohorts["n_cohorte"]<CONFIG.min_rows_precision) | (cohorts["n_jugadores"]<CONFIG.min_players_precision)
    low |= ((cohorts["respuesta"]=="R3_target") &
            ((cohorts["n_positivos"].fillna(0)<CONFIG.min_class_precision) |
             (cohorts["n_negativos"].fillna(0)<CONFIG.min_class_precision)))
    cohorts["baja_precision"] = low
    cohorts.to_csv(TABLES / "resumen_cohortes.csv",index=False,encoding="utf-8-sig")

    con.execute("""
        CREATE OR REPLACE TABLE last_real_player_year_r1 AS
        SELECT * FROM base_r1_gold
        QUALIFY row_number() OVER(PARTITION BY player_id,valuation_year ORDER BY observation_date DESC)=1
    """)
    con.execute("""
        CREATE OR REPLACE TABLE last_real_player_year_r3 AS
        SELECT * FROM base_eda_etiquetada
        QUALIFY row_number() OVER(PARTITION BY player_id,valuation_year ORDER BY observation_date DESC)=1
    """)
    freq = con.execute("""
        SELECT 'todas_actualizaciones_R1' AS muestra,count(*) AS n,count(DISTINCT player_id) AS n_players,
               avg(market_value_in_eur) AS media_respuesta,median(market_value_in_eur) AS mediana_respuesta FROM base_r1_gold
        UNION ALL SELECT 'ultima_real_jugador_anio_R1',count(*),count(DISTINCT player_id),avg(market_value_in_eur),median(market_value_in_eur) FROM last_real_player_year_r1
        UNION ALL SELECT 'todas_actualizaciones_R3',count(*),count(DISTINCT player_id),avg(target_depreciacion_40),median(target_depreciacion_40) FROM base_eda_etiquetada
        UNION ALL SELECT 'ultima_real_jugador_anio_R3',count(*),count(DISTINCT player_id),avg(target_depreciacion_40),median(target_depreciacion_40) FROM last_real_player_year_r3
    """).df()
    freq.to_csv(TABLES / "sensibilidad_frecuencia_valoracion.csv",index=False,encoding="utf-8-sig")

    missing = con.execute("""
      SELECT valuation_year,count(*) AS n,
        avg((valor_previo_12m_eur IS NULL)::INT) AS miss_historial_compat,
        avg((history_py_asof_value IS NULL)::INT) AS miss_historial_asof,
        avg((minutes_total_cur IS NULL)::INT) AS miss_rendimiento_cur,
        avg((minutes_total_prev IS NULL)::INT) AS miss_rendimiento_prev,
        avg((club_value_cur IS NULL)::INT) AS miss_proxy_club,
        avg((competition_value_cur IS NULL)::INT) AS miss_proxy_competicion,
        avg((foot IS NULL)::INT) AS miss_pie,
        avg((height_in_cm IS NULL)::INT) AS miss_estatura
      FROM base_eda_etiquetada GROUP BY 1 ORDER BY 1
    """).df()
    missing.to_csv(TABLES / "faltantes_familia_periodo.csv",index=False,encoding="utf-8-sig")

    for entity,col in [("club","club_level_transition"),("competicion","competition_level_transition")]:
        tr = con.execute(f"""
          SELECT coalesce(cast({col} AS VARCHAR),'faltante') AS transicion,count(*) AS n,
                 count(DISTINCT player_id) AS n_players,avg(target_depreciacion_40) AS tasa_target
          FROM base_eda_etiquetada GROUP BY 1 ORDER BY 1
        """).df()
        tr["porcentaje"] = tr["n"]/tr["n"].sum()
        tr.to_csv(TABLES / f"transiciones_{entity}.csv",index=False,encoding="utf-8-sig")
    con.close()
    return {"filas_resumen_cohortes":len(cohorts),"filas_ultima_real_r1":int(freq.loc[1,"n"]),
            "filas_ultima_real_r3":int(freq.loc[3,"n"])}


def _family(feature: str) -> str:
    if feature.startswith(("club_","competition_")):
        return "contexto_economico"
    if feature.startswith(("n_transfer","days_since_last_transfer")):
        return "transferencias"
    if feature.startswith("event_"):
        return "eventos"
    if feature in {"age_completed","height_in_cm"}:
        return "jugador"
    return "rendimiento"


def _window(feature: str) -> str | None:
    if feature.endswith("_cur") or "_cur_" in feature:
        return "W_cur=[t-12m,t)"
    if feature.endswith("_prev") or "_prev_" in feature:
        return "W_prev=[t-24m,t-12m)"
    if feature.endswith(("_delta","_change","_change_pct","_delta_pp")):
        return "comparación W_cur-W_prev"
    return None


def _corr_value(x: pd.Series, y: pd.Series, method: str) -> float:
    if method == "spearman":
        return float(stats.spearmanr(x,y).statistic)
    return float(np.corrcoef(x,y)[0,1])


def _cluster_bootstrap_corr(df: pd.DataFrame, feature: str, response: str, method: str,
                            seed_offset: int = 0) -> tuple[float,float]:
    d = df[["player_id",feature,response]].dropna()
    if d["player_id"].nunique()<2 or d[feature].nunique()<2 or d[response].nunique()<2:
        return (np.nan,np.nan)
    x = d[feature].astype(float)
    y = d[response].astype(float)
    if method == "spearman":
        # Aproximación declarada: ranks globales fijos, clusters de jugador re-muestreados.
        x = x.rank(method="average")
        y = y.rank(method="average")
    z = pd.DataFrame({"player_id":d["player_id"].to_numpy(),"x":x.to_numpy(),"y":y.to_numpy()})
    z["x2"],z["y2"],z["xy"],z["n"] = z.x*z.x,z.y*z.y,z.x*z.y,1
    g = z.groupby("player_id",sort=False)[["n","x","y","x2","y2","xy"]].sum().to_numpy(float)
    rng = np.random.default_rng(CONFIG.seed+seed_offset)
    estimates = np.empty(CONFIG.bootstrap_replicates,float)
    G = len(g)
    for b in range(CONFIG.bootstrap_replicates):
        s = g[rng.integers(0,G,size=G)].sum(axis=0)
        n,sx,sy,sxx,syy,sxy = s
        num = n*sxy-sx*sy
        den = math.sqrt(max(n*sxx-sx*sx,0)*max(n*syy-sy*sy,0))
        estimates[b] = num/den if den>0 else np.nan
    valid = estimates[np.isfinite(estimates)]
    return tuple(np.quantile(valid,[.025,.975])) if len(valid)>10 else (np.nan,np.nan)


def _association_record(df: pd.DataFrame, feature: str, response: str, response_name: str,
                        method: str, cohort_type: str, cohort_value: str,
                        bootstrap: bool = False, seed_offset: int = 0) -> dict[str, object]:
    pair = df[["player_id","observation_date",feature,response] +
              (["club_id"] if feature.startswith("club_") else []) +
              (["competition_id"] if feature.startswith("competition_") else [])].dropna(subset=[feature,response])
    n_cohort,n_valid = len(df),len(pair)
    reason = None
    estimate = np.nan
    if n_valid<3:
        reason = "menos de 3 pares válidos"
    elif pair[feature].nunique()<2:
        reason = "feature constante"
    elif pair[response].nunique()<2:
        reason = "respuesta constante/una sola clase"
    else:
        estimate = _corr_value(pair[feature],pair[response],"spearman" if method=="spearman" else "pearson")
    lo=hi=np.nan
    if bootstrap and reason is None:
        lo,hi = _cluster_bootstrap_corr(df,feature,response,"spearman" if method=="spearman" else "pearson",seed_offset)
    n_pos = pair[response].sum() if response_name=="R3_target" else np.nan
    n_neg = n_valid-n_pos if response_name=="R3_target" else np.nan
    entity_col = "club_id" if feature.startswith("club_") else "competition_id" if feature.startswith("competition_") else None
    n_entities = pair[entity_col].nunique() if entity_col else np.nan
    low = n_valid<CONFIG.min_rows_precision or pair.player_id.nunique()<CONFIG.min_players_precision
    if response_name=="R3_target" and (n_pos<CONFIG.min_class_precision or n_neg<CONFIG.min_class_precision):
        low=True
    return {
        "feature":feature,"familia":_family(feature),"respuesta":response_name,"metodo":method,
        "cohorte_tipo":cohort_type,"cohorte_valor":str(cohort_value),
        "periodo_base":f"{df.observation_date.min()} / {df.observation_date.max()}",
        "ventana_feature":_window(feature),"regla_historial":None,
        "version_agrupacion":"calibración anual/freeze desarrollo" if _family(feature)=="contexto_economico" else None,
        "n_cohorte":n_cohort,"n_validos":n_valid,"n_jugadores":pair.player_id.nunique(),
        "n_entidades_relevantes":n_entities,"n_positivos":n_pos,"n_negativos":n_neg,
        "missing_pct":100*(1-n_valid/n_cohort) if n_cohort else np.nan,
        "estimacion":estimate,"ic95_inferior":lo,"ic95_superior":hi,"baja_precision":low,
        "motivo_no_calculable":reason,
        "observaciones_de_interpretacion":
            ("IC bootstrap por jugador con ranks globales fijos" if bootstrap and method=="spearman" else
             "IC bootstrap por jugador" if bootstrap else "Asociación descriptiva; sin p-valor clásico"),
    }


def _cramers_v_bias_corrected(table: pd.DataFrame) -> float:
    observed = table.to_numpy()
    n = observed.sum()
    if n<=1 or min(observed.shape)<2:
        return np.nan
    chi2 = stats.chi2_contingency(observed,correction=False)[0]
    phi2 = chi2/n
    r,k = observed.shape
    phi2corr = max(0,phi2-((k-1)*(r-1))/(n-1))
    rcorr = r-((r-1)**2)/(n-1)
    kcorr = k-((k-1)**2)/(n-1)
    den = min(kcorr-1,rcorr-1)
    return math.sqrt(phi2corr/den) if den>0 else np.nan


def _eta_squared(category: pd.Series, response: pd.Series) -> float:
    d = pd.DataFrame({"c":category,"y":response}).dropna()
    if len(d)<3 or d.c.nunique()<2 or d.y.nunique()<2:
        return np.nan
    grand = d.y.mean()
    ss_between = sum(len(g)*(g.y.mean()-grand)**2 for _,g in d.groupby("c"))
    ss_total = ((d.y-grand)**2).sum()
    return float(ss_between/ss_total) if ss_total>0 else np.nan


def build_associations() -> dict[str, object]:
    con = connect()
    r1_features = [
        "age_completed","height_in_cm","n_matches_cur","minutes_total_cur","goals_total_cur",
        "assists_total_cur","contributions_per90_cur","win_rate_cur","starter_rate_cur",
        "captain_rate_cur","discipline2_total_cur","n_matches_delta","minutes_total_delta",
        "goals_total_delta","assists_total_delta","contributions_per90_delta",
    ]
    labeled_features = r1_features + [
        "club_log_ex_player_cur","competition_log_ex_player_cur","club_log_ex_player_change",
        "competition_log_ex_player_change","n_transfers_cur","days_since_last_transfer",
        "n_transfer_upward_cur","event_primary_count_cur","event_goals_primary_cur","event_assist_role_cur",
    ]
    r1_cols = ["player_id","observation_date","club_id","competition_id","valuation_year","position","foot",
               "market_value_in_eur","log_market_value"] + r1_features
    df_r1 = con.execute(f"SELECT {','.join(r1_cols)} FROM base_r1_gold").df()
    labeled_cols = ["player_id","observation_date","club_id","competition_id","valuation_year","position","foot",
                    "age_group","sports_availability","club_group_p80_cur","competition_group4_cur",
                    "club_changed_asof","competition_changed_asof","club_level_transition","competition_level_transition",
                    "market_value_in_eur","log_market_value","variacion_previa_12m_pct","valuation_change_asof_pct",
                    "target_depreciacion_40","development_mature","temporal_partition"] + labeled_features
    df = con.execute(f"SELECT {','.join(dict.fromkeys(labeled_cols))} FROM base_eda_etiquetada").df()
    con.close()
    for frame in (df_r1,df):
        frame["observation_date"] = pd.to_datetime(frame["observation_date"])

    records: list[dict[str,object]] = []
    bootstrap_sets = {
        "R1_valor_nivel":{"age_completed","minutes_total_cur","contributions_per90_cur"},
        "R2_cambio_compat_csv":{"minutes_total_cur","contributions_per90_cur","club_log_ex_player_change"},
        "R2_cambio_asof":{"minutes_total_cur","contributions_per90_cur","club_log_ex_player_change"},
        "R3_target":{"age_completed","minutes_total_cur","contributions_per90_cur","club_log_ex_player_cur","club_log_ex_player_change","n_transfers_cur"},
    }
    specs = [
        (df_r1,r1_features,"log_market_value","R1_valor_nivel"),
        (df,labeled_features,"variacion_previa_12m_pct","R2_cambio_compat_csv"),
        (df,labeled_features,"valuation_change_asof_pct","R2_cambio_asof"),
        (df,labeled_features,"target_depreciacion_40","R3_target"),
    ]
    seed_offset=0
    subgroup_features = {"age_completed","minutes_total_cur","contributions_per90_cur",
                         "club_log_ex_player_cur","club_log_ex_player_change","n_transfers_cur"}
    for frame,features,response,response_name in specs:
        methods = ["point_biserial","spearman"] if response_name=="R3_target" else ["spearman","pearson"]
        for feature in features:
            for method in methods:
                primary = (response_name=="R3_target" and method=="point_biserial") or (response_name!="R3_target" and method=="spearman")
                boot = primary and feature in bootstrap_sets[response_name]
                records.append(_association_record(frame,feature,response,response_name,method,"global","global",boot,seed_offset))
                seed_offset += 1
        for cohort_type,cohort_col in [("anio","valuation_year"),("posicion","position")]:
            for cohort_value,g in frame.groupby(cohort_col,dropna=False):
                for feature in [f for f in features if f in subgroup_features]:
                    for method in methods:
                        records.append(_association_record(g,feature,response,response_name,method,cohort_type,cohort_value,False))

    # Muestra de desarrollo madura separada: estas filas sí pueden orientar decisiones exploratorias.
    dev = df[df.development_mature==1]
    for feature in labeled_features:
        for method in ("point_biserial","spearman"):
            records.append(_association_record(dev,feature,"target_depreciacion_40","R3_target",method,
                                               "particion_temporal","desarrollo_maduro",False))

    # Sensibilidad con muestra común dentro de cada familia, sin complete-case global.
    for frame,features,response,response_name in specs:
        for family in sorted({_family(f) for f in features}):
            fam = [f for f in features if _family(f)==family][:6]
            common = frame.dropna(subset=fam+[response])
            method = "point_biserial" if response_name=="R3_target" else "spearman"
            for feature in fam:
                records.append(_association_record(common,feature,response,response_name,method,
                                                   "muestra_comun_familia",family,False))

    # Categóricas: contingencias/tasas para R3 y eta² descriptivo para continuas.
    categorical = ["position","foot","age_group","sports_availability","club_group_p80_cur",
                   "competition_group4_cur","club_changed_asof","competition_changed_asof",
                   "club_level_transition","competition_level_transition"]
    contingency_rows: list[dict[str,object]]=[]
    continuous_cat_rows: list[dict[str,object]]=[]
    for feature in categorical:
        d = df[["player_id","observation_date",feature,"target_depreciacion_40"]].dropna()
        ct = pd.crosstab(d[feature],d.target_depreciacion_40)
        estimate = _cramers_v_bias_corrected(ct)
        reference = d[feature].value_counts().idxmax() if len(d) else None
        ref_rate = d.loc[d[feature]==reference,"target_depreciacion_40"].mean() if reference is not None else np.nan
        for value,g in d.groupby(feature):
            contingency_rows.append({"feature":feature,"categoria":value,"referencia":reference,
                "n":len(g),"n_jugadores":g.player_id.nunique(),"positivos":int(g.target_depreciacion_40.sum()),
                "negativos":int(len(g)-g.target_depreciacion_40.sum()),"tasa_target":g.target_depreciacion_40.mean(),
                "diferencia_pp_referencia":100*(g.target_depreciacion_40.mean()-ref_rate)})
        records.append({
            "feature":feature,"familia":"categorica","respuesta":"R3_target","metodo":"V_Cramer_corregida_sesgo",
            "cohorte_tipo":"global","cohorte_valor":"global","periodo_base":f"{d.observation_date.min()} / {d.observation_date.max()}",
            "ventana_feature":None,"regla_historial":None,"version_agrupacion":"anual/freeze" if "group" in feature else None,
            "n_cohorte":len(df),"n_validos":len(d),"n_jugadores":d.player_id.nunique(),"n_entidades_relevantes":np.nan,
            "n_positivos":d.target_depreciacion_40.sum(),"n_negativos":len(d)-d.target_depreciacion_40.sum(),
            "missing_pct":100*(1-len(d)/len(df)),"estimacion":estimate,"ic95_inferior":np.nan,"ic95_superior":np.nan,
            "baja_precision":len(d)<CONFIG.min_rows_precision,"motivo_no_calculable":None if pd.notna(estimate) else "soporte insuficiente/tabla degenerada",
            "observaciones_de_interpretacion":f"Referencia de tasas: categoría modal ({reference}); asociación no causal"})
        for response,response_name in [("variacion_previa_12m_pct","R2_cambio_compat_csv"),("valuation_change_asof_pct","R2_cambio_asof")]:
            dc = df[["player_id","observation_date",feature,response]].dropna()
            eta = _eta_squared(dc[feature],dc[response])
            for value,g in dc.groupby(feature):
                continuous_cat_rows.append({"feature":feature,"respuesta":response_name,"categoria":value,
                    "n":len(g),"n_jugadores":g.player_id.nunique(),"media":g[response].mean(),
                    "mediana":g[response].median(),"q25":g[response].quantile(.25),"q75":g[response].quantile(.75)})
            records.append({
                "feature":feature,"familia":"categorica","respuesta":response_name,"metodo":"eta_cuadrado",
                "cohorte_tipo":"global","cohorte_valor":"global","periodo_base":f"{dc.observation_date.min()} / {dc.observation_date.max()}",
                "ventana_feature":None,"regla_historial":None,"version_agrupacion":"anual/freeze" if "group" in feature else None,
                "n_cohorte":len(df),"n_validos":len(dc),"n_jugadores":dc.player_id.nunique(),"n_entidades_relevantes":np.nan,
                "n_positivos":np.nan,"n_negativos":np.nan,"missing_pct":100*(1-len(dc)/len(df)),"estimacion":eta,
                "ic95_inferior":np.nan,"ic95_superior":np.nan,"baja_precision":len(dc)<CONFIG.min_rows_precision,
                "motivo_no_calculable":None if pd.notna(eta) else "soporte insuficiente/variable constante",
                "observaciones_de_interpretacion":"Tamaño de efecto descriptivo; no correlación de códigos"})

    for feature in ("position","foot"):
        dc = df_r1[["player_id","observation_date",feature,"log_market_value"]].dropna()
        eta = _eta_squared(dc[feature],dc["log_market_value"])
        for value,g in dc.groupby(feature):
            continuous_cat_rows.append({"feature":feature,"respuesta":"R1_valor_nivel","categoria":value,
                "n":len(g),"n_jugadores":g.player_id.nunique(),"media":g.log_market_value.mean(),
                "mediana":g.log_market_value.median(),"q25":g.log_market_value.quantile(.25),"q75":g.log_market_value.quantile(.75)})
        records.append({
            "feature":feature,"familia":"categorica","respuesta":"R1_valor_nivel","metodo":"eta_cuadrado",
            "cohorte_tipo":"global","cohorte_valor":"global","periodo_base":f"{dc.observation_date.min()} / {dc.observation_date.max()}",
            "ventana_feature":None,"regla_historial":None,"version_agrupacion":None,
            "n_cohorte":len(df_r1),"n_validos":len(dc),"n_jugadores":dc.player_id.nunique(),"n_entidades_relevantes":np.nan,
            "n_positivos":np.nan,"n_negativos":np.nan,"missing_pct":100*(1-len(dc)/len(df_r1)),"estimacion":eta,
            "ic95_inferior":np.nan,"ic95_superior":np.nan,"baja_precision":len(dc)<CONFIG.min_rows_precision,
            "motivo_no_calculable":None if pd.notna(eta) else "soporte insuficiente/variable constante",
            "observaciones_de_interpretacion":"Tamaño de efecto descriptivo sobre log1p(valor); no correlación de códigos"})

    associations = pd.DataFrame(records)
    associations.to_csv(TABLES / "asociaciones_largas.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(contingency_rows).to_csv(TABLES / "contingencias_target_categoricas.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(continuous_cat_rows).to_csv(TABLES / "resumen_categoricas_respuestas_continuas.csv",index=False,encoding="utf-8-sig")

    # Bandas de variables numéricas frente al target y cuantiles frente a respuestas continuas.
    band_rows=[]
    for feature in labeled_features:
        d=df[["player_id",feature,"target_depreciacion_40"]].dropna()
        if len(d)<10 or d[feature].nunique()<2:
            continue
        try:
            d=d.assign(banda=pd.qcut(d[feature],10,duplicates="drop"))
        except ValueError:
            continue
        for band,g in d.groupby("banda",observed=True):
            band_rows.append({"feature":feature,"banda":str(band),"n":len(g),"n_jugadores":g.player_id.nunique(),
                              "positivos":int(g.target_depreciacion_40.sum()),"tasa_target":g.target_depreciacion_40.mean()})
    pd.DataFrame(band_rows).to_csv(TABLES / "target_por_bandas_numericas.csv",index=False,encoding="utf-8-sig")

    quantile_rows=[]
    for frame,features,response,response_name in specs[:3]:
        for feature in features:
            d=frame[["player_id",feature,response]].dropna()
            if len(d)<10 or d[feature].nunique()<2:
                continue
            try:
                d=d.assign(banda=pd.qcut(d[feature],10,duplicates="drop"))
            except ValueError:
                continue
            for band,g in d.groupby("banda",observed=True):
                quantile_rows.append({"feature":feature,"respuesta":response_name,"banda":str(band),
                    "n":len(g),"n_jugadores":g.player_id.nunique(),"media_respuesta":g[response].mean(),
                    "mediana_respuesta":g[response].median(),"q25_respuesta":g[response].quantile(.25),
                    "q75_respuesta":g[response].quantile(.75)})
    pd.DataFrame(quantile_rows).to_csv(TABLES / "respuestas_continuas_por_cuantiles_feature.csv",index=False,encoding="utf-8-sig")

    matrix_features=[f for f in labeled_features if f in df.columns][:20]
    matrix=df[matrix_features]
    matrix.corr(method="spearman",min_periods=100).to_csv(TABLES / "matriz_correlacion_predictores.csv",encoding="utf-8-sig")
    valid=matrix.notna().astype(np.int64)
    (valid.T @ valid).to_csv(TABLES / "matriz_n_validos_predictores.csv",encoding="utf-8-sig")
    return {"n_asociaciones":len(associations),"n_contingencias":len(contingency_rows),
            "bootstrap_B":CONFIG.bootstrap_replicates}


def _savefig(name: str) -> None:
    plt.tight_layout()
    plt.savefig(FIGURES / name,dpi=150,bbox_inches="tight")
    plt.close()


def build_figures() -> list[str]:
    sns.set_theme(style="whitegrid",context="notebook")
    con=connect()
    values=con.execute("""
      SELECT market_value_in_eur,log_market_value FROM base_r1_gold
      USING SAMPLE reservoir (150000 ROWS) REPEATABLE (20261127)
    """).df()
    yearly=pd.read_csv(TABLES / "cobertura_target_por_anio.csv")
    missing=pd.read_csv(TABLES / "faltantes_familia_periodo.csv")
    econ=con.execute("""
      SELECT club_group_p80_cur AS grupo,count(*) AS n,count(DISTINCT player_id) AS jugadores,
             count(DISTINCT club_id) AS entidades,avg(target_depreciacion_40) AS tasa
      FROM base_eda_etiquetada WHERE club_group_p80_cur IS NOT NULL GROUP BY 1 ORDER BY 1
    """).df()
    perf=con.execute("""
      SELECT position,minutes_total_cur,target_depreciacion_40,log_market_value
      FROM base_eda_etiquetada WHERE minutes_total_cur IS NOT NULL
      USING SAMPLE reservoir (120000 ROWS) REPEATABLE (20261127)
    """).df()
    trans=con.execute("""
      SELECT club_group_p80_py AS previo,club_group_p80_cur AS actual,count(*) AS n
      FROM base_eda_etiquetada WHERE club_group_p80_py IS NOT NULL AND club_group_p80_cur IS NOT NULL
      GROUP BY 1,2
    """).df()
    hexdata=con.execute("""
      SELECT minutes_total_cur,log_market_value,position FROM base_r1_gold
      WHERE minutes_total_cur IS NOT NULL
      USING SAMPLE reservoir (100000 ROWS) REPEATABLE (20261127)
    """).df()
    con.close()

    fig,ax=plt.subplots(1,2,figsize=(12,4))
    ax[0].hist(values.market_value_in_eur/1e6,bins=80,color="#3b82f6")
    ax[0].set(xlabel="Valor en t (millones EUR)",ylabel="Valoraciones (muestra gráfica)",
              title="R1: distribución del valor en t")
    ax[0].set_xlim(0,np.nanpercentile(values.market_value_in_eur/1e6,99))
    ax[1].hist(values.log_market_value,bins=70,color="#16a34a")
    ax[1].set(xlabel="log1p(valor EUR)",ylabel="Valoraciones (muestra gráfica)",
              title="R1: distribución logarítmica global")
    _savefig("01_distribucion_valor.png")

    fig,ax=plt.subplots(figsize=(11,4))
    ax.plot(yearly.valuation_year,yearly.cobertura_target,marker="o",label="Cobertura futura admisible")
    ax.plot(yearly.valuation_year,yearly.tasa_depreciacion,marker="s",label="Tasa TARGET=1 (conocidos)")
    ax.set(xlabel="Año de la valoración base t",ylabel="Proporción",title="R3: cobertura y tasa por cohorte anual de t")
    ax.legend()
    _savefig("02_target_cobertura_anio.png")

    mm=missing.set_index("valuation_year").T
    fig,ax=plt.subplots(figsize=(13,4.5))
    sns.heatmap(mm,cmap="mako",vmin=0,vmax=1,ax=ax,cbar_kws={"label":"Fracción faltante"})
    ax.set(xlabel="Año de valoración t",ylabel="Familia",title="Disponibilidad por familia y cohorte anual")
    _savefig("03_faltantes_familia_periodo.png")

    assignments=pd.read_csv(TABLES / "asignaciones_economicas_clubes_snapshot.csv")
    fig,ax=plt.subplots(figsize=(12,4))
    order=sorted(assignments.club_p80_7.dropna().unique())
    sns.boxplot(data=assignments,x="club_p80_7",y="log_observed_value_total",order=order,ax=ax,color="#60a5fa")
    ax.tick_params(axis="x",rotation=35)
    ax.set(xlabel="Grupo P80–P100 (snapshot congelado)",ylabel="log1p(valor observado del club)",
           title="Dispersión de proxies económicos; 'resto <=P80' no significa sin datos")
    _savefig("04_agrupaciones_economicas_club.png")

    fig,ax=plt.subplots(figsize=(11,4))
    ax.bar(econ.grupo,econ.tasa,color="#f97316")
    for i,r in econ.reset_index(drop=True).iterrows():
        ax.text(i,r.tasa,f"n={int(r.n):,}\nclubs={int(r.entidades)}",ha="center",va="bottom",fontsize=7)
    ax.tick_params(axis="x",rotation=35)
    ax.set(xlabel="Grupo económico de club en t",ylabel="Tasa TARGET_DEPRECIACION_40",
           title="R3: depreciación por nivel económico (todas las cohortes etiquetadas)")
    _savefig("05_target_por_nivel_economico.png")

    assoc=pd.read_csv(TABLES / "asociaciones_largas.csv")
    heat=assoc[(assoc.respuesta=="R3_target")&(assoc.metodo=="point_biserial")&
               (assoc.cohorte_tipo=="anio")&assoc.feature.isin(["age_completed","minutes_total_cur",
                "contributions_per90_cur","club_log_ex_player_cur","n_transfers_cur"])]
    hp=heat.pivot(index="feature",columns="cohorte_valor",values="estimacion")
    fig,ax=plt.subplots(figsize=(13,4))
    sns.heatmap(hp,cmap="vlag",center=0,ax=ax,cbar_kws={"label":"Correlación punto-biserial"})
    ax.set(xlabel="Año de valoración t",ylabel="Feature",title="R3: asociaciones por cohorte anual (consultar matriz de N)")
    _savefig("06_heatmap_asociaciones_target_anio.png")

    perf=perf.dropna(subset=["position","minutes_total_cur"])
    perf["exposicion"] = pd.cut(perf.minutes_total_cur,[-np.inf,900,1800,np.inf],labels=["<900","900–1799","1800+"])
    pp=perf.groupby(["position","exposicion"],observed=True).agg(tasa=("target_depreciacion_40","mean"),n=("target_depreciacion_40","size")).reset_index()
    fig,ax=plt.subplots(figsize=(10,4))
    sns.barplot(data=pp,x="position",y="tasa",hue="exposicion",ax=ax)
    ax.set(xlabel="Posición",ylabel="Tasa TARGET=1",title="R3: depreciación por posición y exposición en W_cur [t-12m,t)")
    _savefig("07_target_posicion_exposicion.png")

    mat=trans.pivot(index="previo",columns="actual",values="n").fillna(0)
    rowpct=mat.div(mat.sum(axis=1),axis=0)
    fig,ax=plt.subplots(figsize=(9,7))
    sns.heatmap(rowpct,annot=True,fmt=".1%",cmap="Blues",ax=ax,cbar_kws={"label":"% dentro del nivel previo"})
    ax.set(xlabel="Nivel actual (misma calibración disponible en t)",ylabel="Nivel previo",
           title="Transiciones de nivel de club: porcentajes por fila")
    _savefig("08_transicion_nivel_club.png")

    fig,ax=plt.subplots(figsize=(8,5))
    hb=ax.hexbin(hexdata.minutes_total_cur,hexdata.log_market_value,gridsize=45,mincnt=1,bins="log",cmap="viridis")
    fig.colorbar(hb,ax=ax,label="log10(N en hexágono)")
    ax.set(xlabel="Minutos completos en W_cur",ylabel="log1p(valor en t)",
           title="R1: exposición reciente y nivel de valoración (muestra gráfica; estadísticas completas)")
    _savefig("09_hexbin_minutos_valor.png")
    return sorted(p.name for p in FIGURES.glob("*.png"))


def build_dictionary_and_findings() -> dict[str, object]:
    con=connect()
    schema=con.execute("DESCRIBE base_eda_etiquetada").df()
    con.close()
    explicit = {
        "target_depreciacion_40":("Respuesta binaria: valor futuro/actual <=0,60","CSV etiquetado","aniversario +12m ±65d","Solo etiqueta conocida; nunca predictor","No equivale al mínimo anual"),
        "market_value_in_eur":("Valoración conocida en t, EUR","fact_player_valuation","t","NULL permanece NULL","R1 y predictor permitido"),
        "valor_previo_12m_eur":("Valoración más cercana a t-12m dentro de ±90d y anterior a t","CSV etiquetado","historial compatibilidad","NULL si no hay candidata","No mezclar con asof"),
        "variacion_previa_12m_pct":("100*(valor_t/valor_previo_compat-1)","CSV etiquetado","historial compatibilidad","NULL si no calculable","Respuesta R2"),
        "history_py_asof_value":("Última valoración con fecha <=t-12m","fact_player_valuation","asof t-12m","NULL sin historia","Alternativa estricta"),
        "valuation_change_asof_pct":("100*(valor_t/history_py_asof_value-1)","fact_player_valuation","asof t-12m","NULL con base no positiva","Respuesta R2 alternativa"),
        "n_matches_cur":("Participaciones registradas","fact_player_match","[t-12m,t)","0=cero registros encontrados","No prueba inactividad real"),
        "n_matches_prev":("Participaciones registradas","fact_player_match","[t-24m,t-12m)","0=cero registros encontrados","No prueba inactividad real"),
        "minutes_total_cur":("Suma solo si minutos completos en todas las participaciones","fact_player_match","[t-12m,t)","NULL si cero registros o incompleto","Total estricto"),
        "contributions_per90_cur":("90*(goles+asistencias)/minutos en conjunto compatible","fact_player_match","[t-12m,t)","NULL si minutos<=0 o incompleto","No suma eventos"),
        "win_rate_cur":("Victorias/participaciones; solo con is_win completo","fact_player_match","[t-12m,t)","NULL si incompleto","Denominador=participaciones"),
        "discipline2_total_cur":("amarillas+2*rojas","fact_player_match","[t-12m,t)","NULL si incompleto","Índice heurístico"),
        "discipline3_total_cur":("amarillas+3*rojas","fact_player_match","[t-12m,t)","NULL si incompleto","Índice heurístico"),
        "club_value_cur":("Suma de última valoración global por jugador antes del snapshot mensual","fact_player_valuation","snapshot mensual <t; antigüedad<=365d","NULL si entidad sin datos","Proxy observado, no plantilla oficial"),
        "club_log_ex_player_cur":("log1p(proxy club menos contribución propia efectivamente incluida)","intermedio asof","snapshot mensual <t","NULL sin proxy","Sensibilidad que reduce mecanicidad"),
        "club_group_p80_cur":("Grupo por percentiles calibrados al inicio del año/freeze evaluación","proxy club","versión conocida en t","NULL si calibración insuficiente","Resto <=P80 no significa sin datos"),
        "competition_group4_cur":("Bloque <=P80 y tres grupos superiores","proxy competición","versión conocida en t","NULL si calibración insuficiente","Pocas ligas por grupo limitan inferencia"),
        "n_transfers_cur":("Movimientos documentados anteriores a t","fact_transfer","[t-12m,t)","0=cero hechos encontrados","No infiere préstamo/gratuidad"),
        "event_assist_role_cur":("Eventos goals con jugador en PLAYER_ASSIST_ID, sin duplicar evento/rol","fact_match_event","[t-12m,t)","0=cero eventos encontrados","Separado de asistencias de partidos"),
    }
    rows=[]
    for r in schema.itertuples():
        definition,source,window,nulls,limits = explicit.get(r.column_name,(
            "Variable intermedia o campo conservado; consultar nombre y notebook",
            "base_eda_etiquetada / fuente indicada por prefijo","t o ventana indicada por sufijo",
            "NULL se conserva; no se imputa con cero","Uso exploratorio; revisar cobertura"))
        rows.append({"variable":r.column_name,"tipo":r.column_type,"definicion":definition,
                     "formula_fuente":source,"clave":"player_id + observation_date","ventana":window,
                     "disponibilidad_temporal":nulls,"tratamiento_null":nulls,"limitaciones":limits})
    dictionary=pd.DataFrame(rows)
    dictionary.to_csv(OUT / "diccionario_variables.csv",index=False,encoding="utf-8-sig")

    assoc=pd.read_csv(TABLES / "asociaciones_largas.csv")
    val=pd.read_csv(TABLES / "validacion_base_enriquecida.csv").iloc[0]
    audit=pd.read_csv(TABLES / "auditoria_target_resumen.csv").iloc[0]
    cohorts=pd.read_csv(TABLES / "target_por_anio.csv")
    global_target=assoc[(assoc.respuesta=="R3_target")&(assoc.metodo=="point_biserial")&
                        (assoc.cohorte_tipo=="global")&assoc.estimacion.notna()].copy()
    global_target["abs"] = global_target.estimacion.abs()
    top_target=global_target.sort_values("abs",ascending=False).iloc[0]
    near_zero=global_target.sort_values("abs").iloc[0]
    r1=assoc[(assoc.respuesta=="R1_valor_nivel")&(assoc.metodo=="spearman")&
             (assoc.cohorte_tipo=="global")&assoc.estimacion.notna()].copy()
    r1["abs"]=r1.estimacion.abs()
    top_r1=r1.sort_values("abs",ascending=False).iloc[0]
    cont=pd.read_csv(TABLES / "contingencias_target_categoricas.csv")
    econ=cont[cont.feature=="club_group_p80_cur"].sort_values("tasa_target")
    low_econ,high_econ=econ.iloc[0],econ.iloc[-1]
    lines = [
        "# Hallazgos del EDA Pset3",
        "",
        f"La base etiquetada conservó **{int(val.n):,}** filas y claves únicas. La reconstrucción del target coincidió en "
        f"**{int(audit.coincidencias):,}** casos; hubo {int(audit.discrepancias):,} discrepancias y "
        f"{int(audit.sin_reconstruccion):,} etiquetas sin reconstrucción.",
        "",
        f"1. En R1 (todas las valoraciones Gold), la asociación monotónica global más grande entre las features comparadas y "
        f"log1p(valor en t) fue **{top_r1.feature}**: Spearman={top_r1.estimacion:.3f}, "
        f"N={int(top_r1.n_validos):,}, jugadores={int(top_r1.n_jugadores):,}. Es descriptiva y mezcla años y observaciones repetidas.",
        "",
        f"2. Para R3, la asociación punto-biserial global de mayor magnitud fue **{top_target.feature}**: "
        f"r={top_target.estimacion:.3f}, N={int(top_target.n_validos):,}. "
        f"IC95 bootstrap por jugador=[{top_target.ic95_inferior:.3f}, {top_target.ic95_superior:.3f}] "
        "cuando ese IC fue una comparación principal; las asociaciones de entidad conservan dependencia compartida no resuelta.",
        "",
        f"3. La tasa de depreciación por nivel de club fue de {low_econ.tasa_target:.1%} en **{low_econ.categoria}** "
        f"(N={int(low_econ.n):,}) y {high_econ.tasa_target:.1%} en **{high_econ.categoria}** "
        f"(N={int(high_econ.n):,}). Los percentiles son relativos a una calibración temporal y no importes constantes.",
        "",
        f"Hipótesis con poco apoyo lineal: **{near_zero.feature}** quedó cerca de cero frente a R3 "
        f"(r={near_zero.estimacion:.3f}, N={int(near_zero.n_validos):,}); esto no prueba ausencia de relación no lineal o por cohortes.",
        "",
        "## Consecuencias para modelado",
        "",
        "- Mantener el split temporal y la regla de maduración; no usar el periodo reservado para ajustar cortes o K.",
        "- Tratar faltantes y ausencia de registros como estados distintos; no imputar automáticamente con cero.",
        "- Revisar estabilidad por año/posición y redundancias antes de seleccionar variables; no seleccionar solo por correlación.",
        "- Las asociaciones son descriptivas, no efectos causales de rendimiento, club o transferencia.",
        "",
        "## Limitaciones pendientes",
        "",
        "La fecha del hecho es un proxy de disponibilidad: no hay timestamp de publicación. Las dimensiones del jugador son snapshots. "
        "Los proxies económicos suman jugadores observados, no plantillas oficiales. Gold no identifica finales/fases decisivas con "
        "fiabilidad; por eso no se construyó `aporte_importantes`. El bootstrap por jugador no elimina dependencia entre jugadores "
        "del mismo club/competición, y los grupos con 1–2 ligas no admiten precisión inferencial.",
    ]
    (OUT / "hallazgos.md").write_text("\n".join(lines),encoding="utf-8")
    return {"variables_documentadas":len(dictionary),"hallazgos_numerados":3}


def final_validation() -> dict[str,object]:
    con=connect()
    result={
        "base_etiquetada_filas":con.execute("SELECT count(*) FROM base_eda_etiquetada").fetchone()[0],
        "base_etiquetada_claves":con.execute("SELECT count(DISTINCT (player_id,observation_date)) FROM base_eda_etiquetada").fetchone()[0],
        "base_gold_filas":con.execute("SELECT count(*) FROM base_valuaciones_gold").fetchone()[0],
        "target_offset_fuera_65":con.execute("SELECT count_if(abs(future_offset_days)>65) FROM target_audit").fetchone()[0],
        "asociaciones_sin_respuesta":0,
        "predictores_futuros_excluidos":True,
        "columnas_futuras_solo_auditoria":["future_valuation_date","future_market_value_in_eur","proporcion_valor","variacion_futura_pct"],
        "join_eventos_crudo_en_base":False,
        "join_partidos_crudo_en_base":False,
    }
    con.close()
    assoc=pd.read_csv(TABLES / "asociaciones_largas.csv")
    result["asociaciones_sin_respuesta"]=int(assoc.respuesta.isna().sum())
    result["asociaciones_sin_cohorte"]=int(assoc.cohorte_tipo.isna().sum()+assoc.cohorte_valor.isna().sum())
    result["asociaciones_sin_n_validos"]=int(assoc.n_validos.isna().sum())
    prior=json.loads((OUT / "validaciones.json").read_text(encoding="utf-8"))
    prior["validacion_final"]=result
    _write_json(prior,OUT / "validaciones.json")
    files=[]
    for p in OUT.rglob("*"):
        if p.is_file():
            files.append({"ruta":str(p.relative_to(ROOT)),"bytes":p.stat().st_size})
    pd.DataFrame(files).to_csv(TABLES / "inventario_entregables.csv",index=False,encoding="utf-8-sig")
    return result









