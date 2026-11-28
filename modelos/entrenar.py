"""Entrena y compara cuatro modelos de depreciación a doce meses."""

from __future__ import annotations

import os

# Evita que BLAS compita con los hilos de CatBoost y DuckDB en máquinas locales.
for variable in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(variable, '1')

import copy
import json
import platform
from pathlib import Path

import catboost
import duckdb
import joblib
import matplotlib
import numpy as np
import pandas as pd
import sklearn
from catboost import CatBoostClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, brier_score_loss, confusion_matrix,
    f1_score, log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

matplotlib.use('Agg')
import matplotlib.pyplot as plt


OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
EDA = ROOT / 'output' / 'eda'
CONFIG = json.loads((EDA / 'config_eda.json').read_text(encoding='utf-8'))
SEED = int(CONFIG['seed'])
TRAIN_CUTOFF = pd.Timestamp('2019-01-01')
TEST_CUTOFF = pd.Timestamp(CONFIG['evaluation_start'])
TARGET = 'target_depreciacion_40'
TOLERANCE = int(CONFIG['future_tolerance_days'])
BOOTSTRAP_REPS = 120

FEATURES = {
    'age_completed': 'Edad cumplida en t, calculada con fecha de nacimiento de dimensión.',
    'log_market_value': 'Logaritmo del valor de mercado conocido en t, con log1p.',
    'log_market_value_lag12m': 'log1p del último valor conocido hasta t menos doce meses.',
    'log_valuation_change_12m': 'Logaritmo de valor en t dividido por la valoración histórica positiva.',
    'history_py_asof_age_days': 'Días entre la valoración histórica y t menos doce meses.',
    'n_matches_cur': 'Partidos observados en [t menos 12 meses, t).',
    'n_matches_prev': 'Partidos observados en [t menos 24 meses, t menos 12 meses).',
    'minutes_total_cur': 'Minutos completos de los partidos observados en la ventana reciente.',
    'minutes_total_delta': 'Diferencia de minutos entre ventanas completas observadas.',
    'days_since_last_match': 'Días desde el último partido estrictamente anterior a t.',
    'goals_per90_cur': 'Goles por 90 minutos en la ventana reciente.',
    'assists_per90_cur': 'Asistencias por 90 minutos en la ventana reciente.',
    'win_rate_cur': 'Victorias por partido observado en la ventana reciente.',
    'starter_rate_cur': 'Titularidades por partido observado en la ventana reciente.',
    'yellow_cards_total_cur': 'Amarillas en la ventana reciente con cobertura completa.',
    'red_cards_total_cur': 'Rojas en la ventana reciente con cobertura completa.',
    'n_transfers_cur': 'Transferencias observadas en [t menos 12 meses, t).',
    'n_transfers_prev': 'Transferencias observadas en [t menos 24 meses, t menos 12 meses).',
    'days_since_last_transfer': 'Días desde la última transferencia estrictamente anterior a t.',
    'club_log_ex_player_cur': 'log1p del proxy de club del corte mensual anterior, con la contribución propia descontada.',
    'competition_log_ex_player_cur': 'log1p del proxy de competición del corte mensual anterior, con la contribución propia descontada.',
    'club_log_ex_player_change': 'Cambio del logaritmo del proxy de club, de t menos doce meses a t.',
    'club_changed_asof': 'Cambio de club entre t y la valoración histórica al corte.',
    'competition_changed_asof': 'Cambio de competición entre t y la valoración histórica al corte.',
}

FEATURE_EXPRESSIONS = {
    'log_market_value_lag12m': 'CASE WHEN e.history_py_asof_value>0 THEN ln(1+e.history_py_asof_value) END',
    'log_valuation_change_12m': 'CASE WHEN e.history_py_asof_value>0 THEN ln(e.market_value_in_eur/e.history_py_asof_value) END',
}

NAMES = {
    'red_neuronal': 'Red neuronal sigmoide 8 × 10',
    'arbol_decision': 'Árbol de decisión',
    'regresion_logistica': 'Regresión logística',
    'catboost': 'CatBoostClassifier',
    'baseline': 'Referencia constante de entrenamiento',
}


def write_json(name: str, value: dict) -> None:
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def save_table(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT / name, index=False, encoding='utf-8-sig')


def source(name: str) -> str:
    path = EDA / 'intermedios' / (name + '.parquet')
    if not path.is_file():
        raise FileNotFoundError(f'Ejecuta EDA.ipynb para obtener {path.relative_to(ROOT)}')
    escaped = path.as_posix().replace("'", "''")
    return f"read_parquet('{escaped}')"


def load_panel() -> tuple[pd.DataFrame, pd.Timestamp, dict]:
    enriched = source('base_eda_etiquetada')
    labels = source('auditoria_target')
    contributions = source('int_latest_player_valuation_asof')
    gold = source('base_valuaciones_gold')
    columns = ', '.join(f'{FEATURE_EXPRESSIONS.get(name, "e." + name)} AS {name}' for name in FEATURES)
    with duckdb.connect(config={'threads': 4}) as db:
        db.execute(f'''
            CREATE TEMP VIEW panel AS
            SELECT e.player_id, e.observation_date::DATE AS observation_date,
                e.{TARGET} AS {TARGET}, a.target_csv, a.target_rebuilt, a.future_valuation_date::DATE AS future_date,
                a.target_date::DATE AS target_date, a.target_date::DATE+{TOLERANCE} AS label_ready_at,
                a.proporcion_valor, e.market_value_in_eur, e.history_py_asof_date,
                e.last_match_date_cur, e.last_match_date_prev, e.last_match_date_asof,
                e.last_transfer_date_cur, e.last_transfer_date_asof, e.cutoff_cur, e.cutoff_py,
                {columns}
            FROM {enriched} e LEFT JOIN {labels} a USING(player_id, observation_date)
        ''')
        violations = db.execute(f'''
            SELECT
                count(*)-count(DISTINCT (player_id, observation_date)) AS claves_duplicadas,
                count_if(player_id IS NULL OR observation_date IS NULL OR future_date IS NULL OR target_date IS NULL
                         OR proporcion_valor IS NULL OR {TARGET} IS NULL OR {TARGET} NOT IN (0, 1)
                         OR {TARGET} IS DISTINCT FROM target_csv OR target_csv IS DISTINCT FROM target_rebuilt
                         OR {TARGET} IS DISTINCT FROM (proporcion_valor<=0.60)::INT) AS etiquetas_invalidas,
                count_if(future_date<=observation_date OR abs(date_diff('day', target_date,future_date))>{TOLERANCE}
                         OR target_date<>(observation_date+INTERVAL 12 MONTH)::DATE) AS horizontes_invalidos,
                count_if(market_value_in_eur IS NULL OR market_value_in_eur<=0) AS valores_base_invalidos,
                count_if(history_py_asof_date > observation_date-INTERVAL 12 MONTH
                         OR (log_market_value_lag12m IS NOT NULL AND history_py_asof_date IS NULL)) AS historial_fuera_de_corte,
                count_if(last_match_date_cur>=observation_date OR last_match_date_cur<observation_date-INTERVAL 12 MONTH
                         OR last_match_date_prev>=observation_date-INTERVAL 12 MONTH
                         OR last_match_date_prev<observation_date-INTERVAL 24 MONTH
                         OR last_match_date_asof>=observation_date
                         OR (n_matches_cur>0 AND last_match_date_cur IS NULL)
                         OR (n_matches_prev>0 AND last_match_date_prev IS NULL)) AS partidos_fuera_de_corte,
                count_if(last_transfer_date_asof>=observation_date OR last_transfer_date_cur>=observation_date
                         OR last_transfer_date_cur<observation_date-INTERVAL 12 MONTH
                         OR (n_transfers_cur>0 AND last_transfer_date_cur IS NULL)) AS transferencias_fuera_de_corte,
                count_if(cutoff_cur IS DISTINCT FROM date_trunc('month', observation_date)::DATE
                         OR cutoff_py IS DISTINCT FROM date_trunc('month', observation_date-INTERVAL 12 MONTH)::DATE)
                    AS snapshots_fuera_de_corte
            FROM panel
        ''').df().iloc[0].to_dict()
        violations['contribuciones_proxy_fuera_de_corte'] = db.execute(f'''
            SELECT count_if(contribution_date IS NULL OR cutoff_date IS NULL OR contribution_date>=cutoff_date
                OR date_diff('day', contribution_date, cutoff_date)>{int(CONFIG['proxy_max_age_days'])})
            FROM {contributions}
        ''').fetchone()[0]
        violations['valor_en_t_difiere_gold'] = db.execute(f'''
            SELECT count_if(p.market_value_in_eur IS DISTINCT FROM g.market_value_in_eur
                    OR p.log_market_value IS NULL OR abs(p.log_market_value-ln(1+g.market_value_in_eur))>1e-10)
            FROM panel p LEFT JOIN {gold} g USING(player_id, observation_date)
        ''').fetchone()[0]
        violations = {name: int(n) for name, n in violations.items()}
        if any(violations.values()):
            raise ValueError(f'La auditoría temporal falló: {violations}')
        end = pd.Timestamp(db.execute(f'SELECT max(observation_date) FROM {gold}').fetchone()[0])
        df = db.execute(f'''
            SELECT player_id, observation_date, future_date, label_ready_at, {TARGET}, {', '.join(FEATURES)}
            FROM panel ORDER BY observation_date, player_id
        ''').df()
    df[list(FEATURES)] = df[list(FEATURES)].astype('float64').replace([np.inf, -np.inf], np.nan)
    df[TARGET] = df[TARGET].astype('int8')
    return df, end, violations


def partition(df: pd.DataFrame, gold_end: pd.Timestamp) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    at = df.observation_date
    ready = df.label_ready_at
    train = at < TRAIN_CUTOFF
    val = (at >= TRAIN_CUTOFF) & (at < TEST_CUTOFF)
    test = at >= TEST_CUTOFF
    subsets = {
        'entrenamiento': df.loc[train & (ready < TRAIN_CUTOFF)],
        'purga_entrenamiento': df.loc[train & (ready >= TRAIN_CUTOFF)],
        'validacion': df.loc[val & (ready < TEST_CUTOFF)],
        'purga_validacion': df.loc[val & (ready >= TEST_CUTOFF)],
        'prueba': df.loc[test & (ready <= gold_end)],
        'prueba_seguimiento_incompleto': df.loc[test & (ready > gold_end)],
    }
    if sum(map(len, subsets.values())) != len(df):
        raise ValueError('Las particiones temporales deben cubrir el panel una sola vez.')
    for name, limit in [('entrenamiento', TRAIN_CUTOFF), ('validacion', TEST_CUTOFF)]:
        sample = subsets[name]
        if not sample.label_ready_at.lt(limit).all() or not sample.future_date.lt(limit).all():
            raise ValueError(f'Etiquetas inmaduras en {name}.')
    for split in ['entrenamiento', 'validacion', 'prueba']:
        if subsets[split][TARGET].nunique() != 2:
            raise ValueError(f'Faltan clases en {split}.')
    summary = pd.DataFrame([{
        'particion': k, 'filas': len(v), 'jugadores': v.player_id.nunique(),
        'positivos': int(v[TARGET].sum()), 'prevalencia': v[TARGET].mean(),
        'primera_observacion': v.observation_date.min(), 'ultima_observacion': v.observation_date.max(),
        'max_fecha_valoracion_futura': v.future_date.max(), 'max_fecha_cierre_etiqueta': v.label_ready_at.max(),
    } for k, v in subsets.items()])
    return subsets, summary


def preprocessor(scale: bool) -> Pipeline:
    steps = [('imputar', SimpleImputer(strategy='median', add_indicator=True, keep_empty_features=True))]
    if scale:
        steps.append(('escalar', StandardScaler()))
    return Pipeline(steps)


def select_model(options, x_train, y_train, x_val, y_val, name, history):
    best_score = -np.inf
    best = None
    for model, parameters in options:
        if name == 'catboost':
            model.fit(x_train, y_train, eval_set=(x_val, y_val), early_stopping_rounds=40, verbose=False)
            parameters = {**parameters, 'arboles_elegidos': int(model.tree_count_)}
        else:
            model.fit(x_train, y_train)
        score = average_precision_score(y_val, model.predict_proba(x_val)[:, 1])
        history.append({'modelo': name, **parameters, 'av_precision_validacion': score})
        print(f'  {name} {parameters} AP={score:.5f}', flush=True)
        if score > best_score:
            best_score, best = score, (model, parameters)
    return best


def train_first_sigmoid_epoch(model: MLPClassifier, x: np.ndarray, y: np.ndarray) -> None:
    """Centra las preactivaciones y conserva el gradiente inicial de una pila sigmoide."""
    rng = np.random.default_rng(SEED)
    prior = y.mean()
    layer = 0

    def initial_weights(width_in, width_out, dtype):
        nonlocal layer
        raw = rng.normal(size=(max(width_in, width_out), min(width_in, width_out)))
        orthogonal, _ = np.linalg.qr(raw)
        coefficients = orthogonal if width_in >= width_out else orthogonal.T
        if layer == 0:
            # Las entradas ya están centradas por StandardScaler.
            coefficients = 1.5 * coefficients
            intercept = np.zeros(width_out)
        elif layer < len(model.hidden_layer_sizes):
            # La derivada máxima de la sigmoide es 1/4 y su centro está en 0,5.
            coefficients = 4 * coefficients
            intercept = -.5 * coefficients.sum(axis=0)
        else:
            intercept = np.log(prior / (1-prior)) - .5 * coefficients.sum(axis=0)
        layer += 1
        return coefficients.astype(dtype), intercept.astype(dtype)

    # Enganche limitado a la inicialización de scikit-learn. El estado guardado usa MLPClassifier estándar.
    model._init_coef = initial_weights
    try:
        model.partial_fit(x, y, classes=np.array([0, 1]))
    finally:
        del model._init_coef


def select_neural_net(x_train, y_train, x_val, y_val, history):
    best_score = -np.inf
    best = None
    for learning_rate in (.0025, .0075):
        model = MLPClassifier(hidden_layer_sizes=(10,) * 8, activation='logistic', solver='adam',
                              alpha=.001, learning_rate_init=learning_rate, batch_size=512,
                              max_iter=1, early_stopping=False, random_state=SEED, shuffle=True)
        rate_best = -np.inf
        rate_epoch = 0
        for epoch in range(1, 46):
            if epoch == 1:
                train_first_sigmoid_epoch(model, x_train, y_train)
            else:
                model.partial_fit(x_train, y_train)
            score = average_precision_score(y_val, model.predict_proba(x_val)[:, 1])
            history.append({'modelo': 'red_neuronal', 'learning_rate': learning_rate, 'epoca': epoch,
                            'av_precision_validacion': score, 'perdida_entrenamiento': model.loss_})
            if score > best_score:
                best_score = score
                best = (copy.deepcopy(model), {'epoca': epoch, 'learning_rate': learning_rate,
                                               'capas_ocultas': list(model.hidden_layer_sizes), 'activacion': 'sigmoide',
                                               'inicializacion': 'ortogonal centrada'})
            if score > rate_best + 1e-5:
                rate_best, rate_epoch = score, epoch
            if epoch >= 18 and epoch - rate_epoch >= 8:
                break
        print(f'  red_neuronal lr={learning_rate} épocas={epoch} mejor AP={rate_best:.5f}', flush=True)
    return best


def fit_candidates(train: pd.DataFrame, val: pd.DataFrame) -> tuple[dict, pd.DataFrame]:
    x0, y0 = train[list(FEATURES)], train[TARGET].to_numpy()
    x1, y1 = val[list(FEATURES)], val[TARGET].to_numpy()
    linear = preprocessor(scale=True).fit(x0)
    trees = preprocessor(scale=False).fit(x0)
    lin0, lin1 = linear.transform(x0), linear.transform(x1)
    tree0, tree1 = trees.transform(x0), trees.transform(x1)
    history = []
    result = {}
    print('Ajustando regresión logística', flush=True)
    logits = [(LogisticRegression(C=c, max_iter=500, random_state=SEED), {'C': c}) for c in (.1, 1, 10)]
    model, params = select_model(logits, lin0, y0, lin1, y1, 'regresion_logistica', history)
    result['regresion_logistica'] = (Pipeline([('preprocesar', linear), ('clasificador', model)]), params)
    print('Ajustando el árbol de decisión', flush=True)
    options = [(DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=SEED),
                {'max_depth': depth, 'min_samples_leaf': leaf})
               for depth in (4, 8, 12) for leaf in (100, 300)]
    model, params = select_model(options, tree0, y0, tree1, y1, 'arbol_decision', history)
    result['arbol_decision'] = (Pipeline([('preprocesar', trees), ('clasificador', model)]), params)
    print('Ajustando CatBoostClassifier', flush=True)
    options = [(CatBoostClassifier(iterations=450, depth=depth, learning_rate=.07, loss_function='Logloss',
                                   eval_metric='Logloss', random_seed=SEED, thread_count=4, has_time=True,
                                   allow_writing_files=False, use_best_model=True),
                {'depth': depth, 'learning_rate': .07, 'max_iter': 450}) for depth in (5, 7)]
    model, params = select_model(options, tree0, y0, tree1, y1, 'catboost', history)
    result['catboost'] = (Pipeline([('preprocesar', trees), ('clasificador', model)]), params)
    print('Ajustando la red sigmoide de ocho capas', flush=True)
    model, params = select_neural_net(lin0, y0, lin1, y1, history)
    result['red_neuronal'] = (Pipeline([('preprocesar', linear), ('clasificador', model)]), params)
    assert result['red_neuronal'][0].named_steps['clasificador'].n_layers_ == 10
    print(f"  red elegida {params}", flush=True)
    return result, pd.DataFrame(history)


def threshold_from_validation(y: np.ndarray, p: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, p)
    denominator = precision[:-1] + recall[:-1]
    score = np.divide(2 * precision[:-1] * recall[:-1], denominator,
                      out=np.zeros_like(denominator), where=denominator > 0)
    return float(thresholds[np.argmax(score)])


def metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    pred = (p >= threshold).astype('int8')
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'average_precision': average_precision_score(y, p), 'roc_auc': roc_auc_score(y, p),
        'log_loss': log_loss(y, p, labels=[0, 1]), 'brier': brier_score_loss(y, p),
        'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred),
        'f1': f1_score(y, pred), 'balanced_accuracy': balanced_accuracy_score(y, pred),
        'umbral': threshold, 'vp': int(tp), 'fp': int(fp), 'vn': int(tn), 'fn': int(fn),
    }


def bootstrap_average_precision(y: np.ndarray, player_ids: np.ndarray,
                                predictions: dict[str, np.ndarray]) -> np.ndarray:
    _, group = np.unique(player_ids, return_inverse=True)
    n_group = group.max() + 1
    scores = np.empty((BOOTSTRAP_REPS, len(predictions)))
    ordered = []
    for pred in predictions.values():
        row = np.argsort(-pred, kind='stable')
        ends = np.r_[np.flatnonzero(pred[row][:-1] != pred[row][1:]), len(row) - 1]
        ordered.append((group[row], y[row], ends))
    rng = np.random.default_rng(SEED)
    for b in range(BOOTSTRAP_REPS):
        counts = np.bincount(rng.integers(n_group, size=n_group), minlength=n_group)
        for j, (group_order, class_order, ends) in enumerate(ordered):
            weights = counts[group_order]
            total = np.cumsum(weights)[ends]
            tp = np.cumsum(weights * class_order)[ends]
            precision = np.divide(tp, total, out=np.zeros_like(tp, dtype=float), where=total > 0)
            scores[b, j] = (np.diff(tp, prepend=0) * precision).sum() / tp[-1]
    return scores


def evaluate(models: dict, parts: dict[str, pd.DataFrame]) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train, val, test, extra = (parts[name] for name in (
        'entrenamiento', 'validacion', 'prueba', 'prueba_seguimiento_incompleto'))
    # Se congela la selección, el umbral de decisión y la referencia antes de predecir prueba.
    thresholds = {}
    probabilities = {'validacion': {}, 'prueba': {}, 'prueba_eda_completa': {}}
    for name, (model, _) in models.items():
        pred = model.predict_proba(val[list(FEATURES)])[:, 1]
        if not np.isfinite(pred).all() or np.ptp(pred) <= 1e-6:
            raise ValueError(f'Probabilidades inválidas o constantes en validación de {name}.')
        probabilities['validacion'][name] = pred
        thresholds[name] = threshold_from_validation(val[TARGET].to_numpy(), pred)
    prior = float(train[TARGET].mean())
    for name, (model, _) in models.items():
        pred = model.predict_proba(test[list(FEATURES)])[:, 1]
        tail = model.predict_proba(extra[list(FEATURES)])[:, 1] if len(extra) else np.array([])
        if not (np.isfinite(pred).all() and np.all((pred >= 0) & (pred <= 1)) and np.ptp(pred) > 1e-6):
            raise ValueError(f'Probabilidades inválidas o constantes de {name}.')
        probabilities['prueba'][name] = pred
        probabilities['prueba_eda_completa'][name] = np.r_[pred, tail]
    validation_winner = max(models, key=lambda n: average_precision_score(val[TARGET], probabilities['validacion'][n]))
    scopes = {'validacion': val, 'prueba': test, 'prueba_eda_completa': pd.concat([test, extra])}
    rows, annual_rows = [], []
    for subset, frame in scopes.items():
        y = frame[TARGET].to_numpy()
        for name, p in probabilities[subset].items():
            rows.append({'muestra': subset, 'modelo': name, 'n': len(y), 'positivos': int(y.sum()),
                         'prevalencia': y.mean(), **metrics(y, p, thresholds[name])})
        rows.append({'muestra': subset, 'modelo': 'baseline', 'n': len(y), 'positivos': int(y.sum()),
                     'prevalencia': y.mean(), **metrics(y, np.full(y.shape, prior), .5)})
    for year in sorted(test.observation_date.dt.year.unique()):
        idx = test.observation_date.dt.year.to_numpy() == year
        y = test[TARGET].to_numpy()[idx]
        if len(np.unique(y)) < 2:
            continue
        for name, p in probabilities['prueba'].items():
            annual_rows.append({'anio': int(year), 'modelo': name, 'n': len(y), 'positivos': int(y.sum()),
                                'prevalencia': y.mean(), **metrics(y, p[idx], thresholds[name])})
    comparison = pd.DataFrame(rows)
    preds = probabilities['prueba']
    boot = bootstrap_average_precision(test[TARGET].to_numpy(), test.player_id.to_numpy(), preds)
    winner_index = list(preds).index(validation_winner)
    for i, name in enumerate(preds):
        idx = (comparison.muestra == 'prueba') & (comparison.modelo == name)
        comparison.loc[idx, ['ap_ic95_inf', 'ap_ic95_sup']] = np.quantile(boot[:, i], [.025, .975])
        if name != validation_winner:
            comparison.loc[idx, ['diferencia_ap_ic95_inf', 'diferencia_ap_ic95_sup']] = np.quantile(
                boot[:, i] - boot[:, winner_index], [.025, .975])
    predictions = scopes['prueba_eda_completa'][['player_id', 'observation_date', 'future_date', 'label_ready_at', TARGET]].copy()
    predictions['ventana_completa'] = predictions.index.isin(test.index)
    for name, p in probabilities['prueba_eda_completa'].items():
        predictions[f'prob_{name}'] = p
        predictions[f'decision_{name}'] = (p >= thresholds[name]).astype('int8')
    return ({'umbrales': thresholds, 'ganador_en_validacion': validation_winner,
             'prevalencia_entrenamiento': prior, 'probabilidades_prueba': preds},
            comparison, pd.DataFrame(annual_rows), predictions)


def plot_evaluation(y: np.ndarray, probabilities: dict[str, np.ndarray]) -> None:
    fig, (ax_pr, ax_cal) = plt.subplots(1, 2, figsize=(12, 5), layout='constrained')
    ax_pr.axhline(y.mean(), ls='--', color='gray', label=f'Prevalencia {y.mean():.1%}')
    ax_cal.plot([0, 1], [0, 1], '--', color='gray', label='Calibración ideal')
    for name, p in probabilities.items():
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.step(rec, prec, where='post', linewidth=1.6, label=NAMES[name])
        band = pd.qcut(p, 10, duplicates='drop')
        calibration = pd.DataFrame({'p': p, 'y': y, 'banda': band}).groupby('banda', observed=True).mean()
        ax_cal.plot(calibration.p, calibration.y, marker='o', markersize=4, label=NAMES[name])
    ax_pr.set(xlabel='Exhaustividad', ylabel='Precisión', title='Curvas precisión–exhaustividad · prueba temporal')
    ax_cal.set(xlabel='Probabilidad media predicha', ylabel='Frecuencia observada',
               title='Calibración por bandas de probabilidad')
    ax_pr.legend(loc='best', fontsize=8)
    ax_cal.legend(loc='best', fontsize=8)
    for ax in (ax_pr, ax_cal):
        ax.grid(alpha=.18)
    fig.savefig(OUT / 'comparacion.png', dpi=155, bbox_inches='tight')
    plt.close(fig)


def write_report(comparison: pd.DataFrame, splits: pd.DataFrame, chosen: dict,
                 models: dict, annual: pd.DataFrame, gold_end: pd.Timestamp) -> None:
    validation_winner = chosen['ganador_en_validacion']
    test = comparison.query("muestra == 'prueba'").sort_values('average_precision', ascending=False)
    best = test[test.modelo != 'baseline'].iloc[0]
    second = test[test.modelo != 'baseline'].iloc[1]
    baseline = test[test.modelo == 'baseline'].iloc[0]
    lookup = splits.set_index('particion')
    size = lambda n: f'{n:,}'.replace(',', '.')
    format_ap = lambda x: f'{x:.4f}'
    rows = [
        '# Comparación de modelos de depreciación', '',
        f'**{NAMES[best.modelo]}** obtuvo el mayor Average Precision en la prueba con seguimiento completo '
        f'({best.average_precision:.4f}), frente a {second.average_precision:.4f} de '
        f'{NAMES[second.modelo]} y {baseline.average_precision:.4f} de la referencia constante. '
        f'El modelo seleccionado por rendimiento en validación fue **{NAMES[validation_winner]}**.', '',
        '## Objetivo y separación temporal', '',
        'Se predice `TARGET_DEPRECIACION_40` del EDA original, una caída de al menos 40 % para la '
        'valoración posterior más cercana al aniversario de doce meses, dentro de ±65 días. '
        'Se usan únicamente filas con etiqueta conocida y la unidad es jugador × fecha de valoración.', '',
        f'- **Entrenamiento.** {size(lookup.loc["entrenamiento", "filas"])} observaciones con etiqueta cerrada antes '
        f'del {TRAIN_CUTOFF.date()}. Se purgaron {size(lookup.loc["purga_entrenamiento", "filas"])} filas por maduración.',
        f'- **Validación.** {size(lookup.loc["validacion", "filas"])} observaciones desde el {TRAIN_CUTOFF.date()} con '
        f'etiqueta cerrada antes del {TEST_CUTOFF.date()}. Se purgaron '
        f'{size(lookup.loc["purga_validacion", "filas"])} filas por maduración.',
        f'- **Prueba principal.** {size(baseline.n)} observaciones desde el {TEST_CUTOFF.date()}, con '
        f'{size(baseline.positivos)} positivos ({baseline.prevalencia:.2%}). El seguimiento alcanza el '
        f'{gold_end.date()}. Las {size(lookup.loc["prueba_seguimiento_incompleto", "filas"])} filas de la cola con '
        'ventana aún abierta se incluyen solo en la sensibilidad `prueba_eda_completa` de la tabla de métricas.', '',
        'La fecha de cierre de etiqueta es `t + 12 meses calendario + 65 días`. Esta regla permite que aparezca una '
        'valoración más cercana a la fecha objetivo durante toda la ventana. La división y las auditorías '
        'comprueban explícitamente el cierre y la fecha futura seleccionada. Las fechas, IDs, valor futuro, '
        'proporción futura, objetivo y marcas de partición se reservaron como metadatos de control o respuesta.', '',
        '## Variables y ajuste', '',
        f'Los cuatro modelos usan las mismas {len(FEATURES)} variables de entrada. Incluyen edad, valor en la fecha '
        'actual, historial disponible al corte, minutos y tasas de partidos, transferencias pasadas y proxies '
        'económicos mensuales que excluyen la contribución del jugador. Partidos y transferencias usan hechos '
        'estrictamente anteriores a la fecha de valoración. Los proxies usan contribuciones estrictamente '
        'anteriores al primer día del mes. Se excluyeron atributos de plantilla que solo existen como '
        'instantáneas actuales, identificadores y categorías económicas recalibradas.', '',
        'La imputación por mediana, los indicadores de ausencia y el escalado de la red y la regresión '
        'se ajustaron exclusivamente en entrenamiento. La validación cronológica eligió hiperparámetros '
        'por Average Precision y umbrales que maximizaban F1. Para CatBoost, LogLoss en validación fijó '
        'la parada de las iteraciones de cada candidato. La etapa de prueba se ejecutó con los modelos y '
        'umbrales seleccionados, conservando el ajuste original sobre entrenamiento.', '',
        '| Modelo | Configuración elegida |', '|---|---|',
    ]
    for name, (_, params) in models.items():
        config = ', '.join(f'{key}={val}' for key, val in params.items())
        rows.append(f'| {NAMES[name]} | {config} |')
    rows.extend(['', '## Rendimiento en la prueba temporal', '',
                 '| Modelo | AP (IC 95 %) | ROC-AUC | F1 | Precisión | Exhaustividad | Brier | Umbral |',
                 '|---|---:|---:|---:|---:|---:|---:|---:|'])
    for row in test.itertuples():
        interval = '' if pd.isna(row.ap_ic95_inf) else f' [{row.ap_ic95_inf:.4f}, {row.ap_ic95_sup:.4f}]'
        numbers = ' | '.join(f'{num:.4f}' for num in (
            row.roc_auc, row.f1, row.precision, row.recall, row.brier, row.umbral))
        rows.append(f'| {NAMES[row.modelo]} | {format_ap(row.average_precision)}{interval} | {numbers} |')
    rows.extend(['', 'Average Precision resume la curva precisión–exhaustividad y es la métrica principal '
                 'por la baja prevalencia. La referencia asigna a todas las filas la prevalencia de entrenamiento '
                 'y usa 0,5 como umbral. El intervalo de AP remuestrea jugadores completos '
                 f'({BOOTSTRAP_REPS} réplicas con los modelos fijos). La tabla de métricas incluye diferencias '
                 'pareadas de AP respecto al modelo elegido en validación, LogLoss y la matriz de confusión.',
                 '', '![Curvas de precisión–exhaustividad y calibración](comparacion.png)', '', '## Lectura y alcance', ''])
    annual_best = annual[annual.modelo == best.modelo].sort_values('average_precision')
    if not annual_best.empty:
        low, high = annual_best.iloc[0], annual_best.iloc[-1]
        rows.append(f'- {NAMES[best.modelo]} registró AP de {low.average_precision:.4f} en {int(low.anio)} '
                    f'({size(low.n)} filas) y de {high.average_precision:.4f} en {int(high.anio)} '
                    f'({size(high.n)} filas), los extremos registrados por año de prueba. El último año '
                    'contiene solo las fechas con ventana de seguimiento completa.')
    rows.extend([
        '- Se permiten jugadores repetidos en periodos distintos para representar predicción en fechas futuras '
        'de la misma población. El remuestreo por jugador capta esa dependencia dentro de prueba. '
        'La generalización a jugadores completamente nuevos y la dependencia entre jugadores del mismo club quedan abiertas.',
        '- El EDA original ya describía parte del periodo de prueba. Esta comparación es retrospectiva y '
        'se separa cronológicamente durante el ajuste. Las fuentes registran fechas de los hechos y pueden '
        'contener correcciones o cargas tardías. Una validación prospectiva requeriría fechas de disponibilidad real.',
        '- El rendimiento corresponde a valoraciones con seguimiento elegible según el objetivo. La tabla '
        'de sensibilidad conserva el segmento de evaluación original del EDA para mostrar cuánto cambia al añadir '
        'las valoraciones con candidata observada pero ventana aún abierta.',
        '', '## Archivos y reproducción', '',
        'Las cuatro canalizaciones `.joblib` reciben un `DataFrame` con las columnas de `variables.csv` '
        'y devuelven probabilidades con `predict_proba(X)[:, 1]`. Los umbrales están en `configuracion.json`. '
        'El archivo CatBoost nativo `.cbm` se acompaña de la canalización serializada que contiene su imputador.', '',
        'Con los intermedios del EDA disponibles, instala `requirements-modelos.txt` y ejecuta '
        '`python modelos/entrenar.py` desde la raíz del proyecto.', '',
        '[Métricas y umbrales](metricas.csv) · [Métricas por año](metricas_por_anio.csv) · '
        '[Particiones](particiones_temporales.csv) · [Auditoría temporal](auditoria_temporal.json) · '
        '[Variables](variables.csv) · [Ajuste en validación](ajuste_validacion.csv) · '
        '[Configuración](configuracion.json) · [Predicciones de prueba](predicciones_prueba.parquet)', '',
    ])
    (OUT / 'reporte_comparacion.md').write_text('\n'.join(rows), encoding='utf-8')


def main() -> None:
    print('Auditando el panel y los cortes temporales', flush=True)
    df, gold_end, violations = load_panel()
    parts, splits = partition(df, gold_end)
    print(splits[['particion', 'filas', 'positivos']].to_string(index=False), flush=True)
    save_table(splits, 'particiones_temporales.csv')
    save_table(pd.DataFrame([{'variable': name, 'definicion': definition,
                              'faltantes_entrenamiento': parts['entrenamiento'][name].isna().mean(),
                              'faltantes_validacion': parts['validacion'][name].isna().mean(),
                              'faltantes_prueba': parts['prueba'][name].isna().mean()}
                             for name, definition in FEATURES.items()]), 'variables.csv')
    write_json('auditoria_temporal.json', {
        'violaciones': violations, 'corte_validacion': str(TRAIN_CUTOFF.date()),
        'corte_prueba': str(TEST_CUTOFF.date()), 'ultima_valoracion_gold': str(gold_end.date()),
        'cierre_etiqueta': f't + 12 meses calendario + {TOLERANCE} días',
        'max_cierre_entrenamiento': str(parts['entrenamiento'].label_ready_at.max().date()),
        'max_cierre_validacion': str(parts['validacion'].label_ready_at.max().date()),
        'max_cierre_prueba': str(parts['prueba'].label_ready_at.max().date()),
    })
    models, tuning = fit_candidates(parts['entrenamiento'], parts['validacion'])
    print('Evaluando modelos congelados sobre la prueba', flush=True)
    chosen, comparison, annual, predictions = evaluate(models, parts)
    save_table(tuning, 'ajuste_validacion.csv')
    save_table(comparison, 'metricas.csv')
    save_table(annual, 'metricas_por_anio.csv')
    predictions.sort_values(['observation_date', 'player_id']).to_parquet(OUT / 'predicciones_prueba.parquet', index=False)
    for name, (pipeline, _) in models.items():
        destination = OUT / f'{name}.joblib'
        joblib.dump(pipeline, destination, compress=3)
        restored = joblib.load(destination)
        sample = parts['prueba'][list(FEATURES)].iloc[:100]
        np.testing.assert_allclose(pipeline.predict_proba(sample), restored.predict_proba(sample))
    models['catboost'][0].named_steps['clasificador'].save_model(str(OUT / 'catboost.cbm'))
    write_json('configuracion.json', {
        'objetivo': TARGET, 'semilla': SEED, 'features': list(FEATURES),
        'ganador_en_validacion': chosen['ganador_en_validacion'], 'umbrales': chosen['umbrales'],
        'modelos': {name: params for name, (_, params) in models.items()},
        'prevalencia_entrenamiento': chosen['prevalencia_entrenamiento'], 'bootstrap_por_jugador': BOOTSTRAP_REPS,
        'versiones': {'python': platform.python_version(), 'scikit-learn': sklearn.__version__,
                      'catboost': catboost.__version__, 'numpy': np.__version__, 'pandas': pd.__version__,
                      'duckdb': duckdb.__version__, 'joblib': joblib.__version__},
    })
    plot_evaluation(parts['prueba'][TARGET].to_numpy(), chosen['probabilidades_prueba'])
    write_report(comparison, splits, chosen, models, annual, gold_end)
    print(comparison.query("muestra == 'prueba'")[['modelo', 'average_precision', 'roc_auc', 'f1', 'brier']]
          .sort_values('average_precision', ascending=False).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
