"""
Módulo de modelado con XGBoost (Fase 4, notebook ``07_modelo_xgb.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco.

Mismo enfoque de dos etapas (estilo Hurdle) que ``modelo_hurdle.py``
(RF), pero con XGBoost y ``scale_pos_weight`` como técnica de manejo
de desbalance en la Etapa 1, en lugar de sub-muestreo de negativos.

Decisión metodológica (2026-09-21): cada algoritmo usa la técnica de
manejo de desbalance recomendada en su literatura. RF (notebook 06)
entrena con una muestra sub-muestreada 10:1 y XGBoost con el 100% de
los datos reponderados en la función de pérdida.
"""

from __future__ import annotations

import numpy as np


def calcular_scale_pos_weight(y_train: np.ndarray) -> float:
    """Calcula la razón negativos/positivos del conjunto de
    entrenamiento completo (sin sub-muestrear), valor que XGBoost
    usa internamente para ponderar el error de la clase minoritaria.
    """
    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    return float(n_neg / n_pos) if n_pos > 0 else 1.0


def entrenar_modelo_ocurrencia_xgb(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42, **parametros_xgb,
):
    """Entrena el XGBClassifier de la Etapa 1 (¿ocurre o no?), con
    ``scale_pos_weight`` calculado automáticamente del propio
    ``y_train``, sin sub-muestreo (a diferencia del RF del notebook 06)."""
    from xgboost import XGBClassifier

    spw = calcular_scale_pos_weight(y_train)
    modelo = XGBClassifier(
        random_state=random_state, scale_pos_weight=spw, n_jobs=-1,
        eval_metric="aucpr", **parametros_xgb,
    )
    modelo.fit(X_train, y_train)
    return modelo


def entrenar_modelo_magnitud_xgb(
    X_train_positivos: np.ndarray, y_train_positivos: np.ndarray,
    random_state: int = 42, **parametros_xgb,
):
    """Entrena el XGBRegressor de la Etapa 2 (¿cuántos, dado que sí
    ocurrió?). Como en RF, se entrena solo con filas ``ocurre=True``;
    ``scale_pos_weight`` no aplica a regresión."""
    from xgboost import XGBRegressor

    modelo = XGBRegressor(random_state=random_state, n_jobs=-1, **parametros_xgb)
    modelo.fit(X_train_positivos, y_train_positivos)
    return modelo


def optimizar_modelo_ocurrencia_xgb(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    n_trials: int = 15, random_state: int = 42,
):
    """Optuna para la Etapa 1 (XGBoost), maximizando PR-AUC en
    validación, con el mismo criterio que RF para comparar ambos
    algoritmos con la misma métrica objetivo."""
    import optuna
    from sklearn.metrics import average_precision_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        parametros = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        modelo = entrenar_modelo_ocurrencia_xgb(X_train, y_train, random_state=random_state, **parametros)
        prob_val = modelo.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, prob_val)

    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    return estudio.best_params, estudio.best_value


def optimizar_modelo_magnitud_xgb(
    X_train_pos: np.ndarray, y_train_pos: np.ndarray,
    X_val_pos: np.ndarray, y_val_pos: np.ndarray,
    n_trials: int = 15, random_state: int = 42,
):
    """Optuna para la Etapa 2 (XGBoost), minimizando RMSE en validación."""
    import optuna
    from sklearn.metrics import root_mean_squared_error

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        parametros = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        }
        modelo = entrenar_modelo_magnitud_xgb(X_train_pos, y_train_pos, random_state=random_state, **parametros)
        pred_val = modelo.predict(X_val_pos)
        return root_mean_squared_error(y_val_pos, pred_val)

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    return estudio.best_params, estudio.best_value
