"""
Módulo de modelado Hurdle (Fase 4, notebook ``06_modelo_rf.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco.

Split espaciotemporal (bloqueo cronológico, sin k-fold aleatorio),
sub-muestreo de negativos para entrenamiento, y las métricas PAI/PEI
(Predictive Accuracy Index / Predictive Efficiency Index) de la
literatura de criminología ambiental para evaluar mapas de riesgo.
"""

from __future__ import annotations

import numpy as np
import polars as pl


def split_temporal(
    panel: pl.DataFrame, prop_train: float = 0.7, prop_val: float = 0.2,
    columna_tiempo: str = "timestamp_franja",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Divide el panel en train/val/test por bloqueo cronológico.

    No se usa k-fold aleatorio: con datos espaciotemporales filtraría
    información de fechas futuras al entrenamiento e inflaría el desempeño.

    El corte se calcula sobre timestamps únicos (no sobre filas), para que
    el 70/20/10 sea proporcional en el tiempo aunque el panel no sea denso.

    Parameters
    ----------
    panel : pl.DataFrame
    prop_train, prop_val : float
        Proporciones de entrenamiento y validación (el resto, hasta
        completar 1.0, es la proporción de prueba).
    columna_tiempo : str, default "timestamp_franja"

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]
        ``(train, val, test)``, cada uno con las mismas columnas que
        ``panel``.
    """
    tiempos_unicos = panel[columna_tiempo].unique().sort()
    n = len(tiempos_unicos)

    # round() en vez de truncar: 0.7 + 0.2 == 0.8999999999999999 en punto flotante
    # e int(n * eso) cortaría un día antes (89 en vez de 90 para n=100).
    idx_corte_train = round(n * prop_train) - 1
    idx_corte_val = round(n * (prop_train + prop_val)) - 1

    corte_train = tiempos_unicos[idx_corte_train]
    corte_val = tiempos_unicos[idx_corte_val]

    train = panel.filter(pl.col(columna_tiempo) <= corte_train)
    val = panel.filter(
        (pl.col(columna_tiempo) > corte_train) & (pl.col(columna_tiempo) <= corte_val)
    )
    test = panel.filter(pl.col(columna_tiempo) > corte_val)

    return train, val, test


def submuestrear_negativos(
    train: pl.DataFrame, razon_neg_pos: float = 10.0, random_state: int = 42,
) -> pl.DataFrame:
    """Sub-muestrea las filas negativas (``ocurre == False``) solo para
    entrenamiento, conservando todas las positivas.

    No se aplica a validación ni prueba, que conservan el desbalance real.

    Parameters
    ----------
    train : pl.DataFrame
        Debe tener la columna booleana ``ocurre``.
    razon_neg_pos : float, default 10.0
        Negativos por cada positivo (10.0 = 10:1). Se conserva parte del
        desbalance para no sesgar el umbral de decisión, como ocurriría con 1:1.
    """
    positivos = train.filter(pl.col("ocurre"))
    negativos = train.filter(~pl.col("ocurre"))

    n_negativos_deseado = min(negativos.height, int(positivos.height * razon_neg_pos))
    negativos_muestreados = negativos.sample(
        n=n_negativos_deseado, seed=random_state
    )

    return pl.concat([positivos, negativos_muestreados], how="vertical_relaxed")


def calcular_pai(
    df_evaluacion: pl.DataFrame, columna_riesgo: str, columna_conteo_real: str,
    porcentaje_area: float,
) -> float:
    """Predictive Accuracy Index: qué tan bien el mapa de riesgo
    concentra los delitos reales en poca área.

    PAI = (delitos capturados en el área señalada / delitos totales)
          / (área señalada / área total) * 100

    Un PAI de 100 significa que el % de delitos capturado es
    exactamente igual al % de área usada (el modelo no aporta nada
    sobre elegir área al azar). Un PAI muy por encima de 100 indica
    que el modelo concentra bien el riesgo en poca área.

    Parameters
    ----------
    df_evaluacion : pl.DataFrame
        Una fila por celda (agregado sobre el período de evaluación),
        no por celda-franja-día. Debe tener
        ``columna_riesgo`` (score de riesgo predicho) y
        ``columna_conteo_real`` (conteo real de delitos en el período).
    porcentaje_area : float
        Fracción de celdas consideradas "área de alto riesgo" (p. ej.
        0.05, 0.10, 0.20, umbrales habituales en la literatura).
    """
    n_celdas_top = max(1, int(df_evaluacion.height * porcentaje_area))
    top = df_evaluacion.sort(columna_riesgo, descending=True).head(n_celdas_top)

    total_delitos = df_evaluacion[columna_conteo_real].sum()
    if total_delitos == 0:
        return float("nan")

    tasa_captura = top[columna_conteo_real].sum() / total_delitos
    return (tasa_captura / porcentaje_area) * 100


def calcular_pei(
    df_evaluacion: pl.DataFrame, columna_riesgo: str, columna_conteo_real: str,
    porcentaje_area: float,
) -> float:
    """Predictive Efficiency Index: PAI del modelo relativo al PAI
    "oráculo" (el máximo PAI posible, rankeando por el conteo real).

    PEI = PAI_modelo / PAI_oráculo

    PEI=1 significa que el modelo, con esa fracción de área, captura
    lo mismo que si se conociera de antemano dónde ocurrirán los delitos
    (techo teórico). Permite comparar ciudades y modalidades con distinta
    concentración espacial base.
    """
    pai_modelo = calcular_pai(df_evaluacion, columna_riesgo, columna_conteo_real, porcentaje_area)
    pai_oraculo = calcular_pai(df_evaluacion, columna_conteo_real, columna_conteo_real, porcentaje_area)

    if pai_oraculo == 0 or np.isnan(pai_oraculo):
        return float("nan")
    return pai_modelo / pai_oraculo


# --------------------------------------------------------------------------- #
# ENTRENAMIENTO: RF DE DOS ETAPAS (OCURRENCIA + MAGNITUD)
# --------------------------------------------------------------------------- #

def entrenar_modelo_ocurrencia(
    X_train: np.ndarray, y_train: np.ndarray, random_state: int = 42, **parametros_rf,
):
    """Entrena el RandomForestClassifier de la Etapa 1 (¿ocurre o no?).

    ``class_weight="balanced"`` compensa el desbalance ponderando la clase
    minoritaria en el cálculo de impureza de cada árbol.
    """
    from sklearn.ensemble import RandomForestClassifier

    modelo = RandomForestClassifier(
        random_state=random_state, class_weight="balanced", n_jobs=-1, **parametros_rf,
    )
    modelo.fit(X_train, y_train)
    return modelo


def entrenar_modelo_magnitud(
    X_train_positivos: np.ndarray, y_train_positivos: np.ndarray,
    random_state: int = 42, **parametros_rf,
):
    """Entrena el RandomForestRegressor de la Etapa 2 (¿cuántos, dado
    que sí ocurrió?). Se entrena solo con filas ``ocurre=True``; los ceros
    los modela la Etapa 1."""
    from sklearn.ensemble import RandomForestRegressor

    modelo = RandomForestRegressor(random_state=random_state, n_jobs=-1, **parametros_rf)
    modelo.fit(X_train_positivos, y_train_positivos)
    return modelo


def predecir_riesgo(modelo_ocurrencia, modelo_magnitud, X: np.ndarray) -> dict:
    """Combina las dos etapas: riesgo = P(ocurre) x magnitud esperada
    (dado que ocurre), como un modelo Hurdle clásico (logística x
    Poisson/binomial negativa), aquí con RF en cada etapa.

    Returns
    -------
    dict
        ``prob_ocurrencia``, ``magnitud_esperada``, ``riesgo`` (el
        producto de ambas, usado para ordenar celdas en PAI/PEI).
    """
    prob_ocurrencia = modelo_ocurrencia.predict_proba(X)[:, 1]
    magnitud_esperada = modelo_magnitud.predict(X)
    return {
        "prob_ocurrencia": prob_ocurrencia,
        "magnitud_esperada": magnitud_esperada,
        "riesgo": prob_ocurrencia * magnitud_esperada,
    }


def optimizar_modelo_ocurrencia(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    n_trials: int = 20, random_state: int = 42,
):
    """Optuna para la Etapa 1, maximizando PR-AUC en validación (más adecuada
    que ROC-AUC o accuracy para clasificación muy desbalanceada)."""
    import optuna
    from sklearn.metrics import average_precision_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        parametros = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 4, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 50),
        }
        modelo = entrenar_modelo_ocurrencia(X_train, y_train, random_state=random_state, **parametros)
        prob_val = modelo.predict_proba(X_val)[:, 1]
        return average_precision_score(y_val, prob_val)

    estudio = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    return estudio.best_params, estudio.best_value


def optimizar_modelo_magnitud(
    X_train_pos: np.ndarray, y_train_pos: np.ndarray,
    X_val_pos: np.ndarray, y_val_pos: np.ndarray,
    n_trials: int = 20, random_state: int = 42,
):
    """Optuna para la Etapa 2, minimizando RMSE en validación (solo
    sobre filas positivas)."""
    import optuna
    from sklearn.metrics import root_mean_squared_error

    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objetivo(trial):
        parametros = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 400),
            "max_depth": trial.suggest_int("max_depth", 3, 15),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
        }
        modelo = entrenar_modelo_magnitud(X_train_pos, y_train_pos, random_state=random_state, **parametros)
        pred_val = modelo.predict(X_val_pos)
        return root_mean_squared_error(y_val_pos, pred_val)

    estudio = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=random_state))
    estudio.optimize(objetivo, n_trials=n_trials, show_progress_bar=False)
    return estudio.best_params, estudio.best_value
