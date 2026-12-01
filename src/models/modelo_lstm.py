"""
Módulo de modelado LSTM (Fase 4, notebook ``08_modelo_lstm.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco.

Decisión metodológica (2026-09-21): ventana de secuencia de 7 días
(28 franjas de 6 h) en lugar de 30 días:

1. El notebook 03 (STL) muestra que la estacionalidad semanal es el
   patrón temporal dominante (picos viernes/sábado), sin un patrón
   mensual de fuerza comparable.
2. El panel ya incluye `densidad_hist_720h` (30 días) como feature
   resumido en cada paso de la secuencia.
3. Memoria: una ventana de 30 días ocupa ~4.3x más por secuencia, y la
   máquina de desarrollo no disponía de GPU NVIDIA.
"""

from __future__ import annotations

import numpy as np
import polars as pl

VENTANA_FRANJAS: int = 28  # 7 días x 4 franjas (ver docstring del módulo)


def muestrear_celdas_entrenamiento(
    celdas_activas: pl.DataFrame, n_celdas: int, random_state: int = 42,
) -> pl.DataFrame:
    """Sub-muestrea celdas para el entrenamiento de la LSTM. La evaluación
    (PAI/PEI) usa todas las celdas del test set, igual que en RF/XGBoost.

    Necesario por volumen: construir secuencias para las ~2,000-6,000
    celdas activas de cada ciudad excede la memoria disponible.
    """
    n_celdas_real = min(n_celdas, celdas_activas.height)
    return celdas_activas.sample(n=n_celdas_real, seed=random_state)


def construir_secuencias_celda(
    panel_celda_ordenado: pl.DataFrame, columnas_features: list[str],
    ventana: int = VENTANA_FRANJAS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Construye todas las secuencias válidas de una celda (ya
    ordenada cronológicamente y filtrada a esa única celda).

    Para cada posición ``t`` con al menos ``ventana`` pasos previos,
    la secuencia de entrada es ``[t-ventana, ..., t-1]`` (features) y
    el target es la fila en ``t`` (ocurre/conteo), posterior a toda la
    ventana, sin fuga de información.

    Parameters
    ----------
    panel_celda_ordenado : pl.DataFrame
        Filas de una sola celda, ordenadas por ``timestamp_franja``
        ascendente (mezclar celdas produciría secuencias inválidas).
    columnas_features : list[str]
    ventana : int, default VENTANA_FRANJAS

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        ``X`` (n_secuencias, ventana, n_features), ``y_ocurre``
        (n_secuencias,), ``y_conteo`` (n_secuencias,). Si la celda
        tiene menos de ``ventana + 1`` filas, devuelve arreglos vacíos
        (no hay ninguna secuencia completa posible).
    """
    matriz_features = panel_celda_ordenado.select(columnas_features).to_numpy()
    y_ocurre_completo = panel_celda_ordenado["ocurre"].cast(pl.Int8).to_numpy()
    y_conteo_completo = panel_celda_ordenado["conteo"].to_numpy()

    n_filas = matriz_features.shape[0]
    n_secuencias = n_filas - ventana

    if n_secuencias <= 0:
        n_features = len(columnas_features)
        return (
            np.empty((0, ventana, n_features)), np.empty((0,)), np.empty((0,)),
        )

    X = np.array([matriz_features[i : i + ventana] for i in range(n_secuencias)])
    y_ocurre = y_ocurre_completo[ventana:]
    y_conteo = y_conteo_completo[ventana:]

    return X, y_ocurre, y_conteo


def construir_secuencias_celda_con_tiempos(
    panel_celda_ordenado: pl.DataFrame, columnas_features: list[str],
    ventana: int = VENTANA_FRANJAS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Igual que ``construir_secuencias_celda``, pero también devuelve
    el ``timestamp_franja`` de cada target, para filtrar las secuencias
    del período de prueba (la ventana de entrada puede incluir pasos de
    train/val; lo que determina el período es el target).
    """
    X, y_ocurre, y_conteo = construir_secuencias_celda(panel_celda_ordenado, columnas_features, ventana)
    tiempos_completo = panel_celda_ordenado["timestamp_franja"].to_numpy()
    tiempos_objetivo = tiempos_completo[ventana:] if len(tiempos_completo) > ventana else np.empty((0,))
    return X, y_ocurre, y_conteo, tiempos_objetivo


def construir_secuencias_multiples_celdas(
    panel: pl.DataFrame, columnas_features: list[str], celdas: pl.DataFrame,
    ventana: int = VENTANA_FRANJAS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aplica ``construir_secuencias_celda`` a cada celda en ``celdas``
    y concatena los resultados; cada celda se ordena y procesa por separado.
    """
    listas_X, listas_y_ocurre, listas_y_conteo = [], [], []

    for celda_x, celda_y in celdas.select(["celda_x", "celda_y"]).iter_rows():
        panel_celda = (
            panel.filter((pl.col("celda_x") == celda_x) & (pl.col("celda_y") == celda_y))
            .sort("timestamp_franja")
        )
        X, y_ocurre, y_conteo = construir_secuencias_celda(panel_celda, columnas_features, ventana)
        if X.shape[0] > 0:
            listas_X.append(X)
            listas_y_ocurre.append(y_ocurre)
            listas_y_conteo.append(y_conteo)

    if not listas_X:
        n_features = len(columnas_features)
        return np.empty((0, ventana, n_features)), np.empty((0,)), np.empty((0,))

    return np.concatenate(listas_X), np.concatenate(listas_y_ocurre), np.concatenate(listas_y_conteo)


def ajustar_escalador_secuencias(X_train: np.ndarray):
    """Ajusta un ``StandardScaler`` sobre las secuencias de
    entrenamiento. A diferencia de RF/XGBoost, la LSTM es sensible a la
    escala (p. ej. `dia_semana_sin` en [-1,1] frente a `dist_escuela_m` en
    metros); sin escalar converge a una salida casi constante.

    Se ajusta solo sobre train, aplanando la dimensión temporal (cada
    feature se escala igual en todos los pasos de tiempo).

    Parameters
    ----------
    X_train : np.ndarray
        Shape (n_secuencias, ventana, n_features).

    Returns
    -------
    sklearn.preprocessing.StandardScaler
        Ajustado; usar ``aplicar_escalador_secuencias`` para
        transformar train/val/test con el mismo escalador.
    """
    from sklearn.preprocessing import StandardScaler

    n_secuencias, ventana, n_features = X_train.shape
    escalador = StandardScaler()
    escalador.fit(X_train.reshape(-1, n_features))
    return escalador


def aplicar_escalador_secuencias(X: np.ndarray, escalador) -> np.ndarray:
    """Aplica un escalador ya ajustado (``ajustar_escalador_secuencias``)
    a un arreglo de secuencias, preservando la forma 3D."""
    if X.shape[0] == 0:
        return X
    n_secuencias, ventana, n_features = X.shape
    X_escalado = escalador.transform(X.reshape(-1, n_features))
    return X_escalado.reshape(n_secuencias, ventana, n_features)


def calcular_pesos_clase_lstm(y_train: np.ndarray) -> dict[int, float]:
    """Calcula pesos de clase balanceados para ``class_weight`` de
    Keras, equivalentes a ``class_weight="balanced"`` de scikit-learn.
    Con tasas de positivos de <1%-3% y sin pesos, la red converge a una
    salida casi constante (desviación ~0.001, AUC-ROC = 0.5 por empates);
    con pesos, la varianza de las predicciones aumenta ~15x.
    """
    n_total = len(y_train)
    n_pos = int(y_train.sum())
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return {0: 1.0, 1: 1.0}
    return {0: n_total / (2 * n_neg), 1: n_total / (2 * n_pos)}


def evaluar_en_lotes(
    panel: pl.DataFrame, celdas: pl.DataFrame, columnas_features: list[str],
    escalador, modelo_ocurrencia, modelo_magnitud, inicio_test, ventana: int = VENTANA_FRANJAS,
    tamano_lote_celdas: int = 150,
) -> dict:
    """Evalúa el modelo sobre todas las celdas del período de prueba,
    procesando por lotes de celdas.

    En Los Ángeles (~4,400 celdas activas) el arreglo completo de
    secuencias de prueba provocó ``MemoryError`` (72.4 millones de filas
    al escalar); por lotes solo se mantiene uno en memoria.

    Parameters
    ----------
    panel : pl.DataFrame
        Panel completo (todas las celdas, todo el período).
    celdas : pl.DataFrame
        Todas las celdas a evaluar (celda_x, celda_y).
    columnas_features : list[str]
        Ya filtradas para esta combinación (sin columnas 100% nulas).
    escalador : StandardScaler ajustado sobre train.
    modelo_ocurrencia, modelo_magnitud : modelos Keras ya entrenados.
    inicio_test : fecha/datetime, inicio del período de prueba.
    tamano_lote_celdas : int, default 150
        Celdas por lote; reducir si la memoria es insuficiente.

    Returns
    -------
    dict
        ``y_ocurre``, ``prob_ocurrencia``, ``riesgo`` (arreglos 1D,
        concatenados de todos los lotes) y ``df_celdas`` (agregado por celda:
        ``conteo_real`` y ``riesgo_total``, para PAI/PEI).
    """
    celdas_lista = celdas.select(["celda_x", "celda_y"]).rows()
    n_lotes = (len(celdas_lista) + tamano_lote_celdas - 1) // tamano_lote_celdas

    listas_y_ocurre, listas_y_conteo, listas_prob, listas_riesgo = [], [], [], []
    filas_celdas_agregadas = []

    for i in range(0, len(celdas_lista), tamano_lote_celdas):
        lote_celdas = celdas_lista[i : i + tamano_lote_celdas]

        X_lote_list, y_oc_lote_list, y_ct_lote_list, celda_lote_list = [], [], [], []
        for celda_x, celda_y in lote_celdas:
            panel_celda = panel.filter(
                (pl.col("celda_x") == celda_x) & (pl.col("celda_y") == celda_y)
            ).sort("timestamp_franja")
            X, y_oc, y_ct, tiempos = construir_secuencias_celda_con_tiempos(
                panel_celda, columnas_features, ventana
            )
            if X.shape[0] == 0:
                continue
            es_test = tiempos >= inicio_test
            if es_test.any():
                X_lote_list.append(X[es_test])
                y_oc_lote_list.append(y_oc[es_test])
                y_ct_lote_list.append(y_ct[es_test])
                celda_lote_list.extend([(celda_x, celda_y)] * int(es_test.sum()))

        if not X_lote_list:
            continue

        X_lote = np.concatenate(X_lote_list)
        y_oc_lote = np.concatenate(y_oc_lote_list)
        y_ct_lote = np.concatenate(y_ct_lote_list)
        X_lote = aplicar_escalador_secuencias(X_lote, escalador)

        prob_lote = modelo_ocurrencia.predict(X_lote, verbose=0).flatten()
        magnitud_lote = modelo_magnitud.predict(X_lote, verbose=0).flatten()
        riesgo_lote = prob_lote * magnitud_lote

        listas_y_ocurre.append(y_oc_lote)
        listas_y_conteo.append(y_ct_lote)
        listas_prob.append(prob_lote)
        listas_riesgo.append(riesgo_lote)

        df_lote = pl.DataFrame({
            "celda_x": [c[0] for c in celda_lote_list], "celda_y": [c[1] for c in celda_lote_list],
            "conteo_real": y_ct_lote, "riesgo_predicho": riesgo_lote,
        }).group_by(["celda_x", "celda_y"]).agg(
            pl.col("conteo_real").sum(), pl.col("riesgo_predicho").sum().alias("riesgo_total")
        )
        filas_celdas_agregadas.append(df_lote)

        # Liberar explícitamente antes del siguiente lote.
        del X_lote, X_lote_list

    df_celdas = pl.concat(filas_celdas_agregadas).group_by(["celda_x", "celda_y"]).agg(
        pl.col("conteo_real").sum(), pl.col("riesgo_total").sum()
    )

    return {
        "y_ocurre": np.concatenate(listas_y_ocurre),
        "y_conteo": np.concatenate(listas_y_conteo),
        "prob_ocurrencia": np.concatenate(listas_prob),
        "riesgo": np.concatenate(listas_riesgo),
        "df_celdas": df_celdas,
    }


# --------------------------------------------------------------------------- #
# MODELO LSTM DE DOS ETAPAS (OCURRENCIA + MAGNITUD)
# --------------------------------------------------------------------------- #

def construir_modelo_lstm_ocurrencia(
    ventana: int, n_features: int, unidades_lstm: int = 32, dropout: float = 0.2,
    learning_rate: float = 0.001,
):
    """LSTM clasificador de ocurrencia (Etapa 1). Salida sigmoide
    (probabilidad de ocurrencia), pérdida binary_crossentropy.
    """
    from tensorflow import keras

    modelo = keras.Sequential([
        keras.layers.Input(shape=(ventana, n_features)),
        keras.layers.LSTM(unidades_lstm, dropout=dropout),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(curve="PR", name="pr_auc")],
    )
    return modelo


def construir_modelo_lstm_magnitud(
    ventana: int, n_features: int, unidades_lstm: int = 32, dropout: float = 0.2,
    learning_rate: float = 0.001,
):
    """LSTM regresor de magnitud (Etapa 2). Salida lineal (conteo
    esperado), pérdida MSE. Se entrena solo con secuencias cuyo target
    tiene ``ocurre=True``, como en RF/XGBoost.
    """
    from tensorflow import keras

    modelo = keras.Sequential([
        keras.layers.Input(shape=(ventana, n_features)),
        keras.layers.LSTM(unidades_lstm, dropout=dropout),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(1, activation="linear"),
    ])
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
    )
    return modelo


def predecir_riesgo_lstm(modelo_ocurrencia, modelo_magnitud, X: np.ndarray) -> dict:
    """Combina las dos etapas LSTM con la misma lógica que
    ``modelo_hurdle.predecir_riesgo``, adaptada a la interfaz de Keras
    (``.predict()`` en vez de ``.predict_proba()``/``.predict()`` de
    scikit-learn)."""
    prob_ocurrencia = modelo_ocurrencia.predict(X, verbose=0).flatten()
    magnitud_esperada = modelo_magnitud.predict(X, verbose=0).flatten()
    return {
        "prob_ocurrencia": prob_ocurrencia,
        "magnitud_esperada": magnitud_esperada,
        "riesgo": prob_ocurrencia * magnitud_esperada,
    }
