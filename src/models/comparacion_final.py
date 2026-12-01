"""
Utilidades de la comparación final (notebook ``11_comparacion_final.ipynb``).

Propósito
---------
1. Agregar el riesgo predicho y el conteo real del período de prueba en
   una matriz ``celdas x bloques`` (bloques temporales de ~7 días).
2. Calcular PAI / PEI desde esas matrices (equivalente a
   ``modelo_hurdle.calcular_pai/pei`` sobre agregados por celda).
3. Intervalos de confianza por *bootstrap de bloques móviles* sobre el eje
   temporal (las franjas consecutivas están autocorrelacionadas: remuestrear
   filas o franjas sueltas subestimaría la incertidumbre).
4. Diferencias pareadas entre dos métodos (mismos remuestreos), para
   contrastar si A supera a B.

Alcance
-------
El bootstrap captura la variabilidad temporal del período de prueba para
un modelo ya entrenado. No captura la variabilidad por re-entrenamiento
(semilla, hiperparámetros) ni por elección de la ventana de prueba. Es una
medida de incertidumbre de evaluación, no de generalización completa.
"""

from __future__ import annotations

import numpy as np
import polars as pl

VERSION_COMPARACION = "2026-10-10c"

FRANJAS_POR_BLOQUE_DEFECTO = 28  # 4 franjas/día x 7 días


# --------------------------------------------------------------------------- #
# AGREGACIÓN CELDA x BLOQUE
# --------------------------------------------------------------------------- #

def bloque_por_timestamp(tiempos_unicos, franjas_por_bloque: int = FRANJAS_POR_BLOQUE_DEFECTO):
    """Bloque semanal de cada timestamp único (ordenado) del test.

    Devuelve ``(bloque_de_t, n_bloques)``. Si el último bloque tiene menos
    de la mitad de las franjas se descarta: sus timestamps conservan un
    índice ``>= n_bloques`` y quedan fuera de toda agregación.
    """
    n = len(tiempos_unicos)
    bloque_de_t = (np.arange(n) // franjas_por_bloque).astype(np.int64)
    n_bloques = int(bloque_de_t.max()) + 1
    n_ultimo = int((bloque_de_t == n_bloques - 1).sum())
    if n_bloques > 1 and n_ultimo < franjas_por_bloque // 2:
        n_bloques -= 1
    return bloque_de_t, n_bloques


def construir_indices_test(test: pl.DataFrame, franjas_por_bloque: int = FRANJAS_POR_BLOQUE_DEFECTO):
    """Devuelve (idx_celda, idx_bloque, n_celdas, n_bloques, claves_celda).

    ``idx_bloque`` se calcula sobre el rango del timestamp único dentro del
    test (no sobre filas), para que los bloques sean contiguos en el tiempo.
    """
    tiempos = test["timestamp_franja"].unique().sort()
    bloque_de_t, n_bloques = bloque_por_timestamp(tiempos.to_numpy(), franjas_por_bloque)
    rango = pl.DataFrame({"timestamp_franja": tiempos, "bloque": bloque_de_t})

    unido = test.select(["celda_x", "celda_y", "timestamp_franja"]).join(rango, on="timestamp_franja", how="left")
    celdas = test.select(["celda_x", "celda_y"]).unique().sort(["celda_x", "celda_y"]).with_row_index("idx_celda")
    unido = unido.join(celdas, on=["celda_x", "celda_y"], how="left")
    return (
        unido["idx_celda"].to_numpy().astype(np.int64),
        unido["bloque"].to_numpy().astype(np.int64),
        celdas.height, n_bloques, celdas.select(["celda_x", "celda_y"]),
    )


def agregar_matriz(valores: np.ndarray, idx_celda, idx_bloque, n_celdas: int, n_bloques: int) -> np.ndarray:
    """Suma ``valores`` (una entrada por fila del test) en una matriz
    (n_celdas, n_bloques). Filas del bloque descartado se ignoran."""
    valido = idx_bloque < n_bloques
    matriz = np.zeros((n_celdas, n_bloques), dtype=np.float64)
    np.add.at(matriz, (idx_celda[valido], idx_bloque[valido]), np.asarray(valores, dtype=np.float64)[valido])
    return matriz


# --------------------------------------------------------------------------- #
# PAI / PEI DESDE AGREGADOS
# --------------------------------------------------------------------------- #

def pai_pei_desde_agregados(riesgo: np.ndarray, conteo: np.ndarray, fraccion: float) -> tuple[float, float]:
    """PAI y PEI para vectores por celda (misma definición que
    ``modelo_hurdle``: n_top = max(1, int(n*fraccion)); PEI = PAI/PAI_oráculo).

    Empates en ``riesgo``: se rompen por orden estable de índice. Para
    modelos continuos son excepcionales; para líneas base discretas
    (p. ej. celdas sin historial) son frecuentes, y el desempate arbitrario
    es el mismo para todas las réplicas del bootstrap.
    """
    n = riesgo.shape[0]
    n_top = max(1, int(n * fraccion))
    total = conteo.sum()
    if total <= 0:
        return float("nan"), float("nan")
    orden = np.argsort(-riesgo, kind="stable")[:n_top]
    captura = conteo[orden].sum() / total
    pai = captura / fraccion * 100.0
    orden_or = np.argsort(-conteo, kind="stable")[:n_top]
    pai_or = (conteo[orden_or].sum() / total) / fraccion * 100.0
    return float(pai), float(pai / pai_or) if pai_or > 0 else float("nan")


# --------------------------------------------------------------------------- #
# BOOTSTRAP DE BLOQUES MÓVILES (PAREADO)
# --------------------------------------------------------------------------- #

def generar_remuestreos(n_bloques: int, n_boot: int = 1000, largo_bloque: int = 2, semilla: int = 42) -> np.ndarray:
    """Matriz de multiplicidades W (n_boot, n_bloques): W[b, j] = cuántas
    veces el bloque semanal j entra en la réplica b.

    Bootstrap de bloques móviles (Künsch, 1989): se concatenan segmentos
    de ``largo_bloque`` semanas consecutivas con inicio aleatorio hasta
    cubrir n_bloques. Preserva la autocorrelación a corto plazo.
    """
    rng = np.random.default_rng(semilla)
    largo = max(1, min(largo_bloque, n_bloques))
    n_segmentos = int(np.ceil(n_bloques / largo))
    inicios_posibles = n_bloques - largo + 1
    W = np.zeros((n_boot, n_bloques), dtype=np.float64)
    for b in range(n_boot):
        inicios = rng.integers(0, inicios_posibles, size=n_segmentos)
        for ini in inicios:
            W[b, ini:ini + largo] += 1.0
    # Normaliza a exactamente n_bloques bloques por réplica (el último segmento puede sobrar)
    W *= (n_bloques / W.sum(axis=1, keepdims=True))
    return W


def metricas_bootstrap(R: np.ndarray, C: np.ndarray, fraccion: float, W: np.ndarray) -> dict:
    """PEI y PAI por réplica. R, C: (n_celdas, n_bloques). Devuelve
    arrays 'pei' y 'pai' de largo n_boot."""
    R_b = R @ W.T  # (n_celdas, n_boot)
    C_b = C @ W.T
    n_boot = W.shape[0]
    pei = np.empty(n_boot)
    pai = np.empty(n_boot)
    for b in range(n_boot):
        pai[b], pei[b] = pai_pei_desde_agregados(R_b[:, b], C_b[:, b], fraccion)
    return {"pai": pai, "pei": pei}


def resumir_ic(valores: np.ndarray, nivel: float = 0.95) -> tuple[float, float]:
    a = (1 - nivel) / 2
    v = valores[~np.isnan(valores)]
    if v.size == 0:
        return float("nan"), float("nan")
    return float(np.quantile(v, a)), float(np.quantile(v, 1 - a))


def comparar_pareado(boot_a: np.ndarray, boot_b: np.ndarray, nivel: float = 0.95) -> dict:
    """Diferencia A-B réplica a réplica. ``p_a_mayor`` es la fracción de
    réplicas con A > B (no es un p-valor; es una probabilidad bootstrap)."""
    d = boot_a - boot_b
    lo, hi = resumir_ic(d, nivel)
    return {"dif_media": float(np.nanmean(d)), "dif_lo": lo, "dif_hi": hi,
            "p_a_mayor": float(np.nanmean(d > 0)), "ic_excluye_cero": bool(lo > 0 or hi < 0)}


# --------------------------------------------------------------------------- #
# EVALUACIÓN PROSPECTIVA POR FRANJA (mapa actualizado cada franja, sin fuga)
# --------------------------------------------------------------------------- #

def construir_indices_franja(test: pl.DataFrame):
    """(idx_celda, idx_franja, n_celdas, n_franjas, claves, tiempos) por fila del test.
    Exige panel denso: cada (celda, franja) aparece exactamente una vez."""
    tiempos = test["timestamp_franja"].unique().sort()
    rango = pl.DataFrame({"timestamp_franja": tiempos, "franja": np.arange(len(tiempos), dtype=np.int64)})
    celdas = test.select(["celda_x", "celda_y"]).unique().sort(["celda_x", "celda_y"]).with_row_index("idx_celda")
    if test.height != celdas.height * len(tiempos):
        raise ValueError("El panel de test no es denso (celdas x franjas != filas).")
    unido = (test.select(["celda_x", "celda_y", "timestamp_franja"])
             .join(rango, on="timestamp_franja", how="left").join(celdas, on=["celda_x", "celda_y"], how="left"))
    return (unido["idx_celda"].to_numpy().astype(np.int64), unido["franja"].to_numpy().astype(np.int64),
            celdas.height, len(tiempos), celdas.select(["celda_x", "celda_y"]), tiempos.to_numpy())


def matriz_franja(valores: np.ndarray, idx_celda, idx_franja, n_celdas: int, n_franjas: int) -> np.ndarray:
    """Matriz (celdas x franjas) float32; cada fila del test ocupa una casilla única."""
    M = np.zeros((n_celdas, n_franjas), dtype=np.float32)
    M[idx_celda, idx_franja] = np.asarray(valores, dtype=np.float32)
    return M


def captura_por_franja(R: np.ndarray, C: np.ndarray, fraccion: float, semilla: int = 42):
    """Para cada franja: delitos capturados por el top-``fraccion`` de celdas según
    ``R`` (``cap``), capturados por el oráculo (``orac``) y total (``total``).

    Empates en R (frecuentes en líneas base discretas) se rompen con una
    permutación aleatoria fija de celdas (misma para todos los métodos), no
    por el orden de índice, para no favorecer a ninguna zona.
    """
    n = R.shape[0]
    k = max(1, int(n * fraccion))
    perm = np.random.default_rng(semilla).permutation(n)
    Rp = R[perm].astype(np.float64); Cp = C[perm].astype(np.float64)
    orden = np.argsort(-Rp, axis=0, kind="stable")[:k]
    cap = np.take_along_axis(Cp, orden, axis=0).sum(axis=0)
    orac = (-np.partition(-Cp, k - 1, axis=0)[:k]).sum(axis=0)
    return cap, orac, Cp.sum(axis=0)


def resumen_por_bloque(cap, orac, total, bloque_de_t: np.ndarray, n_bloques: int) -> dict:
    """Sumas por bloque semanal de las franjas válidas (con >= 1 delito)."""
    valido = (total > 0) & (bloque_de_t < n_bloques)
    pei_f = np.where(valido, cap / np.where(orac > 0, orac, 1.0), 0.0)
    kw = dict(minlength=n_bloques)
    b = bloque_de_t[valido]
    return {"S": np.bincount(b, weights=pei_f[valido], **kw)[:n_bloques], "N": np.bincount(b, **kw)[:n_bloques].astype(float),
            "CAP": np.bincount(b, weights=cap[valido], **kw)[:n_bloques], "TOT": np.bincount(b, weights=total[valido], **kw)[:n_bloques]}


def estadisticos_prospectivos(res: dict, W: np.ndarray) -> dict:
    """PEI macro (media del PEI por franja con delitos) y captura micro
    (delitos capturados / delitos totales), con réplicas bootstrap por bloques."""
    def razon(a, b):
        with np.errstate(divide="ignore", invalid="ignore"):
            return a / b
    return {"pei": float(razon(res["S"].sum(), res["N"].sum())), "captura": float(razon(res["CAP"].sum(), res["TOT"].sum())),
            "boot_pei": razon(W @ res["S"], W @ res["N"]), "boot_captura": razon(W @ res["CAP"], W @ res["TOT"])}


# --------------------------------------------------------------------------- #
# FEATURES / MODELOS DE ÁRBOLES
# --------------------------------------------------------------------------- #

def preparar_X_arboles(test: pl.DataFrame, columnas_features: list[str]) -> np.ndarray:
    """Replica exactamente ``preparar_X_y`` de los notebooks 06/07: los
    nulos de ``dist_*`` se rellenan con max*2 calculado sobre el DataFrame
    recibido (aquí: el test). Si la columna es 100% nula, queda NaN."""
    rellenado = test.with_columns([
        pl.col(c).fill_null(pl.col(c).max() * 2) for c in columnas_features if c.startswith("dist_")
    ])
    return rellenado.select(columnas_features).cast(pl.Float64).to_numpy()


def predecir_riesgo_por_lotes(modelo_ocu, modelo_mag, X: np.ndarray, tam_lote: int = 500_000) -> np.ndarray:
    """riesgo = P(ocurre) x magnitud, por lotes para acotar la RAM."""
    salida = np.empty(X.shape[0], dtype=np.float64)
    for i in range(0, X.shape[0], tam_lote):
        sl = slice(i, i + tam_lote)
        salida[sl] = modelo_ocu.predict_proba(X[sl])[:, 1] * modelo_mag.predict(X[sl])
    return salida


# --------------------------------------------------------------------------- #
# REDES: LSTM (Keras) y MODELOS DE GRAFO (ST-GCN, Lorenz-96; PyTorch)
# --------------------------------------------------------------------------- #

def estandarizar_tensor_en_sitio(tensor: np.ndarray, idx_train: int, limite_z: float | None = None, bloque: int = 256) -> None:
    """Estandariza ``tensor`` (n_timestamps, n_celdas, n_features) en sitio
    con media y desviación poblacional de las filas de train (``[:idx_train]``).
    Desviación < 1e-12 -> 1 (igual que StandardScaler). Si ``limite_z`` no es
    None, recorta a ±limite_z (winsorización de Lorenz-96, notebook 10).

    Equivale numéricamente al StandardScaler del notebook 09 (diferencias de
    redondeo ~1e-6) sin crear copias del tensor completo.
    """
    n_feat = tensor.shape[-1]
    suma = np.zeros(n_feat, dtype=np.float64)
    suma_cuad = np.zeros(n_feat, dtype=np.float64)
    n_filas = 0
    for i in range(0, idx_train, bloque):
        b = tensor[i:min(i + bloque, idx_train)].reshape(-1, n_feat).astype(np.float64)
        suma += b.sum(axis=0); suma_cuad += (b ** 2).sum(axis=0); n_filas += b.shape[0]
    media = suma / n_filas
    desv = np.sqrt(np.maximum(suma_cuad / n_filas - media ** 2, 0.0))
    desv = np.where(desv < 1e-12, 1.0, desv)
    m32, d32 = media.astype(np.float32), desv.astype(np.float32)
    for i in range(0, tensor.shape[0], bloque):
        z = (tensor[i:i + bloque] - m32) / d32
        tensor[i:i + bloque] = np.clip(z, -limite_z, limite_z) if limite_z is not None else z


def reordenar_nodos_a_claves(matriz_nodos: np.ndarray, coord_por_nodo: dict, claves: pl.DataFrame) -> np.ndarray:
    """Reordena filas indexadas por nodo del grafo al orden de ``claves``
    (celdas del test ordenadas por celda_x, celda_y), para que R y C
    compartan el mismo índice de celda que las demás cachés."""
    pos = {(int(x), int(y)): i for i, (x, y) in enumerate(claves.rows())}
    destino = np.array([pos[(int(coord_por_nodo[i][0]), int(coord_por_nodo[i][1]))] for i in range(matriz_nodos.shape[0])])
    salida = np.zeros((len(pos), matriz_nodos.shape[1]), dtype=np.float64)
    salida[destino] = matriz_nodos
    return salida


def riesgo_grafo_por_franja(
    modelo_ocurrencia, modelo_magnitud, ds_test, dispositivo, n_celdas: int,
    magnitud_log1p: bool = False, batch_size: int = 4,
):
    """Predice sobre ``ds_test`` (ST-GCN o Lorenz-96) conservando cada franja.

    Devuelve (R, C) de forma (nodos, franjas) float32, en orden de nodo.
    ``magnitud_log1p=True`` revierte la magnitud con expm1 y recorte >= 0.
    """
    import torch
    from torch.utils.data import DataLoader

    n_f = len(ds_test)
    R = np.zeros((n_celdas, n_f), dtype=np.float32); C = np.zeros((n_celdas, n_f), dtype=np.float32)
    modelo_ocurrencia.to(dispositivo).eval(); modelo_magnitud.to(dispositivo).eval()
    k = 0
    with torch.no_grad():
        for X, y_oc, y_ct in DataLoader(ds_test, batch_size=batch_size, shuffle=False):
            X = X.to(dispositivo)
            prob = modelo_ocurrencia(X)
            mag = modelo_magnitud(X)
            if magnitud_log1p:
                mag = torch.expm1(mag).clamp(min=0.0)
            riesgo = (prob * mag).cpu().numpy().reshape(X.shape[0], n_celdas)
            conteo = y_ct.numpy().reshape(X.shape[0], n_celdas)
            for j in range(riesgo.shape[0]):
                R[:, k] = riesgo[j]; C[:, k] = conteo[j]; k += 1
    return R, C


def riesgo_lstm_por_franja(
    panel: pl.DataFrame, claves: pl.DataFrame, columnas_features: list[str], escalador,
    modelo_ocurrencia, modelo_magnitud, tiempos_test: np.ndarray,
    ventana: int = 28, tam_lote_celdas: int = 150,
):
    """Predice con el LSTM celda a celda (por lotes de celdas) conservando
    cada franja. Devuelve (R, C) (celdas en el orden de ``claves`` x franjas)."""
    from models.modelo_lstm import construir_secuencias_celda_con_tiempos, aplicar_escalador_secuencias

    celdas = claves.rows()
    n_f = len(tiempos_test)
    R = np.zeros((len(celdas), n_f), dtype=np.float32); C = np.zeros((len(celdas), n_f), dtype=np.float32)
    inicio_test = tiempos_test[0]
    for i0 in range(0, len(celdas), tam_lote_celdas):
        Xs, idx_c, idx_f, cts = [], [], [], []
        for ic in range(i0, min(i0 + tam_lote_celdas, len(celdas))):
            cx, cy = celdas[ic]
            pc = panel.filter((pl.col("celda_x") == cx) & (pl.col("celda_y") == cy)).sort("timestamp_franja")
            X, _, y_ct, tiempos = construir_secuencias_celda_con_tiempos(pc, columnas_features, ventana)
            if X.shape[0] == 0:
                continue
            es_test = tiempos >= inicio_test
            if not es_test.any():
                continue
            Xs.append(X[es_test]); cts.append(y_ct[es_test])
            idx_c.append(np.full(int(es_test.sum()), ic)); idx_f.append(np.searchsorted(tiempos_test, tiempos[es_test]))
        if not Xs:
            continue
        Xl = aplicar_escalador_secuencias(np.concatenate(Xs), escalador)
        riesgo = (modelo_ocurrencia.predict(Xl, verbose=0).flatten() * modelo_magnitud.predict(Xl, verbose=0).flatten())
        ic_all, if_all, ct_all = np.concatenate(idx_c), np.concatenate(idx_f), np.concatenate(cts)
        R[ic_all, if_all] = riesgo; C[ic_all, if_all] = ct_all
        del Xl, Xs
    return R, C
