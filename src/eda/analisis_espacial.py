"""
Módulo de análisis exploratorio espacial (Fase 3, notebook
``04_eda_espacial.ipynb``) para el proyecto de predicción de riesgo de
hurto, robo y atraco en Los Ángeles, Chicago y Nueva York.

Cubre: agregación de conteos por celda de grilla, construcción de
pesos espaciales (torre/reina) sobre grillas dispersas (solo celdas con
datos), índice
de Moran global, hotspots locales Getis-Ord Gi*, y clustering espacial
DBSCAN como método complementario.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from esda.getisord import G_Local
from esda.moran import Moran
from libpysal.weights import W


def agregar_conteo_por_celda(
    df: pl.DataFrame, ciudad: str, modalidad: str | None = None
) -> pl.DataFrame:
    """Agrega conteo de delitos por celda de grilla (celda_x, celda_y).

    Parameters
    ----------
    df : pl.DataFrame
        Debe contener ``ciudad``, ``celda_x``, ``celda_y``, ``x_metros``,
        ``y_metros`` (de ``asignar_celda_espacial``, notebook 02) y,
        si se filtra, ``modalidad``.
    ciudad : str
    modalidad : str | None, default None
        Si se especifica, restringe a esa modalidad.

    Returns
    -------
    pl.DataFrame
        Una fila por celda con datos (grilla dispersa): ``celda_x``,
        ``celda_y``, ``x_metros``/``y_metros`` (centroide aproximado,
        promedio de los puntos de esa celda) y ``conteo``.
    """
    subset = df.filter(pl.col("ciudad") == ciudad)
    if modalidad is not None:
        subset = subset.filter(pl.col("modalidad") == modalidad)

    return (
        subset.group_by(["celda_x", "celda_y"])
        .agg(
            pl.len().alias("conteo"),
            pl.col("x_metros").mean().alias("x_metros"),
            pl.col("y_metros").mean().alias("y_metros"),
        )
        .sort(["celda_x", "celda_y"])
    )


def construir_pesos_espaciales_grid(celdas: pl.DataFrame, tipo: str = "reina") -> W:
    """Construye una matriz de pesos espaciales (contigüidad torre/reina)
    para celdas de una grilla regular, a partir de ``celda_x``/``celda_y``.

    Funciona sobre grillas dispersas: cada celda se conecta solo con sus
    vecinas que también tienen datos.

    Parameters
    ----------
    celdas : pl.DataFrame
        Salida de ``agregar_conteo_por_celda``. El orden de las filas
        define los índices 0..n-1 de la matriz de pesos y debe
        coincidir con el orden en que luego se pasan los valores a
        ``calcular_indice_moran``/``calcular_hotspots_getis_ord``.
    tipo : {"torre", "reina"}, default "reina"
        "torre" (*rook*): solo comparte borde (4 vecinas).
        "reina" (*queen*): borde o esquina (8 vecinas).

    Returns
    -------
    libpysal.weights.W
        Con transformación fila-estándar (``transform="r"``) ya
        aplicada, requisito estándar para Moran's I / Getis-Ord.
    """
    if tipo not in ("torre", "reina"):
        raise ValueError(f"tipo debe ser 'torre' o 'reina', recibido: {tipo!r}")

    coords = celdas.select(["celda_x", "celda_y"]).to_numpy()
    id_por_coord = {(int(x), int(y)): i for i, (x, y) in enumerate(coords)}

    desplazamientos_torre = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    desplazamientos_reina = desplazamientos_torre + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    desplazamientos = desplazamientos_reina if tipo == "reina" else desplazamientos_torre

    vecinos: dict[int, list[int]] = {}
    for (x, y), i in id_por_coord.items():
        vecinos[i] = [
            id_por_coord[(x + dx, y + dy)]
            for dx, dy in desplazamientos
            if (x + dx, y + dy) in id_por_coord
        ]

    pesos = W(vecinos, silence_warnings=True)
    pesos.transform = "r"
    return pesos


def calcular_indice_moran(
    celdas: pl.DataFrame, columna_valor: str, pesos: W, permutaciones: int = 999
) -> dict:
    """Calcula el índice de Moran global (autocorrelación espacial).

    Parameters
    ----------
    celdas : pl.DataFrame
        Mismo orden de filas usado para construir ``pesos``.
    columna_valor : str
        Columna a testear (ej. ``conteo``).
    pesos : libpysal.weights.W
    permutaciones : int, default 999
        Número de permutaciones aleatorias para el p-valor empírico.

    Returns
    -------
    dict
        ``I`` (estadístico), ``p_valor`` (pseudo p-valor por
        permutación), ``z_score``, ``interpretacion`` (texto corto:
        clúster positivo / disperso / sin autocorrelación significativa).
    """
    valores = celdas[columna_valor].to_numpy().astype(float)
    resultado = Moran(valores, pesos, permutations=permutaciones)

    if resultado.p_sim >= 0.05:
        interpretacion = "Sin autocorrelación espacial significativa (patrón ~ aleatorio)."
    elif resultado.I > 0:
        interpretacion = "Autocorrelación positiva: valores similares se agrupan espacialmente (clústeres)."
    else:
        interpretacion = "Autocorrelación negativa: patrón disperso (valores altos junto a bajos)."

    return {
        "I": resultado.I,
        "p_valor": resultado.p_sim,
        "z_score": resultado.z_sim,
        "interpretacion": interpretacion,
    }


def calcular_hotspots_getis_ord(
    celdas: pl.DataFrame, columna_valor: str, pesos: W, permutaciones: int = 999
) -> pl.DataFrame:
    """Calcula hotspots/coldspots locales Getis-Ord Gi*.

    Identifica concentraciones de delito estadísticamente significativas
    (equivalente a "Hot Spot Analysis" de ArcGIS); a diferencia de DBSCAN,
    da un p-valor por celda.

    Parameters
    ----------
    celdas : pl.DataFrame
        Mismo orden de filas usado para construir ``pesos``.
    columna_valor : str
    pesos : libpysal.weights.W
    permutaciones : int, default 999

    Returns
    -------
    pl.DataFrame
        ``celdas`` con columnas nuevas: ``gi_z`` (z-score local),
        ``gi_p`` (pseudo p-valor) y ``clasificacion`` (``"hotspot"``,
        ``"coldspot"`` o ``"no_significativo"``, usando el umbral
        estándar de significancia del 5%).
    """
    valores = celdas[columna_valor].to_numpy().astype(float)
    resultado = G_Local(valores, pesos, permutations=permutaciones)

    z = resultado.Zs
    p = resultado.p_sim

    # Las celdas sin vecinos (islas) producen gi_z = NaN; `np.where(z > 0, ...)` las
    # clasificaría como "coldspot", así que se marcan aparte.
    clasificacion = np.select(
        [np.isnan(z), p >= 0.05, z > 0],
        ["sin_vecinos", "no_significativo", "hotspot"],
        default="coldspot",
    )

    return celdas.with_columns(
        pl.Series("gi_z", z),
        pl.Series("gi_p", p),
        pl.Series("clasificacion", clasificacion),
    )


def aplicar_dbscan_espacial(
    df: pl.DataFrame, eps_metros: float = 300, min_muestras: int = 20
) -> pl.DataFrame:
    """Aplica DBSCAN sobre coordenadas proyectadas (x_metros, y_metros)
    para identificar clústeres espaciales a nivel de punto individual,
    como complemento de Getis-Ord (que trabaja sobre celdas agregadas).

    Parameters
    ----------
    df : pl.DataFrame
        Debe contener ``x_metros``, ``y_metros`` (de
        ``asignar_celda_espacial``, notebook 02).
    eps_metros : float, default 300
        Radio de vecindad, en metros. Valores muy pequeños generan
        microclústeres y muy grandes un solo clúster; 300 m es el valor
        de partida para criminalidad urbana a pie.
    min_muestras : int, default 20
        Mínimo de puntos para formar un clúster denso.

    Returns
    -------
    pl.DataFrame
        ``df`` con la columna ``cluster_dbscan`` añadida (``-1`` para
        puntos de ruido, sin clúster asignado).
    """
    from sklearn.cluster import DBSCAN

    coords = df.select(["x_metros", "y_metros"]).to_numpy()
    etiquetas = DBSCAN(eps=eps_metros, min_samples=min_muestras).fit_predict(coords)

    return df.with_columns(pl.Series("cluster_dbscan", etiquetas))
