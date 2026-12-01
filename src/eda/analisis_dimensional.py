"""
Módulo de análisis dimensional (Fase 3, notebook ``05_pca_umap.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco en
Los Ángeles, Chicago y Nueva York.

Propósito: determinar, antes del modelado, si las tres ciudades ocupan
regiones similares del espacio de features, como indicio de
transferibilidad entre ciudades.
"""

from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def preparar_matriz_features(
    df: pl.DataFrame, columnas: list[str], columnas_log1p: list[str] | None = None,
) -> tuple[np.ndarray, StandardScaler, pl.DataFrame]:
    """Selecciona columnas, descarta filas con nulos en ellas, y
    estandariza (media 0, desviación 1).

    La estandarización es necesaria antes de PCA/UMAP: sin ella, una
    columna en metros dominaría sobre una seno/coseno ([-1,1]) por escala.

    Parameters
    ----------
    df : pl.DataFrame
        Debe contener ``ciudad`` y ``modalidad`` además de ``columnas``
        (se conservan para poder colorear/agrupar después, aunque no
        entren a la matriz numérica).
    columnas : list[str]
        Columnas numéricas a incluir. Deben estar libres de nulos o
        aceptar perder las filas con nulos (ver Notes).
    columnas_log1p : list[str] | None, default None
        Subconjunto de ``columnas`` a transformar con ``log1p`` antes
        de estandarizar, para conteos muy sesgados (``densidad_hist_*``),
        donde unas pocas celdas hotspot dominarían la varianza del PCA.
        ``log1p`` admite el valor 0, frecuente en estas columnas.

    Returns
    -------
    tuple[np.ndarray, StandardScaler, pl.DataFrame]
        Matriz estandarizada (n_filas x n_columnas), el ``scaler``
        ajustado (para poder invertir/aplicar a datos nuevos después),
        y el DataFrame original sin las filas descartadas por nulos
        (mismo orden que la matriz, para poder unir columnas
        adicionales como ``ciudad``/``modalidad`` tras el PCA/UMAP).

    Notes
    -----
    Una columna con nulos en una sola ciudad (p. ej. `dist_bar_m` en
    Chicago) haría descartar esas filas y sesgaría la comparación; esas
    columnas deben excluirse de antemano.
    """
    columnas_log1p = columnas_log1p or []
    df_sin_nulos = df.drop_nulls(subset=columnas)

    expresiones = [
        pl.col(c).log1p() if c in columnas_log1p else pl.col(c)
        for c in columnas
    ]
    matriz_cruda = df_sin_nulos.select(expresiones).to_numpy()

    escalador = StandardScaler()
    matriz_escalada = escalador.fit_transform(matriz_cruda)

    return matriz_escalada, escalador, df_sin_nulos


def aplicar_pca(matriz: np.ndarray, n_componentes: int = 2) -> dict:
    """Aplica PCA y devuelve componentes, varianza explicada y cargas.

    Returns
    -------
    dict
        ``componentes`` (n_filas x n_componentes), ``varianza_explicada``
        (array, proporción por componente), ``cargas`` (n_componentes x
        n_features, qué tanto pesa cada feature original en cada
        componente - para interpretar qué representa cada eje).
    """
    modelo = PCA(n_components=n_componentes, random_state=42)
    componentes = modelo.fit_transform(matriz)

    return {
        "componentes": componentes,
        "varianza_explicada": modelo.explained_variance_ratio_,
        "cargas": modelo.components_,
    }


def aplicar_umap(
    matriz: np.ndarray, n_componentes: int = 2, n_vecinos: int = 15,
    random_state: int = 42,
) -> np.ndarray:
    """Aplica UMAP (alternativa no lineal a PCA).

    Parameters
    ----------
    n_vecinos : int, default 15
        Controla el balance local/global de la proyección: valores
        pequeños preservan estructura muy local (puede fragmentar en
        muchos grupos pequeños); valores grandes preservan mejor la
        estructura global (más parecido en espíritu a PCA).
    """
    import umap

    modelo = umap.UMAP(
        n_components=n_componentes, n_neighbors=n_vecinos,
        random_state=random_state,
    )
    return modelo.fit_transform(matriz)


def calcular_distancia_centroides(
    df_proyectado: pl.DataFrame, columna_grupo: str, columnas_componentes: list[str]
) -> pl.DataFrame:
    """Calcula la distancia euclidiana entre los centroides de cada
    grupo (ej. ciudad) en el espacio reducido (PCA o UMAP).

    Una distancia grande entre centroides sugiere que los grupos
    ocupan regiones distintas del espacio de features (candidatos a
    menor transferibilidad directa); una distancia pequeña sugiere
    espacios de features similares entre grupos.

    Parameters
    ----------
    df_proyectado : pl.DataFrame
        Debe contener ``columna_grupo`` y ``columnas_componentes``
        (ej. ["pc1", "pc2"]).

    Returns
    -------
    pl.DataFrame
        Una fila por par de grupos (sin duplicar A-B y B-A), con la
        distancia euclidiana entre sus centroides.
    """
    centroides = (
        df_proyectado.group_by(columna_grupo)
        .agg([pl.col(c).mean() for c in columnas_componentes])
        .sort(columna_grupo)
    )

    grupos = centroides[columna_grupo].to_list()
    coords = centroides.select(columnas_componentes).to_numpy()

    filas = []
    for i in range(len(grupos)):
        for j in range(i + 1, len(grupos)):
            distancia = float(np.linalg.norm(coords[i] - coords[j]))
            filas.append({
                "grupo_a": grupos[i], "grupo_b": grupos[j],
                "distancia_centroides": round(distancia, 4),
            })

    return pl.DataFrame(filas)
