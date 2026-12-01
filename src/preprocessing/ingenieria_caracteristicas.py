"""
Módulo de ingeniería de características (Fase 2, notebook
``02_ingenieria_caracteristicas.ipynb``) para el proyecto de predicción
de riesgo de hurto, robo y atraco en Los Ángeles, Chicago y Nueva York.

Cubre: asignación de celda espacial (grilla configurable), codificación
cíclica temporal (hora, día de la semana, mes), rezagos/densidad
histórica espaciotemporal sin fuga de información, distancia a
generadores de crimen (OSM) y precipitación horaria por celda.

No incluye variables demográficas de víctima/sospechoso como features
predictivas (decisión metodológica del proyecto, 2026-09-08).
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import pyproj

RANDOM_STATE: int = 42

CIUDAD_LA = "Los Angeles"
CIUDAD_CHI = "Chicago"
CIUDAD_NY = "Nueva York"

EPSG_UTM_POR_CIUDAD: dict[str, int] = {
    CIUDAD_LA: 32611,
    CIUDAD_CHI: 32616,
    CIUDAD_NY: 32618,
}

TAMANO_CELDA_DEFECTO_M: int = 500


def asignar_celda_espacial(
    df: pl.DataFrame, ciudad: str, tam_celda_m: int = TAMANO_CELDA_DEFECTO_M
) -> pl.DataFrame:
    """Proyecta lat/lon a metros (UTM local) y asigna una celda de grilla."""
    if ciudad not in EPSG_UTM_POR_CIUDAD:
        raise ValueError(f"Ciudad no reconocida: {ciudad}")

    epsg = EPSG_UTM_POR_CIUDAD[ciudad]
    transformador = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{epsg}", always_xy=True
    )

    lon = df["longitud"].to_numpy()
    lat = df["latitud"].to_numpy()
    x_metros, y_metros = transformador.transform(lon, lat)

    celda_x = np.floor(x_metros / tam_celda_m).astype(np.int32)
    celda_y = np.floor(y_metros / tam_celda_m).astype(np.int32)

    return df.with_columns(
        pl.Series("x_metros", x_metros),
        pl.Series("y_metros", y_metros),
        pl.Series("celda_x", celda_x),
        pl.Series("celda_y", celda_y),
    )


DIAS_SEMANA_ES: dict[int, str] = {
    1: "Lunes", 2: "Martes", 3: "Miércoles", 4: "Jueves",
    5: "Viernes", 6: "Sábado", 7: "Domingo",
}


def codificar_ciclos_temporales(df: pl.DataFrame) -> pl.DataFrame:
    """Añade codificación cíclica (seno/coseno) de hora, día de la semana y mes,
    y ``dia_semana_nombre`` (Lunes..Domingo) para uso descriptivo en EDA."""
    dia_semana = pl.col("fecha_ocurrencia").dt.weekday()
    mes = pl.col("fecha_ocurrencia").dt.month()
    hora = pl.col("hora_ocurrencia")
    dos_pi = 2 * math.pi

    return df.with_columns(
        (dos_pi * hora / 24).sin().alias("hora_sin"),
        (dos_pi * hora / 24).cos().alias("hora_cos"),
        (dos_pi * (dia_semana - 1) / 7).sin().alias("dia_semana_sin"),
        (dos_pi * (dia_semana - 1) / 7).cos().alias("dia_semana_cos"),
        (dos_pi * (mes - 1) / 12).sin().alias("mes_sin"),
        (dos_pi * (mes - 1) / 12).cos().alias("mes_cos"),
        dia_semana.replace_strict(DIAS_SEMANA_ES).alias("dia_semana_nombre"),
    )


def calcular_densidad_historica(
    df: pl.DataFrame, ventanas_dias: tuple[int, ...] = (1, 7, 30)
) -> pl.DataFrame:
    """Añade ``densidad_hist_{n}d`` por ventana, sin fuga de información."""
    df = df.with_columns(pl.col("fecha_ocurrencia").dt.date().alias("fecha_dia"))
    claves_grupo = ["ciudad", "modalidad", "celda_x", "celda_y"]

    serie_diaria = (
        df.group_by(claves_grupo + ["fecha_dia"])
        .agg(pl.len().alias("conteo_dia"))
        .sort("fecha_dia")
    )

    for ventana in ventanas_dias:
        conteo_ventana = (
            serie_diaria.rolling(
                index_column="fecha_dia", period=f"{ventana}d", closed="left",
                group_by=claves_grupo,
            )
            .agg(pl.col("conteo_dia").sum().alias(f"densidad_hist_{ventana}d"))
        )
        df = df.join(
            conteo_ventana, on=claves_grupo + ["fecha_dia"], how="left",
        ).with_columns(pl.col(f"densidad_hist_{ventana}d").fill_null(0))

    return df


def construir_query_overpass(
    bbox: tuple[float, float, float, float], clave_tag: str, valor_tag: str,
    timeout_seg: int = 60,
) -> str:
    """Construye el texto de una consulta Overpass QL simple por bbox y tag."""
    lat_min, lon_min, lat_max, lon_max = bbox
    bbox_str = f"{lat_min},{lon_min},{lat_max},{lon_max}"
    return (
        f"[out:json][timeout:{timeout_seg}];"
        f'(node["{clave_tag}"="{valor_tag}"]({bbox_str});'
        f'way["{clave_tag}"="{valor_tag}"]({bbox_str});'
        f'relation["{clave_tag}"="{valor_tag}"]({bbox_str}););'
        "out center;"
    )


def parsear_respuesta_overpass(ruta_json) -> pl.DataFrame:
    """Parsea un JSON crudo de Overpass a ``pl.DataFrame`` (latitud/longitud)."""
    import json as _json

    with open(ruta_json, "r", encoding="utf-8") as f:
        datos = _json.load(f)

    filas = []
    for elemento in datos.get("elements", []):
        if elemento.get("type") == "node":
            lat, lon = elemento.get("lat"), elemento.get("lon")
        else:
            centro = elemento.get("center", {})
            lat, lon = centro.get("lat"), centro.get("lon")
        if lat is not None and lon is not None:
            filas.append({"latitud": lat, "longitud": lon})

    if not filas:
        return pl.DataFrame(schema={"latitud": pl.Float64, "longitud": pl.Float64})
    return pl.DataFrame(filas)


def calcular_distancia_a_poi_mas_cercano(
    df: pl.DataFrame, ciudad: str, pois: pl.DataFrame, nombre_columna: str
) -> pl.DataFrame:
    """Añade la distancia (metros) al POI más cercano de ``pois``."""
    from scipy.spatial import cKDTree

    if pois.height == 0:
        return df.with_columns(pl.lit(None, dtype=pl.Float64).alias(nombre_columna))

    epsg = EPSG_UTM_POR_CIUDAD[ciudad]
    transformador = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{epsg}", always_xy=True
    )
    x_poi, y_poi = transformador.transform(
        pois["longitud"].to_numpy(), pois["latitud"].to_numpy()
    )
    arbol = cKDTree(np.column_stack([x_poi, y_poi]))

    coords_delitos = df.select(["x_metros", "y_metros"]).to_numpy()
    distancias, _ = arbol.query(coords_delitos, k=1)

    return df.with_columns(pl.Series(nombre_columna, distancias))


# --------------------------------------------------------------------------- #
# PRECIPITACIÓN HORARIA: varios puntos por ciudad y vecino más cercano.
# Como con los POIs, los datos se descargan una vez en Colab y aquí solo se
# parsea el JSON local.
#
# Fuente: Open-Meteo Historical Weather API (archive-api.open-meteo.com), con
# reanálisis ERA5 interpolado a cualquier lat/lon; varios puntos por ciudad dan
# mejor resolución espacial que un único punto.
# --------------------------------------------------------------------------- #

# Puntos de consulta por ciudad: centro + 4 cuadrantes del área metropolitana
# (coordenadas aproximadas).
PUNTOS_CLIMA_POR_CIUDAD: dict[str, list[tuple[str, float, float]]] = {
    CIUDAD_LA: [
        ("LA_centro", 34.00, -118.45), ("LA_NE", 34.20, -118.20),
        ("LA_NO", 34.20, -118.65), ("LA_SE", 33.80, -118.20),
        ("LA_SO", 33.80, -118.65),
    ],
    CIUDAD_CHI: [
        ("CHI_centro", 41.85, -87.70), ("CHI_NE", 42.00, -87.60),
        ("CHI_NO", 42.00, -87.90), ("CHI_SE", 41.70, -87.60),
        ("CHI_SO", 41.70, -87.90),
    ],
    CIUDAD_NY: [
        ("NY_centro", 40.70, -73.95), ("NY_NE", 40.85, -73.80),
        ("NY_NO", 40.85, -74.15), ("NY_SE", 40.60, -73.80),
        ("NY_SO", 40.60, -74.15),
    ],
}


def parsear_clima_openmeteo(ruta_json, punto_id: str) -> pl.DataFrame:
    """Parsea un JSON crudo de Open-Meteo (ya descargado a disco) a
    ``pl.DataFrame`` con precipitación horaria.

    Parameters
    ----------
    ruta_json : str | Path
        Ruta al JSON descargado (ver notebook auxiliar de Colab).
    punto_id : str
        Identificador del punto de consulta (ej. "LA_centro"), para
        poder unir después con la asignación de vecino más cercano.

    Returns
    -------
    pl.DataFrame
        Columnas ``punto_id``, ``fecha_hora`` (Datetime), ``precipitacion_mm``.
    """
    import json as _json

    with open(ruta_json, "r", encoding="utf-8") as f:
        datos = _json.load(f)

    horario = datos["hourly"]
    return pl.DataFrame({
        "punto_id": punto_id,
        "fecha_hora": horario["time"],
        "precipitacion_mm": horario["precipitation"],
    }).with_columns(
        pl.col("fecha_hora").str.to_datetime("%Y-%m-%dT%H:%M")
    )


def asignar_punto_clima_mas_cercano(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Asigna a cada registro el ``punto_id`` climático geográficamente
    más cercano, de entre los definidos en ``PUNTOS_CLIMA_POR_CIUDAD``.

    Requiere que ``df`` ya tenga ``x_metros``/``y_metros``
    (``asignar_celda_espacial``).
    """
    from scipy.spatial import cKDTree

    puntos = PUNTOS_CLIMA_POR_CIUDAD[ciudad]
    ids_punto = [p[0] for p in puntos]
    lats = [p[1] for p in puntos]
    lons = [p[2] for p in puntos]

    epsg = EPSG_UTM_POR_CIUDAD[ciudad]
    transformador = pyproj.Transformer.from_crs(
        "EPSG:4326", f"EPSG:{epsg}", always_xy=True
    )
    x_puntos, y_puntos = transformador.transform(lons, lats)
    arbol = cKDTree(np.column_stack([x_puntos, y_puntos]))

    coords_delitos = df.select(["x_metros", "y_metros"]).to_numpy()
    _, indices = arbol.query(coords_delitos, k=1)
    ids_asignados = np.array(ids_punto)[indices]

    return df.with_columns(pl.Series("punto_id", ids_asignados))


def asignar_precipitacion(df: pl.DataFrame, clima: pl.DataFrame) -> pl.DataFrame:
    """Une precipitación horaria por punto climático asignado + hora del delito.

    Requiere que ``df`` ya tenga ``punto_id``
    (``asignar_punto_clima_mas_cercano``) y ``fecha_ocurrencia`` (Datetime).

    Parameters
    ----------
    df : pl.DataFrame
    clima : pl.DataFrame
        Concatenación de ``parsear_clima_openmeteo`` para todos los
        puntos de todas las ciudades (columnas ``punto_id``,
        ``fecha_hora``, ``precipitacion_mm``).

    Returns
    -------
    pl.DataFrame
        ``df`` con ``precipitacion_mm`` añadida. ``null`` si falta el
        dato para esa hora y punto; no se rellena con 0 (mismo criterio
        que la distancia a POIs).
    """
    df = df.with_columns(pl.col("fecha_ocurrencia").dt.truncate("1h").alias("fecha_hora"))
    return df.join(clima, on=["punto_id", "fecha_hora"], how="left")
