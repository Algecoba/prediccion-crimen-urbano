"""
Módulo de ingesta y armonización NIBRS para el proyecto de predicción
de riesgo de hurto, robo y atraco en Los Ángeles, Chicago y Nueva York.

El módulo no ejecuta nada por sí mismo: expone funciones puras,
orquestadas desde ``notebooks/01_ingesta_y_limpieza.ipynb``.

Fase del pipeline: Fase 2 (Ingesta y limpieza).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from pathlib import Path

import polars as pl

# --------------------------------------------------------------------------- #
# CONFIGURACIÓN Y CONSTANTES (sin magic numbers dispersos en el código)
# --------------------------------------------------------------------------- #

RANDOM_STATE: int = 42

# Modalidades delictivas armonizadas del proyecto.
MODALIDAD_HURTO = "hurto"
MODALIDAD_ROBO = "robo"
MODALIDAD_ATRACO = "atraco"

MODALIDADES_VALIDAS = (MODALIDAD_HURTO, MODALIDAD_ROBO, MODALIDAD_ATRACO)

CIUDAD_LA = "Los Angeles"
CIUDAD_CHI = "Chicago"
CIUDAD_NY = "Nueva York"

# Bounding box de plausibilidad geográfica por ciudad (lat_min, lon_min, lat_max, lon_max),
# amplio para cubrir el área metropolitana. Detecta errores de captura como un registro de
# Chicago en lat=36.62, lon=-91.69 (~700 km de distancia).
BBOX_VALIDO_POR_CIUDAD: dict[str, tuple[float, float, float, float]] = {
    CIUDAD_LA: (33.00, -119.00, 34.90, -117.50),
    CIUDAD_CHI: (41.40, -88.20, 42.30, -87.30),
    CIUDAD_NY: (40.30, -74.50, 41.10, -73.30),
}


@dataclass(frozen=True)
class ConfiguracionColumnas:
    """Nombres de columnas relevantes por dataset de origen.

    Parameters
    ----------
    columna_descripcion : str
        Columna que contiene el texto usado para clasificar la modalidad.
    columna_fecha : str
        Columna con la fecha de ocurrencia del hecho.
    columna_lat : str
        Columna de latitud.
    columna_lon : str
        Columna de longitud.
    formato_fecha : str
        Formato strftime explícito de la columna de fecha. Es
        obligatorio fijarlo por ciudad: ``str.to_datetime(strict=False)``
        sin formato infiere un único patrón para toda la serie y
        corrompe silenciosamente las fechas cuando los tres datasets
        mezclan ``MM/DD/YYYY`` (LAPD, NYPD) con timestamps con nombre de
        mes (LAPD) o con hora embebida (CPD).
    columna_hora : str | None
        Columna de texto con la hora de ocurrencia, cuando viene
        separada de la fecha (LAPD: ``TIME OCC``, militar sin
        separador; NYPD: ``CMPLNT_FR_TM``, ``HH:MM:SS``). ``None``
        cuando la hora ya viene embebida en la columna de fecha (CPD),
        en cuyo caso se deriva de ``fecha_ocurrencia`` ya parseada.
    """

    columna_descripcion: str
    columna_fecha: str
    columna_lat: str
    columna_lon: str
    formato_fecha: str
    columna_hora: str | None = None


# Mapeo de columnas fuente por ciudad. Se aísla aquí porque cada
# departamento de policía nombra sus campos de forma distinta.
CONFIG_COLUMNAS: dict[str, ConfiguracionColumnas] = {
    CIUDAD_LA: ConfiguracionColumnas(
        columna_descripcion="Crm Cd Desc",
        columna_fecha="DATE OCC",
        columna_lat="LAT",
        columna_lon="LON",
        # Formato real observado: "2022 Sep 25 12:00:00 AM"
        formato_fecha="%Y %b %d %I:%M:%S %p",
        columna_hora="TIME OCC",
    ),
    CIUDAD_CHI: ConfiguracionColumnas(
        columna_descripcion="Primary Type",
        columna_fecha="Date",
        columna_lat="Latitude",
        columna_lon="Longitude",
        # Formato real observado: "02/18/2017 09:10:00 AM"
        formato_fecha="%m/%d/%Y %I:%M:%S %p",
        columna_hora=None,  # la hora ya viene embebida en `Date`
    ),
    CIUDAD_NY: ConfiguracionColumnas(
        columna_descripcion="OFNS_DESC",
        columna_fecha="CMPLNT_FR_DT",
        columna_lat="Latitude",
        columna_lon="Longitude",
        # Formato real observado: "04/28/2008"
        formato_fecha="%m/%d/%Y",
        columna_hora="CMPLNT_FR_TM",
    ),
}


def extraer_hora_ocurrencia(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Añade ``hora_ocurrencia`` (entero 0-23), necesaria para la
    codificación cíclica horaria de la Fase 3.

    Debe llamarse después de ``parsear_fecha_ocurrencia`` cuando la
    ciudad no tiene columna de hora separada (CPD), pues en ese caso
    se deriva de ``fecha_ocurrencia`` ya parseada como Datetime.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame con las columnas originales de la ciudad todavía
        presentes (no debe haberse hecho ``select`` de columnas finales).
    ciudad : str
        Ciudad a procesar.

    Returns
    -------
    pl.DataFrame
        ``df`` con la columna adicional ``hora_ocurrencia`` (Int8).
    """
    columna_hora = CONFIG_COLUMNAS[ciudad].columna_hora

    if columna_hora is None:
        # CPD: la hora ya está embebida en `fecha_ocurrencia`.
        return df.with_columns(
            pl.col("fecha_ocurrencia").dt.hour().cast(pl.Int8).alias("hora_ocurrencia")
        )

    if ciudad == CIUDAD_LA:
        # "TIME OCC" es texto militar de 4 dígitos sin separador (ej. "1430",
        # o "800" si el cero a la izquierda se perdió al leer como texto).
        # zfill(4) normaliza antes de tomar los dos primeros caracteres.
        return df.with_columns(
            pl.col(columna_hora).cast(pl.Utf8).str.zfill(4).str.slice(0, 2)
            .cast(pl.Int8, strict=False)
            .alias("hora_ocurrencia")
        )

    if ciudad == CIUDAD_NY:
        # "CMPLNT_FR_TM" es texto "HH:MM:SS".
        return df.with_columns(
            pl.col(columna_hora).str.split(":").list.get(0)
            .cast(pl.Int8, strict=False)
            .alias("hora_ocurrencia")
        )

    raise ValueError(f"Ciudad no reconocida: {ciudad}")


def parsear_fecha_ocurrencia(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Convierte la columna de fecha cruda de ``ciudad`` a ``fecha_ocurrencia``.

    Usa el formato explícito por ciudad (ver ``ConfiguracionColumnas``)
    en lugar de inferencia automática, para evitar el bug de parseo
    silencioso al mezclar formatos de fecha entre datasets.
    """
    cfg = CONFIG_COLUMNAS[ciudad]
    return df.with_columns(
        pl.col(cfg.columna_fecha)
        .str.strptime(pl.Datetime, format=cfg.formato_fecha, strict=False)
        .alias("fecha_ocurrencia")
    )


# --------------------------------------------------------------------------- #
# CARGA
# --------------------------------------------------------------------------- #

def cargar_crimenes_ciudad(ruta_csv: Path, ciudad: str) -> pl.DataFrame:
    """Carga el CSV crudo de una ciudad y añade la columna ``ciudad``.

    Parameters
    ----------
    ruta_csv : Path
        Ruta al archivo CSV crudo (``data/raw/*.csv``).
    ciudad : str
        Uno de {"Los Angeles", "Chicago", "Nueva York"}.

    Returns
    -------
    pl.DataFrame
        Datos crudos con una columna adicional ``ciudad``.

    Raises
    ------
    ValueError
        Si ``ciudad`` no está en ``CONFIG_COLUMNAS``.
    """
    if ciudad not in CONFIG_COLUMNAS:
        raise ValueError(
            f"Ciudad '{ciudad}' no reconocida. Use una de: "
            f"{list(CONFIG_COLUMNAS.keys())}"
        )

    # infer_schema_length alto: los CSV policiales suelen mezclar tipos
    # en columnas que a simple vista parecen numéricas (p. ej. códigos).
    df = pl.read_csv(ruta_csv, infer_schema_length=10_000, ignore_errors=True)
    return df.with_columns(pl.lit(ciudad).alias("ciudad"))


# --------------------------------------------------------------------------- #
# ARMONIZACIÓN NIBRS -> MODALIDAD DEL PROYECTO
#
# Expresiones nativas de Polars (vectorizadas), no `map_elements` fila por fila:
# con 8-10 millones de registros (CPD, NYPD) un callback por fila es órdenes de
# magnitud más lento.
# --------------------------------------------------------------------------- #

def _expresion_modalidad_la(columna: str) -> pl.Expr:
    """Expresión vectorizada de clasificación para LAPD (`Crm Cd Desc`).

    Notes
    -----
    `Crm Cd Desc` no es un vocabulario controlado pequeño: hay categorías
    de hurto sin la palabra "THEFT". Identificadas con la auditoría de
    cobertura (``auditar_categorias_excluidas``):

    - "PICKPOCKET" (3,756 registros) y "PURSE SNATCHING" (128 registros):
      sustracción sin confrontación directa; hurto según el proyecto y la
      taxonomía UCR/NIBRS Parte I.
    - "BIKE - STOLEN" (8,197 registros): se incluye como hurto (decisión de
      alcance, 2026-09-08), ya que una bicicleta no es un vehículo motorizado.
    """
    desc = pl.col(columna).str.to_uppercase()
    return (
        pl.when(desc.str.contains("ROBBERY"))
        .then(pl.lit(MODALIDAD_ATRACO))
        .when(desc.str.contains("BURGLARY"))
        .then(pl.lit(MODALIDAD_ROBO))
        .when(
            (desc.str.contains("THEFT") & ~desc.str.contains("VEHICLE"))
            | desc.str.contains("PICKPOCKET")
            | desc.str.contains("PURSE SNATCHING")
            | desc.str.contains("BIKE - STOLEN")
        )
        .then(pl.lit(MODALIDAD_HURTO))
        .otherwise(None)
    )


def _expresion_modalidad_chicago(columna: str) -> pl.Expr:
    """Expresión vectorizada de clasificación para CPD (`Primary Type`)."""
    tipo = pl.col(columna).str.to_uppercase().str.strip_chars()
    return (
        pl.when(tipo == "THEFT").then(pl.lit(MODALIDAD_HURTO))
        .when(tipo == "BURGLARY").then(pl.lit(MODALIDAD_ROBO))
        .when(tipo == "ROBBERY").then(pl.lit(MODALIDAD_ATRACO))
        .otherwise(None)
    )


def _expresion_modalidad_nyc(columna: str) -> pl.Expr:
    """Expresión vectorizada de clasificación para NYPD (`OFNS_DESC`)."""
    ofns = pl.col(columna).str.to_uppercase().str.strip_chars()
    return (
        pl.when(ofns.is_in(["PETIT LARCENY", "GRAND LARCENY"]))
        .then(pl.lit(MODALIDAD_HURTO))
        .when(ofns.is_in(["BURGLARY", "GRAND LARCENY OF MOTOR VEHICLE"]))
        .then(pl.lit(MODALIDAD_ROBO))
        .when(ofns == "ROBBERY")
        .then(pl.lit(MODALIDAD_ATRACO))
        .otherwise(None)
    )


_EXPRESIONES_POR_CIUDAD = {
    CIUDAD_LA: _expresion_modalidad_la,
    CIUDAD_CHI: _expresion_modalidad_chicago,
    CIUDAD_NY: _expresion_modalidad_nyc,
}


def armonizar_modalidad(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Añade la columna ``modalidad`` armonizada y filtra registros sin match.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame crudo con la columna de descripción original de la ciudad.
    ciudad : str
        Ciudad a la que pertenece ``df``.

    Returns
    -------
    pl.DataFrame
        Subconjunto de ``df`` restringido a hurto/robo/atraco, con la
        columna ``modalidad`` añadida.
    """
    columna_desc = CONFIG_COLUMNAS[ciudad].columna_descripcion
    construir_expresion = _EXPRESIONES_POR_CIUDAD[ciudad]

    df = df.with_columns(construir_expresion(columna_desc).alias("modalidad"))
    return df.filter(pl.col("modalidad").is_in(MODALIDADES_VALIDAS))


# --------------------------------------------------------------------------- #
# LIMPIEZA DE COORDENADAS
# --------------------------------------------------------------------------- #

def filtrar_coordenadas_validas(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Excluye registros con coordenadas inválidas según la regla de cada ciudad.

    Reglas del proyecto:
        - LAPD: excluir LAT == 0 OR LON == 0.
        - CPD / NYPD: excluir Latitude o Longitude nulas.

    Notes
    -----
    Los CSV de origen traen ``LAT``/``LON`` con coma como separador decimal
    (p. ej. ``"33,9851"``); un ``cast(Float64)`` directo produce ``null`` en
    todas las filas, por lo que el separador se normaliza antes del cast.
    ``strict=False`` convierte en ``null`` cualquier otro valor no numérico.

    En las tres ciudades se aplican además dos reglas:

    1. Excluir ``(0, 0)``, centinela de coordenada faltante (documentado
       para LAPD y observado también en NYPD).
    2. Excluir coordenadas fuera de ``BBOX_VALIDO_POR_CIUDAD``.
    """
    cfg = CONFIG_COLUMNAS[ciudad]
    lat, lon = cfg.columna_lat, cfg.columna_lon

    df = df.with_columns(
        pl.col(lat).str.replace(",", ".", literal=True)
        .cast(pl.Float64, strict=False).alias(lat),
        pl.col(lon).str.replace(",", ".", literal=True)
        .cast(pl.Float64, strict=False).alias(lon),
    )

    lat_min, lon_min, lat_max, lon_max = BBOX_VALIDO_POR_CIUDAD[ciudad]
    condicion_valida = (
        pl.col(lat).is_not_null()
        & pl.col(lon).is_not_null()
        & ~((pl.col(lat) == 0) & (pl.col(lon) == 0))
        & pl.col(lat).is_between(lat_min, lat_max)
        & pl.col(lon).is_between(lon_min, lon_max)
    )

    return df.filter(condicion_valida).rename({lat: "latitud", lon: "longitud"})


# --------------------------------------------------------------------------- #
# ORQUESTACIÓN DE UNA CIUDAD Y REPORTE DE CALIDAD
# --------------------------------------------------------------------------- #

def procesar_ciudad(ruta_csv: Path, ciudad: str) -> tuple[pl.DataFrame, dict]:
    """Ejecuta carga -> armonización -> limpieza de coordenadas para una ciudad.

    Returns
    -------
    tuple[pl.DataFrame, dict]
        DataFrame procesado y diccionario con métricas de calidad de datos
        (conteos por etapa), para trazabilidad y para el reporte guardado
        en ``outputs/``.
    """
    df_crudo = cargar_crimenes_ciudad(ruta_csv, ciudad)
    n_crudo = df_crudo.height

    df_armonizado = armonizar_modalidad(df_crudo, ciudad)
    n_armonizado = df_armonizado.height

    df_limpio = filtrar_coordenadas_validas(df_armonizado, ciudad)
    n_limpio = df_limpio.height

    metricas = {
        "ciudad": ciudad,
        "registros_crudos": n_crudo,
        "registros_tras_armonizacion_nibrs": n_armonizado,
        "registros_coordenadas_validas": n_limpio,
        "pct_descartado_armonizacion": round(
            100 * (1 - n_armonizado / n_crudo), 2
        ) if n_crudo else None,
        "pct_descartado_coordenadas": round(
            100 * (1 - n_limpio / n_armonizado), 2
        ) if n_armonizado else None,
    }
    return df_limpio, metricas


# --------------------------------------------------------------------------- #
# AUDITORÍA DE COBERTURA
#
# Detecta categorías excluidas por el clasificador que podrían corresponder a
# hurto/robo/atraco. Relevante sobre todo para LAPD, que se clasifica por
# coincidencia parcial de texto (`contains`); CPD y NYPD usan catálogos fijos.
# --------------------------------------------------------------------------- #

def auditar_categorias_excluidas(
    ruta_csv: Path, ciudad: str, top_n: int = 30
) -> pl.DataFrame:
    """Lista las categorías de descripción excluidas por el clasificador,
    ordenadas por frecuencia, para inspección manual.

    Parameters
    ----------
    ruta_csv : Path
        Ruta al CSV crudo de la ciudad.
    ciudad : str
        Ciudad a auditar.
    top_n : int, default 30
        Número de categorías excluidas más frecuentes a devolver.

    Returns
    -------
    pl.DataFrame
        Columnas: la descripción original y su frecuencia (``n``),
        restringido a las categorías que el clasificador no asignó a
        ninguna modalidad (hurto/robo/atraco), para revisión manual.
    """
    columna_desc = CONFIG_COLUMNAS[ciudad].columna_descripcion
    construir_expresion = _EXPRESIONES_POR_CIUDAD[ciudad]

    df = pl.read_csv(ruta_csv, infer_schema_length=10_000, ignore_errors=True)
    df = df.with_columns(construir_expresion(columna_desc).alias("modalidad"))

    return (
        df.filter(pl.col("modalidad").is_null())
        .group_by(columna_desc)
        .len()
        .sort("len", descending=True)
        .head(top_n)
        .rename({"len": "n_registros", columna_desc: "descripcion_excluida"})
    )
