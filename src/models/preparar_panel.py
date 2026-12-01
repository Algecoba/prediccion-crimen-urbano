"""
Módulo de construcción del dataset panel (Fase 4, notebook
``06_modelo_rf.ipynb``) para el proyecto de predicción de riesgo de
hurto, robo y atraco en Los Ángeles, Chicago y Nueva York.

Transforma el dataset de incidentes (una fila por delito, notebooks 01-02)
en un dataset panel (una fila por celda x franja horaria x día x modalidad,
incluidas las combinaciones sin delitos), unidad de análisis de un modelo
de riesgo evaluable con PAI/PEI.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import polars as pl

FRANJAS_HORARIAS: dict[str, tuple[int, int]] = {
    "madrugada": (0, 5),
    "manana": (6, 11),
    "tarde": (12, 17),
    "noche": (18, 23),
}


def asignar_franja_horaria(df: pl.DataFrame) -> pl.DataFrame:
    """Añade la columna ``franja`` (madrugada/manana/tarde/noche) a
    partir de ``hora_ocurrencia`` (0-23).
    """
    return df.with_columns(
        pl.when(pl.col("hora_ocurrencia").is_between(0, 5))
        .then(pl.lit("madrugada"))
        .when(pl.col("hora_ocurrencia").is_between(6, 11))
        .then(pl.lit("manana"))
        .when(pl.col("hora_ocurrencia").is_between(12, 17))
        .then(pl.lit("tarde"))
        .otherwise(pl.lit("noche"))
        .alias("franja")
    )


def construir_grilla_celdas_activas(df: pl.DataFrame, ciudad: str) -> pl.DataFrame:
    """Devuelve las celdas (``celda_x``, ``celda_y``) que alguna vez
    registraron al menos un delito de cualquier modalidad en ``ciudad``.

    Define la exposición del panel: se excluyen celdas sin ningún incidente
    histórico (p. ej. un lago) y se incluyen las que tienen actividad en
    alguna modalidad, aunque no en todas.
    """
    return (
        df.filter(pl.col("ciudad") == ciudad)
        .select(["celda_x", "celda_y"])
        .unique()
        .sort(["celda_x", "celda_y"])
    )


def construir_panel_celda_franja_dia(
    df_incidentes: pl.DataFrame,
    ciudad: str,
    modalidad: str,
    celdas_activas: pl.DataFrame,
    fecha_inicio: str | date,
    fecha_fin: str | date,
) -> pl.DataFrame:
    """Construye el panel completo celda x franja x día para una
    combinación (ciudad, modalidad), con conteo=0 explícito en las
    combinaciones sin incidentes.

    Parameters
    ----------
    df_incidentes : pl.DataFrame
        Dataset de incidentes (una fila por delito), con ``franja`` ya
        asignada (ver ``asignar_franja_horaria``).
    ciudad : str
    modalidad : str
    celdas_activas : pl.DataFrame
        Salida de ``construir_grilla_celdas_activas`` para esta ciudad
        (la exposición es por ciudad, no por modalidad: una celda con solo
        `robo` histórico aparece con `conteo=0` en el panel de `atraco`).
    fecha_inicio, fecha_fin : str | date
        Rango de fechas a incluir. Debe respetar el rango válido de la
        combinación (p. ej. Los Ángeles robo/atraco: 2021-01-01 a 2024-04-30,
        notebook 01); de lo contrario se generarían ceros falsos en meses
        sin datos.

    Returns
    -------
    pl.DataFrame
        Columnas: ``celda_x``, ``celda_y``, ``fecha_dia``, ``franja``,
        ``conteo`` (entero, incluye ceros explícitos), ``ocurre``
        (booleano, ``conteo > 0``).
    """
    if isinstance(fecha_inicio, str):
        fecha_inicio = datetime.strptime(fecha_inicio, "%Y-%m-%d").date()
    if isinstance(fecha_fin, str):
        fecha_fin = datetime.strptime(fecha_fin, "%Y-%m-%d").date()

    rango_fechas = pl.DataFrame({
        "fecha_dia": pl.date_range(fecha_inicio, fecha_fin, interval="1d", eager=True)
    })
    franjas = pl.DataFrame({"franja": list(FRANJAS_HORARIAS.keys())})

    # Cross join de todas las combinaciones celda x fecha x franja (paso costoso;
    # se procesa una combinación ciudad-modalidad a la vez).
    esqueleto = celdas_activas.join(rango_fechas, how="cross").join(franjas, how="cross")

    conteo_real = (
        df_incidentes.filter(
            (pl.col("ciudad") == ciudad) & (pl.col("modalidad") == modalidad)
        )
        .with_columns(pl.col("fecha_ocurrencia").dt.date().alias("fecha_dia"))
        .group_by(["celda_x", "celda_y", "fecha_dia", "franja"])
        .agg(pl.len().alias("conteo"))
    )

    panel = (
        esqueleto.join(conteo_real, on=["celda_x", "celda_y", "fecha_dia", "franja"], how="left")
        .with_columns(pl.col("conteo").fill_null(0))
        .with_columns((pl.col("conteo") > 0).alias("ocurre"))
    )

    return panel


# --------------------------------------------------------------------------- #
# FEATURES A NIVEL CELDA-FRANJA-DÍA
# --------------------------------------------------------------------------- #

HORA_INICIO_FRANJA: dict[str, int] = {
    "madrugada": 0, "manana": 6, "tarde": 12, "noche": 18,
}


def agregar_timestamp_franja(panel: pl.DataFrame) -> pl.DataFrame:
    """Añade ``timestamp_franja``: un Datetime real combinando
    ``fecha_dia`` + la hora de inicio de ``franja``.

    Necesario para poder aplicar ``.rolling()`` temporal (que exige una
    columna de tiempo real, no una categoría) al calcular densidad
    histórica a esta resolución.
    """
    return panel.with_columns(
        (
            pl.col("fecha_dia").cast(pl.Datetime)
            + pl.duration(hours=pl.col("franja").replace_strict(HORA_INICIO_FRANJA))
        ).alias("timestamp_franja")
    )


def calcular_densidad_historica_panel(
    panel: pl.DataFrame, ventanas_horas: tuple[int, ...] = (24, 168, 720)
) -> pl.DataFrame:
    """Añade ``densidad_hist_{n}h`` por cada ventana en ``ventanas_horas``,
    sin fuga de información (ventana estrictamente anterior a la propia
    franja del registro).

    El panel es denso y cada fila es única por (celda_x, celda_y,
    timestamp_franja), por lo que el resultado de ``.rolling()`` se
    reincorpora con un join por esas claves, sin depender del orden.

    Parameters
    ----------
    panel : pl.DataFrame
        Salida de ``construir_panel_celda_franja_dia`` +
        ``agregar_timestamp_franja``.
    ventanas_horas : tuple[int, ...], default (24, 168, 720)
        1, 7 y 30 días expresados en horas (las ventanas del notebook 02,
        a resolución de franja).

    Returns
    -------
    pl.DataFrame
        ``panel`` con una columna ``densidad_hist_{n}h`` por ventana.
    """
    claves_grupo = ["celda_x", "celda_y"]
    panel_ordenado = panel.sort("timestamp_franja")

    for horas in ventanas_horas:
        conteo_ventana = (
            panel_ordenado.rolling(
                index_column="timestamp_franja", period=f"{horas}h", closed="left",
                group_by=claves_grupo,
            )
            .agg(pl.col("conteo").sum().alias(f"densidad_hist_{horas}h"))
        )
        panel_ordenado = panel_ordenado.join(
            conteo_ventana,
            on=claves_grupo + ["timestamp_franja"],
            how="left",
        ).with_columns(pl.col(f"densidad_hist_{horas}h").fill_null(0))

    return panel_ordenado


def calcular_centroide_celdas(
    celdas_activas: pl.DataFrame, tam_celda_m: int
) -> pl.DataFrame:
    """Calcula el centroide en metros (x_metros, y_metros) de cada
    celda a partir de sus índices enteros (celda_x, celda_y).

    El panel trabaja a nivel de celda, por lo que la distancia a POI se
    calcula desde el centro de la celda y no desde cada delito (notebook 02).
    """
    return celdas_activas.with_columns(
        (pl.col("celda_x") * tam_celda_m + tam_celda_m / 2).alias("x_metros"),
        (pl.col("celda_y") * tam_celda_m + tam_celda_m / 2).alias("y_metros"),
    )


def agregar_ciclos_temporales_panel(panel: pl.DataFrame) -> pl.DataFrame:
    """Añade codificación cíclica de día de la semana y mes (a partir
    de ``fecha_dia``) y codificación one-hot de ``franja``.

    ``franja`` tiene solo 4 categorías, por lo que se usa one-hot en lugar
    de seno/coseno (codificación estándar de baja cardinalidad para árboles).
    """
    import math

    dia_semana = pl.col("fecha_dia").dt.weekday()
    mes = pl.col("fecha_dia").dt.month()
    dos_pi = 2 * math.pi

    panel = panel.with_columns(
        (dos_pi * (dia_semana - 1) / 7).sin().alias("dia_semana_sin"),
        (dos_pi * (dia_semana - 1) / 7).cos().alias("dia_semana_cos"),
        (dos_pi * (mes - 1) / 12).sin().alias("mes_sin"),
        (dos_pi * (mes - 1) / 12).cos().alias("mes_cos"),
    )

    for nombre_franja in FRANJAS_HORARIAS:
        panel = panel.with_columns(
            (pl.col("franja") == nombre_franja).alias(f"franja_{nombre_franja}")
        )

    return panel


def agregar_precipitacion_panel(
    panel: pl.DataFrame, clima_horario: pl.DataFrame, punto_id_por_celda: pl.DataFrame
) -> pl.DataFrame:
    """Añade ``precipitacion_mm`` promedio de la franja (6h) al panel.

    Parameters
    ----------
    panel : pl.DataFrame
        Debe tener ``celda_x``, ``celda_y``, ``fecha_dia``, ``franja``.
    clima_horario : pl.DataFrame
        Salida de ``parsear_clima_openmeteo`` concatenada (columnas
        ``punto_id``, ``fecha_hora``, ``precipitacion_mm``), de
        ``ingenieria_caracteristicas.py``.
    punto_id_por_celda : pl.DataFrame
        Columnas ``celda_x``, ``celda_y``, ``punto_id``: punto climático
        más cercano por celda (no por incidente, como en el notebook 02).
    """
    clima_por_franja = clima_horario.with_columns(
        pl.col("fecha_hora").dt.date().alias("fecha_dia"),
        pl.col("fecha_hora").dt.hour().alias("hora"),
    ).with_columns(
        pl.when(pl.col("hora").is_between(0, 5)).then(pl.lit("madrugada"))
        .when(pl.col("hora").is_between(6, 11)).then(pl.lit("manana"))
        .when(pl.col("hora").is_between(12, 17)).then(pl.lit("tarde"))
        .otherwise(pl.lit("noche"))
        .alias("franja")
    ).group_by(["punto_id", "fecha_dia", "franja"]).agg(
        pl.col("precipitacion_mm").mean().alias("precipitacion_mm")
    )

    panel = panel.join(punto_id_por_celda, on=["celda_x", "celda_y"], how="left")
    return panel.join(
        clima_por_franja, on=["punto_id", "fecha_dia", "franja"], how="left"
    )
