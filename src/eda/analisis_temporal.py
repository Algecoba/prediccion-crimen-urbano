"""
Módulo de análisis exploratorio temporal (Fase 3, notebook
``03_eda_temporal.ipynb``) para el proyecto de predicción de riesgo de
hurto, robo y atraco en Los Ángeles, Chicago y Nueva York.

Contiene funciones de transformación reutilizables (serie diaria completa,
descomposición STL). La visualización se hace en el notebook.
"""

from __future__ import annotations

import polars as pl
from statsmodels.tsa.seasonal import STL, DecomposeResult


def agregar_serie_diaria_completa(
    df: pl.DataFrame, ciudad: str, modalidad: str | None = None
) -> pl.DataFrame:
    """Construye una serie diaria de conteos, con todos los días del
    rango presentes (rellenando con 0 los días sin delitos).

    STL requiere una serie regularmente espaciada y sin huecos, a diferencia
    de la agregación dispersa usada en la Fase 2 para los rezagos.

    Parameters
    ----------
    df : pl.DataFrame
        Debe contener ``ciudad``, ``fecha_ocurrencia`` (Datetime) y,
        si se filtra por modalidad, ``modalidad``.
    ciudad : str
        Ciudad a la que restringir la serie.
    modalidad : str | None, default None
        Si se especifica, restringe además a esa modalidad
        (hurto/robo/atraco). Si es ``None``, agrega las tres.

    Returns
    -------
    pl.DataFrame
        Columnas ``fecha_dia`` (Date) y ``conteo`` (u32), una fila por
        cada día calendario entre el mínimo y máximo del subconjunto,
        sin huecos.
    """
    subset = df.filter(pl.col("ciudad") == ciudad)
    if modalidad is not None:
        subset = subset.filter(pl.col("modalidad") == modalidad)

    if subset.height == 0:
        raise ValueError(f"Sin registros para ciudad={ciudad!r}, modalidad={modalidad!r}.")

    conteo_disperso = (
        subset.with_columns(pl.col("fecha_ocurrencia").dt.date().alias("fecha_dia"))
        .group_by("fecha_dia")
        .agg(pl.len().alias("conteo"))
    )

    fecha_min = conteo_disperso["fecha_dia"].min()
    fecha_max = conteo_disperso["fecha_dia"].max()
    rango_completo = pl.DataFrame({
        "fecha_dia": pl.date_range(fecha_min, fecha_max, interval="1d", eager=True)
    })

    return (
        rango_completo.join(conteo_disperso, on="fecha_dia", how="left")
        .with_columns(pl.col("conteo").fill_null(0))
        .sort("fecha_dia")
    )


def aplicar_descomposicion_stl(
    serie: pl.DataFrame, columna_valor: str = "conteo", periodo: int = 7,
    robusta: bool = True,
) -> pl.DataFrame:
    """Aplica descomposición STL (tendencia + estacionalidad + residuo).

    Parameters
    ----------
    serie : pl.DataFrame
        Salida de ``agregar_serie_diaria_completa`` (o cualquier serie
        con la misma estructura: una fila por período regular, sin
        huecos).
    columna_valor : str, default "conteo"
        Columna a descomponer.
    periodo : int, default 7
        Periodicidad estacional esperada, en número de observaciones.
        7 para estacionalidad semanal sobre datos diarios; usar un
        valor mayor (p. ej. ~365) para explorar estacionalidad anual,
        con precaución: STL necesita al menos 2 períodos completos de
        datos para ese ciclo.
    robusta : bool, default True
        Usa la variante robusta de STL (menos sensible a outliers
        puntuales, como un día con un pico atípico de delitos).

    Returns
    -------
    pl.DataFrame
        ``serie`` con tres columnas nuevas: ``tendencia``,
        ``estacional``, ``residuo``.

    Raises
    ------
    ValueError
        Si la serie tiene menos de ``2 * periodo`` observaciones:
        STL no puede estimar un componente estacional confiable con
        menos de dos ciclos completos.
    """
    if serie.height < 2 * periodo:
        raise ValueError(
            f"La serie tiene {serie.height} observaciones; STL con "
            f"periodo={periodo} necesita al menos {2 * periodo}."
        )

    valores = serie[columna_valor].to_numpy()
    resultado: DecomposeResult = STL(valores, period=periodo, robust=robusta).fit()

    return serie.with_columns(
        pl.Series("tendencia", resultado.trend),
        pl.Series("estacional", resultado.seasonal),
        pl.Series("residuo", resultado.resid),
    )
