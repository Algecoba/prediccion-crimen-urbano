"""Figura 5 de la tesis: descomposición STL de tres combinaciones ciudad x modalidad.

Filas: serie original (conteo diario) | tendencia | estacionalidad | residuo.
Columnas: las tres combinaciones elegidas (parámetro ``COMBINACIONES``).

El periodo STL es 7 (estacionalidad semanal sobre datos diarios), no anual,
lo que se indica en el pie de figura. Reutiliza ``eda.analisis_temporal`` para que
la descomposición sea idéntica a la del notebook 03 (STL robusto, periodo 7).

Uso:
    python figura05_stl.py RUTA_PARQUET [DIR_SALIDA]
o desde Colab:
    sys.path.insert(0, str(RUTA_PROYECTO / "src"))                 # para `eda.*`
    sys.path.insert(0, str(RUTA_PROYECTO / "src/visualization"))
    from figura05_stl import generar_figura05
El parquet debe tener: ciudad, modalidad, fecha_ocurrencia (Datetime).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.append(str(Path(__file__).resolve().parents[1]))       # .../src
from eda.analisis_temporal import agregar_serie_diaria_completa, aplicar_descomposicion_stl

# Elegidas por los extremos y el punto medio de la tabla de fuerzas del notebook 03
# (tendencia / estacionalidad): NY hurto (0,779 / 0,527, máximo), LA hurto (0,256 / 0,051,
# mínimo) y Chicago atraco (0,466 / 0,230, intermedio). LA robo/atraco llevan el recorte
# a 2024-04-30 (UCR->NIBRS).
COMBINACIONES = [("Nueva York", "hurto"), ("Los Angeles", "hurto"), ("Chicago", "atraco")]
ETIQ_CIUDAD = {"Los Angeles": "Los Ángeles", "Chicago": "Chicago", "Nueva York": "Nueva York"}
PERIODO = 7
COLOR = "#2a73d4"


def fuerzas(d: pl.DataFrame) -> tuple[float, float]:
    """Fuerza de tendencia y estacionalidad (misma fórmula que el notebook 03)."""
    r = d["residuo"].to_numpy()
    ft = max(0.0, 1 - np.var(r) / np.var((d["tendencia"] + d["residuo"]).to_numpy()))
    fs = max(0.0, 1 - np.var(r) / np.var((d["estacional"] + d["residuo"]).to_numpy()))
    return ft, fs


def generar_figura05(ruta_parquet, dir_salida=".", combinaciones=COMBINACIONES) -> dict:
    dir_salida = Path(dir_salida); dir_salida.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(ruta_parquet, columns=["ciudad", "modalidad", "fecha_ocurrencia"])

    res = {}
    for c, m in combinaciones:
        serie = agregar_serie_diaria_completa(df, c, m)
        res[(c, m)] = aplicar_descomposicion_stl(serie, periodo=PERIODO)   # robusta por defecto

    filas = ("Serie original\n(conteo diario)", "Tendencia", "Estacionalidad\n(semanal)", "Residuo")
    cols = ("conteo", "tendencia", "estacional", "residuo")
    with plt.rc_context({"axes.grid": False}):
        fig, ejes = plt.subplots(4, len(combinaciones), figsize=(4.6 * len(combinaciones), 8.6),
                                 dpi=300, sharex="col")
        resumen = []
        for j, (c, m) in enumerate(combinaciones):
            d = res[(c, m)]
            f = d["fecha_dia"].to_numpy()
            ft, fs = fuerzas(d)
            resumen.append((c, m, round(ft, 3), round(fs, 3), d.height))
            for i, col in enumerate(cols):
                ax = ejes[i, j]
                y = d[col].to_numpy()
                if col == "residuo":
                    ax.vlines(f, 0, y, color=COLOR, linewidth=0.4, alpha=0.8)
                    ax.axhline(0, color="#888", linewidth=0.6)
                else:
                    ax.plot(f, y, color=COLOR, linewidth=0.7 if col != "tendencia" else 1.4)
                for s in ("top", "right"):
                    ax.spines[s].set_visible(False)
                ax.grid(axis="y", color="#e5e5e5", linewidth=0.5); ax.set_axisbelow(True)
                if j == 0:
                    ax.set_ylabel(filas[i], fontsize=9)
                ax.tick_params(labelsize=8)
            ejes[0, j].set_title(f"{ETIQ_CIUDAD[c]} · {m}\nF_tendencia = {ft:.2f} · F_estacional = {fs:.2f}",
                                 fontsize=10, loc="left")
            ejes[3, j].tick_params(axis="x", rotation=30)
        fig.align_ylabels(ejes[:, 0])
        fig.tight_layout()
        for ext in ("png", "pdf"):
            fig.savefig(dir_salida / f"fig05_stl.{ext}", bbox_inches="tight")
        plt.close(fig)

    pl.DataFrame(resumen, schema=["ciudad", "modalidad", "fuerza_tendencia", "fuerza_estacional", "n_dias"],
                 orient="row").write_csv(dir_salida / "fig05_stl_resumen.csv")
    for r in resumen:
        print(r)
    return {"resumen": resumen}


if __name__ == "__main__":
    generar_figura05(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outputs/figuras")
