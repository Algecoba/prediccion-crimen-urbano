"""Figura 4 de la tesis: mapas de calor hora del día x día de la semana,
nueve combinaciones ciudad x modalidad.

Valor de cada celda = índice de densidad relativa: (incidentes de la celda /
incidentes del panel) x 168. Un valor de 1,0 equivale a una distribución
uniforme; 2,0 significa el doble de lo esperado bajo uniformidad. Normalizar
por panel permite comparar patrones entre combinaciones de volúmenes muy
distintos (Nueva York hurto vs. Los Ángeles atraco), con una escala de color común.

Uso:  python figura04_heatmaps_hora_dia.py RUTA_PARQUET [DIR_SALIDA]
El parquet debe tener: ciudad, modalidad, hora_ocurrencia, dia_semana_nombre
(salida del notebook 02, carpeta data/features). Lee solo esas 4 columnas.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

CIUDADES = ["Los Angeles", "Chicago", "Nueva York"]
ETIQ_CIUDAD = {"Los Angeles": "Los Ángeles", "Chicago": "Chicago", "Nueva York": "Nueva York"}
MODALIDADES = ["hurto", "robo", "atraco"]
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]
DIAS_ABR = ["Lun", "Mar", "Mié", "Jue", "Vie", "Sáb", "Dom"]


def matriz_panel(df: pl.DataFrame, ciudad: str, modalidad: str) -> np.ndarray:
    """Matriz 7x24 (día x hora) de conteos, con ceros explícitos."""
    sub = (df.filter((pl.col("ciudad") == ciudad) & (pl.col("modalidad") == modalidad))
             .group_by(["dia_semana_nombre", "hora_ocurrencia"]).len())
    m = np.zeros((7, 24))
    for d, h, n in sub.iter_rows():
        if d in DIAS and h is not None and 0 <= h < 24:
            m[DIAS.index(d), int(h)] = n
    return m


HORAS_HEAPING = (0, 12)   # picos artificiales documentados en el notebook 03


def _dibujar(indices: dict, base: Path, enmascarar: tuple) -> None:
    """Dibuja la cuadrícula 3x3. ``enmascarar``: horas que se pintan en gris (NaN)."""
    datos = {}
    for k, idx in indices.items():
        m = idx.copy()
        for h in enmascarar:
            m[:, h] = np.nan
        datos[k] = m
    # Escala común: percentil 99 de las celdas visibles de todos los paneles (un pico
    # aislado no aplasta el resto; lo que lo excede se satura y se declara en el pie).
    vmax = float(np.nanpercentile(np.concatenate([v.ravel() for v in datos.values()]), 99))
    cmap = plt.get_cmap("viridis").copy(); cmap.set_bad("#d9d9d9")

    with plt.rc_context({"axes.grid": False}):       # evita que un estilo previo (seaborn whitegrid) raye el mapa
        fig, ejes = plt.subplots(3, 3, figsize=(13, 8.4), dpi=300, sharex=True, sharey=True)
        for i, c in enumerate(CIUDADES):
            for j, mo in enumerate(MODALIDADES):
                ax = ejes[i, j]
                im = ax.imshow(datos[(c, mo)], aspect="auto", cmap=cmap, vmin=0, vmax=vmax,
                               interpolation="nearest")
                ax.grid(False)
                ax.set_xticks(range(0, 24, 3)); ax.set_yticks(range(7))
                ax.set_yticklabels(DIAS_ABR, fontsize=8); ax.tick_params(axis="x", labelsize=8)
                ax.set_title(f"{ETIQ_CIUDAD[c]} · {mo}", fontsize=10, loc="left")
                if i == 2:
                    ax.set_xlabel("Hora del día", fontsize=9)
        cb = fig.colorbar(im, ax=ejes, shrink=0.8, pad=0.015, extend="max")
        cb.set_label("Densidad relativa (1 = distribución uniforme)", fontsize=9)
        for ext in ("png", "pdf"):
            fig.savefig(f"{base}.{ext}", bbox_inches="tight")
        plt.close(fig)
    print(f"{base.name}: vmax (p99) = {vmax:.2f}; horas enmascaradas = {list(enmascarar)}")


def generar_figura04(ruta_parquet, dir_salida=".") -> dict:
    """Genera la figura completa y una variante con las horas 0 y 12 enmascaradas (time-heaping)."""
    dir_salida = Path(dir_salida); dir_salida.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(ruta_parquet, columns=["ciudad", "modalidad", "hora_ocurrencia", "dia_semana_nombre"])

    indices, filas_csv = {}, []
    for c in CIUDADES:
        for mo in MODALIDADES:
            m = matriz_panel(df, c, mo)
            total = m.sum()
            idx = m / total * m.size if total > 0 else m
            indices[(c, mo)] = idx
            for i, d in enumerate(DIAS):
                for h in range(24):
                    filas_csv.append((c, mo, d, h, int(m[i, h]), float(idx[i, h])))
    pl.DataFrame(filas_csv, schema=["ciudad", "modalidad", "dia", "hora", "n", "indice_densidad"],
                 orient="row").write_csv(dir_salida / "fig04_heatmaps_datos.csv")

    for sufijo, enmascarar in (("", ()), ("_sin_heaping", HORAS_HEAPING)):
        _dibujar(indices, dir_salida / f"fig04_heatmaps_hora_dia{sufijo}", enmascarar)

    # Diagnóstico de time-heaping: cuánto exceden las horas 0 y 12 a su vecindad.
    print("Cociente hora 0 y hora 12 vs. mediana de horas vecinas (±3 h), por panel; >1,5 sugiere time-heaping:")
    for (c, mo), idx in indices.items():
        h = idx.sum(axis=0)
        def cociente(k):
            vec = [h[(k + d) % 24] for d in (-3, -2, -1, 1, 2, 3)]
            return h[k] / np.median(vec) if np.median(vec) > 0 else np.nan
        print(f"  {c:12s} {mo:7s} h0={cociente(0):.2f}  h12={cociente(12):.2f}")
    return {"ok": True}


if __name__ == "__main__":
    generar_figura04(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outputs/figuras")
