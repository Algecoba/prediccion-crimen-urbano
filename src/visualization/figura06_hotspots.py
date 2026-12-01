"""Figura 6 de la tesis: mapas de hotspots Getis-Ord Gi* (grilla de 500 m), 3 ciudades x 3 modalidades.

Diferencias deliberadas respecto al notebook 04:
  * ``star=True``  -> Gi* (incluye la propia celda). El notebook 04 usaba el valor por defecto
    de esda (``star=False``, es decir Gi sin asterisco), aunque lo rotulaba Gi*.
  * ``seed`` fijo (42) -> los pseudo p-valores son reproducibles (antes ``seed=None``).
  * Se generan DOS figuras: criterio del notebook (pseudo-p < 0,05 por celda) y con control de
    tasa de falsos descubrimientos (Benjamini-Hochberg, q = 0,05), porque con miles de celdas
    se hacen miles de contrastes simultáneos y p < 0,05 sin corrección sobre-detecta hotspots.
Los mapas dibujan celdas (cuadrados de 500 m) en km relativos, sin mapa base.

Uso (Colab):
    sys.path.insert(0, str(RUTA_PROYECTO / "src")); sys.path.insert(0, str(RUTA_PROYECTO / "src/visualization"))
    from figura06_hotspots import generar_figura06
    generar_figura06(parquet_features, RUTA_PROYECTO / "outputs/figuras")
Parquet requerido: ciudad, modalidad, celda_x, celda_y (enteros de grilla; de asignar_celda_espacial, nb 02).
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np
import polars as pl
from esda.getisord import G_Local
from libpysal.weights import fill_diagonal

sys.path.append(str(Path(__file__).resolve().parents[1]))
from eda.analisis_espacial import agregar_conteo_por_celda, construir_pesos_espaciales_grid

CIUDADES = ["Los Angeles", "Chicago", "Nueva York"]
ETIQ_CIUDAD = {"Los Angeles": "Los Ángeles", "Chicago": "Chicago", "Nueva York": "Nueva York"}
MODALIDADES = ["hurto", "robo", "atraco"]
TAM_CELDA_KM = 0.5
SEMILLA, ALFA, PERMUTACIONES = 42, 0.05, 999
# código -> (nombre, color). 0 = sin dato (fuera de la grilla dispersa, se deja transparente).
CLASES = {1: ("No significativo", "#e3e3e3"), 2: ("Hotspot", "#c0392b"),
          3: ("Coldspot", "#2a73d4"), 4: ("Sin vecinos (excluida)", "#111111")}


def bh_rechazos(p: np.ndarray, q: float) -> np.ndarray:
    """Benjamini-Hochberg sobre los pseudo p-valores (NaN se ignoran)."""
    ok = np.isfinite(p)
    rech = np.zeros_like(ok)
    pv = p[ok]
    orden = np.argsort(pv)
    m = len(pv)
    umbral = q * (np.arange(1, m + 1) / m)
    pasan = np.where(pv[orden] <= umbral)[0]
    if len(pasan):
        corte = pv[orden][pasan.max()]
        rech[ok] = pv <= corte
    return rech


def clasificar(celdas: pl.DataFrame, fdr: bool) -> tuple[np.ndarray, np.ndarray]:
    """Gi* explícito: se añade la propia celda con peso 1 a la diagonal y se estandariza por filas.
    Las celdas aisladas (sin vecinos en la grilla dispersa) se marcan aparte y no entran en la inferencia."""
    pesos = construir_pesos_espaciales_grid(celdas, tipo="reina")
    islas = np.zeros(celdas.height, dtype=bool)
    if len(pesos.islands):
        islas[[pesos.id2i[k] for k in pesos.islands]] = True
    w_star = fill_diagonal(pesos, 1.0)               # copia con diagonal = 1 (inclusión de la celda i)
    g = G_Local(celdas["conteo"].to_numpy().astype(float), w_star, transform="R",
                permutations=PERMUTACIONES, star=None, seed=SEMILLA)
    z, p = g.Zs.copy(), g.p_sim.copy()
    z[islas], p[islas] = np.nan, np.nan
    sig = bh_rechazos(p, ALFA) if fdr else (p < ALFA)
    cod = np.select([islas | np.isnan(z), ~sig, z > 0], [4, 1, 2], default=3)
    return cod, z


def _matriz(celdas: pl.DataFrame, cod: np.ndarray):
    cx, cy = celdas["celda_x"].to_numpy(), celdas["celda_y"].to_numpy()
    x0, y0 = cx.min(), cy.min()
    img = np.zeros((cy.max() - y0 + 1, cx.max() - x0 + 1), dtype=int)
    img[cy - y0, cx - x0] = cod
    return img


def _dibujar(df: pl.DataFrame, fdr: bool, base: Path) -> list[tuple]:
    cmap = ListedColormap(["#ffffff00"] + [CLASES[k][1] for k in (1, 2, 3, 4)])
    resumen = []
    with plt.rc_context({"axes.grid": False}):
        fig, ejes = plt.subplots(3, 3, figsize=(12.5, 12.5), dpi=300)
        for i, c in enumerate(CIUDADES):
            for j, m in enumerate(MODALIDADES):
                ax = ejes[i, j]
                celdas = agregar_conteo_por_celda(df, c, m)
                if celdas.height < 10:
                    ax.set_axis_off(); continue
                cod, _ = clasificar(celdas, fdr)
                img = _matriz(celdas, cod)
                ax.imshow(img, origin="lower", cmap=cmap, vmin=0, vmax=4, interpolation="nearest",
                          extent=(0, img.shape[1] * TAM_CELDA_KM, 0, img.shape[0] * TAM_CELDA_KM))
                ax.set_title(f"{ETIQ_CIUDAD[c]} · {m}", fontsize=10, loc="left")
                ax.tick_params(labelsize=7)
                if j == 0: ax.set_ylabel("Norte (km)", fontsize=8)
                if i == 2: ax.set_xlabel("Este (km)", fontsize=8)
                n = len(cod)
                resumen.append((c, m, n, int((cod == 2).sum()), int((cod == 3).sum()),
                                int((cod == 4).sum()), round(100 * (cod == 2).sum() / n, 2)))
        fig.legend(handles=[Patch(color=CLASES[k][1], label=CLASES[k][0]) for k in (2, 3, 1, 4)],
                   loc="lower center", ncol=4, frameon=False, fontsize=9)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        for ext in ("png", "pdf"):
            fig.savefig(f"{base}.{ext}", bbox_inches="tight")
        plt.close(fig)
    return resumen


def generar_figura06(ruta_parquet, dir_salida=".") -> dict:
    dir_salida = Path(dir_salida); dir_salida.mkdir(parents=True, exist_ok=True)
    df = pl.read_parquet(ruta_parquet, columns=["ciudad", "modalidad", "celda_x", "celda_y",
                                                "x_metros", "y_metros"])
    todo = []
    for nombre, fdr in (("fig06_hotspots_gi_p005", False), ("fig06_hotspots_gi_fdr", True)):
        r = _dibujar(df, fdr, dir_salida / nombre)
        todo += [(nombre,) + x for x in r]
        print(f"\n{nombre}: celdas, hotspots, coldspots, sin_vecinos, % hotspots")
        for x in r:
            print("  ", x)
    pl.DataFrame(todo, schema=["figura", "ciudad", "modalidad", "n_celdas", "n_hotspots",
                               "n_coldspots", "n_sin_vecinos", "pct_hotspots"], orient="row"
                 ).write_csv(dir_salida / "fig06_hotspots_resumen.csv")
    return {"ok": True}


if __name__ == "__main__":
    generar_figura06(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outputs/figuras")
