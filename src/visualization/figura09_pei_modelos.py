"""Figura 9: PEI@10 % prospectivo de RF, XGBoost y LSTM por combinación ciudad x modalidad.

Lee únicamente `prospectivo_tabla_consolidada_pei10_ic.csv` (salida del notebook 11,
evaluación prospectiva por franja). No se usa `tabla_consolidada_pei10_ic.csv`: es la evaluación
retrospectiva, saturada (PEI de B3 ~ 0,999), y no sirve para comparar algoritmos.

Uso:
    from figura09_pei_modelos import generar_figura09
    generar_figura09("outputs/prospectivo_tabla_consolidada_pei10_ic.csv", "outputs/figuras")
"""
from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

MODALIDADES = ["hurto", "robo", "atraco"]
CIUDADES = ["Chicago", "Los_Angeles", "Nueva_York"]
NOMBRE_CIUDAD = {"Chicago": "Chicago", "Los_Angeles": "Los Ángeles", "Nueva_York": "Nueva York"}
MODELOS = ["rf", "xgb", "lstm"]
ETIQUETA = {"rf": "Random Forest", "xgb": "XGBoost", "lstm": "LSTM"}
# Misma paleta/trama que el notebook 12 (identidad no solo por color)
COLOR = {"rf": "#2a78d6", "xgb": "#eb6834", "lstm": "#1baf7a"}
TRAMA = {"rf": "", "xgb": "//", "lstm": ".."}
REF = "B1_historia_train"   # referencia: mapa estático de entrenamiento


def _parsear(celda: str):
    """'0.407 [0.386, 0.426]' -> (media, lo, hi)."""
    m = re.match(r"\s*([\d.]+)\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", str(celda))
    if not m:
        raise ValueError(f"Formato inesperado: {celda!r}")
    return tuple(float(g) for g in m.groups())


def cargar(ruta_csv):
    df = pd.read_csv(ruta_csv).set_index("evaluado_en")
    assert len(df) == 9, f"Se esperaban 9 combinaciones, hay {len(df)}"
    filas = []
    for comb, fila in df.iterrows():
        ciudad, modalidad = comb.rsplit("_", 1)
        for alg in MODELOS + [REF]:
            media, lo, hi = _parsear(fila[alg])
            filas.append(dict(ciudad=ciudad, modalidad=modalidad, algoritmo=alg, pei=media, lo=lo, hi=hi))
    return pd.DataFrame(filas)


def generar_figura09(ruta_csv, dir_salida, mostrar_referencia=True):
    datos = cargar(ruta_csv)
    dir_salida = Path(dir_salida); dir_salida.mkdir(parents=True, exist_ok=True)

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9}):
        fig, ejes = plt.subplots(1, 3, figsize=(11, 4.2), sharey=True)
        ancho = 0.26
        for ax, modalidad in zip(ejes, MODALIDADES):
            for k, ciudad in enumerate(CIUDADES):
                for p, alg in enumerate(MODELOS):
                    r = datos[(datos.ciudad == ciudad) & (datos.modalidad == modalidad) & (datos.algoritmo == alg)].iloc[0]
                    x = k + (p - 1) * ancho
                    ax.bar(x, r.pei, ancho * 0.92, color=COLOR[alg], hatch=TRAMA[alg], edgecolor="white" if not TRAMA[alg] else COLOR[alg], lw=0.5)
                    ax.errorbar(x, r.pei, yerr=[[r.pei - r.lo], [r.hi - r.pei]], color="#0b0b0b", lw=0.8, capsize=2)
                if mostrar_referencia:
                    b = datos[(datos.ciudad == ciudad) & (datos.modalidad == modalidad) & (datos.algoritmo == REF)].iloc[0]
                    ax.hlines(b.pei, k - 1.5 * ancho, k + 1.5 * ancho, colors="#33332f", linestyles="-", lw=1.4, zorder=5)
            ax.axhline(1.0, color="#33332f", ls=":", lw=1.0)           # techo teórico (oráculo)
            ax.set_xticks(range(3)); ax.set_xticklabels([NOMBRE_CIUDAD[c] for c in CIUDADES])
            ax.set_title(modalidad.capitalize(), fontweight="bold")
            ax.set_ylim(0, 1.05); ax.grid(axis="y", color="#e6e5e1", lw=0.6); ax.set_axisbelow(True)
        ejes[0].set_ylabel("PEI@10 % prospectivo")
        ejes[0].text(0.02, 1.015, "Oráculo = 1,0", transform=ejes[0].get_yaxis_transform(), fontsize=7.5, va="bottom")
        from matplotlib.patches import Patch
        from matplotlib.lines import Line2D
        asas = [Patch(facecolor=COLOR[m], hatch=TRAMA[m], edgecolor="white" if not TRAMA[m] else COLOR[m], label=ETIQUETA[m]) for m in MODELOS]
        if mostrar_referencia:
            asas.append(Line2D([0], [0], color="#33332f", lw=1.4, label="B1 (mapa estático de entrenamiento)"))
        asas.append(Line2D([0], [0], color="#33332f", ls=":", lw=1.0, label="Oráculo perfecto (PEI = 1)"))
        fig.legend(handles=asas, loc="lower center", ncol=5, frameon=False, fontsize=8.5)
        fig.tight_layout(rect=[0, 0.08, 1, 1])
        for ext in ("png", "pdf"):
            fig.savefig(dir_salida / f"fig09_pei10_modelos.{ext}", dpi=300, bbox_inches="tight")
        plt.show()
    datos.to_csv(dir_salida / "fig09_pei10_modelos_datos.csv", index=False)
    return datos
