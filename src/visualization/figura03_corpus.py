"""Figura 3 de la tesis: distribución del corpus consolidado por ciudad y modalidad.

Uso (Colab o local):
    python figura03_corpus.py RUTA_PARQUET [DIR_SALIDA]
o, desde el notebook 12:
    from figura03_corpus import generar_figura03
    generar_figura03(ruta_parquet, dir_salida)

Lee solo las columnas ``ciudad`` y ``modalidad`` (el corpus completo ocupa
mucha RAM); todos los valores se calculan del parquet.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

N_ESPERADO = 1_370_474          # corpus declarado en el texto (reporte de la Fase 2)
ORDEN_CIUDADES = ["Chicago", "Los Angeles", "Nueva York"]
ETIQ_CIUDAD = {"Chicago": "Chicago", "Los Angeles": "Los Ángeles", "Nueva York": "Nueva York"}
ORDEN_MODALIDADES = ["hurto", "robo", "atraco"]
# Color consistente por modalidad en todos los paneles, con trama
# para que la identidad no dependa solo del color (impresión en B/N, daltonismo).
ESTILO = {
    "hurto":  dict(color="#2a73d4", hatch=""),
    "robo":   dict(color="#e8683a", hatch="//"),
    "atraco": dict(color="#e8a317", hatch=".."),
}


def tabla_conteos(ruta_parquet: Path) -> pl.DataFrame:
    df = pl.read_parquet(ruta_parquet, columns=["ciudad", "modalidad"])
    return (df.group_by(["ciudad", "modalidad"]).len().rename({"len": "n"})
              .with_columns((pl.col("n") / pl.col("n").sum() * 100).alias("pct_corpus"),
                            (pl.col("n") / pl.col("n").sum().over("ciudad") * 100).alias("pct_ciudad"))
              .sort(["ciudad", "modalidad"]))


def generar_figura03(ruta_parquet, dir_salida=".", n_esperado: int = N_ESPERADO) -> dict:
    dir_salida = Path(dir_salida); dir_salida.mkdir(parents=True, exist_ok=True)
    t = tabla_conteos(Path(ruta_parquet))
    n_total = int(t["n"].sum())
    t.write_csv(dir_salida / "fig03_corpus_conteos.csv")

    # --- Verificaciones que el texto de la tesis da por supuestas -----------------
    coincide_n = (n_total == n_esperado)
    orden_ok = {}
    for c in ORDEN_CIUDADES:
        s = t.filter(pl.col("ciudad") == c).to_dict(as_series=False)
        n_mod = dict(zip(s["modalidad"], s["n"]))
        orden_ok[c] = n_mod.get("hurto", 0) > n_mod.get("robo", 0) > n_mod.get("atraco", 0)

    fig, ax = plt.subplots(figsize=(8.2, 4.6), dpi=300)
    ancho, x = 0.26, np.arange(len(ORDEN_CIUDADES))
    for i, m in enumerate(ORDEN_MODALIDADES):
        vals = []
        for c in ORDEN_CIUDADES:
            f = t.filter((pl.col("ciudad") == c) & (pl.col("modalidad") == m))
            vals.append(int(f["n"][0]) if f.height else 0)
        b = ax.bar(x + (i - 1) * ancho, vals, ancho, label=m.capitalize(),
                   color=ESTILO[m]["color"], hatch=ESTILO[m]["hatch"],
                   edgecolor="white", linewidth=0.6)
        for r, v in zip(b, vals):
            ax.text(r.get_x() + r.get_width() / 2, v, f"{v:,}".replace(",", "."),
                    ha="center", va="bottom", fontsize=7, color="#333")
    ax.set_xticks(x); ax.set_xticklabels([ETIQ_CIUDAD[c] for c in ORDEN_CIUDADES])
    ax.set_ylabel("Registros (delitos georreferenciados)")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v):,}".replace(",", ".")))
    ax.set_ylim(0, ax.get_ylim()[1] * 1.08)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(dir_salida / f"fig03_distribucion_corpus.{ext}", bbox_inches="tight")
    plt.close(fig)

    print(f"N total = {n_total:,}  (esperado {n_esperado:,}) -> {'OK' if coincide_n else 'NO COINCIDE: corregir el texto o el corpus'}")
    for c, ok in orden_ok.items():
        print(f"  {c}: hurto > robo > atraco -> {'OK' if ok else 'NO SE CUMPLE: ajustar la redacción'}")
    print(t)
    return {"n_total": n_total, "coincide_n": coincide_n, "orden_ok": orden_ok}


if __name__ == "__main__":
    generar_figura03(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "outputs/figuras")
