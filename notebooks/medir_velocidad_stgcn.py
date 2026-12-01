"""
Medición de velocidad de ST-GCN sobre una combinación real (la de más celdas,
normalmente Los Ángeles), para estimar el tiempo total del notebook 09 en el
hardware disponible antes de lanzarlo.

Uso:
    cd notebooks   (con data/panel/ accesible como ../data/panel)
    python medir_velocidad_stgcn.py

Qué hace
--------
1. Carga el panel con más celdas en data/panel/ (el caso más costoso).
2. Construye el grafo y el tensor temporal como el notebook 09.
3. Ejecuta 10 lotes de entrenamiento (forward + backward + optimizer step)
   con la arquitectura actual (conexión residual + adyacencia vectorizada)
   y mide el tiempo por lote.
4. Extrapola el tiempo de 1 época y de las 9 combinaciones con EPOCHS=15
   (peor caso, sin parada temprana).

El resultado orienta el ajuste de EPOCHS y BATCH_SIZE.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "src"))

import os
import polars as pl
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models.modelo_stgcn import (
    VENTANA_FRANJAS_STGCN, ModeloSTGCN, SecuenciasGrafoDataset,
    calcular_cortes_temporales, calcular_pesos_pos_neg, construir_edge_index,
    construir_tensor_grafo_temporal,
)

torch.set_num_threads(os.cpu_count())
print(f"Hilos de PyTorch: {torch.get_num_threads()} (de {os.cpu_count()} núcleos lógicos detectados)")

RUTA_PANEL = Path("../data/panel")
if not RUTA_PANEL.exists():
    RUTA_PANEL = Path("data/panel")  # por si se corre desde la raíz del proyecto
if not RUTA_PANEL.exists() or not any(RUTA_PANEL.glob("*.parquet")):
    raise FileNotFoundError(
        "No se encontró data/panel/ con archivos .parquet. Corre este script desde "
        "notebooks/ (ruta relativa ../data/panel) o desde la raíz del proyecto."
    )

NOMBRES_CATEGORIAS_POI = ["bar", "cajero_automatico", "estacion_transporte", "escuela"]
COLUMNAS_FEATURES = [
    "dia_semana_sin", "dia_semana_cos", "mes_sin", "mes_cos",
    "franja_madrugada", "franja_manana", "franja_tarde", "franja_noche",
    "densidad_hist_24h", "densidad_hist_168h", "densidad_hist_720h",
] + [f"dist_{c}_m" for c in NOMBRES_CATEGORIAS_POI]

BATCH_SIZE = 4
N_LOTES_MEDICION = 10

# --- Panel con más celdas (caso más costoso) ---
mejor_panel, mejor_n_celdas = None, -1
for ruta in sorted(RUTA_PANEL.glob("*.parquet")):
    panel_tmp = pl.read_parquet(ruta, columns=["celda_x", "celda_y"])
    n_celdas_tmp = panel_tmp.select(["celda_x", "celda_y"]).unique().height
    print(f"  {ruta.stem}: {n_celdas_tmp:,} celdas")
    if n_celdas_tmp > mejor_n_celdas:
        mejor_n_celdas, mejor_panel = n_celdas_tmp, ruta

print(f"\nUsando la combinación más grande para medir el peor caso: {mejor_panel.stem} ({mejor_n_celdas:,} celdas)")

panel = pl.read_parquet(mejor_panel)
columnas_features_combo = [c for c in COLUMNAS_FEATURES if panel[c].null_count() < panel.height]
panel = panel.with_columns([
    pl.col(c).fill_null(pl.col(c).max() * 2) for c in columnas_features_combo if c.startswith("dist_")
])

celdas_todas = panel.select(["celda_x", "celda_y"]).unique().sort(["celda_x", "celda_y"])
n_celdas = celdas_todas.height
edge_index, id_por_coord = construir_edge_index(celdas_todas, tipo="reina")
print(f"Grafo: {n_celdas:,} celdas, {edge_index.shape[1]:,} aristas")

tensor_features, tensor_ocurre, tensor_conteo, timestamps = construir_tensor_grafo_temporal(
    panel, id_por_coord, columnas_features_combo
)
n_timestamps = tensor_features.shape[0]
idx_train, idx_val = calcular_cortes_temporales(n_timestamps, prop_train=0.7, prop_val=0.2)
ds_train = SecuenciasGrafoDataset(tensor_features, tensor_ocurre, tensor_conteo, VENTANA_FRANJAS_STGCN, 0, idx_train)
n_lotes_por_epoca = len(ds_train) // BATCH_SIZE
print(f"Secuencias de entrenamiento: {len(ds_train):,} -> {n_lotes_por_epoca:,} lotes/época")

n_features = len(columnas_features_combo)
peso_neg, peso_pos = calcular_pesos_pos_neg(tensor_ocurre[:idx_train])
peso_neg_t, peso_pos_t = torch.tensor(peso_neg), torch.tensor(peso_pos)

modelo = ModeloSTGCN(n_features, n_celdas, edge_index, activacion_salida="sigmoid")
optimizador = torch.optim.Adam(modelo.parameters(), lr=0.001)
loader_train = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)

# Calentamiento (excluye del tiempo medido la primera alojación de memoria/cachés)
it = iter(loader_train)
for _ in range(2):
    X, y_oc, y_ct = next(it)
    optimizador.zero_grad()
    pred = modelo(X)
    pesos = torch.where(y_oc == 1, peso_pos_t, peso_neg_t)
    perdida = (F.binary_cross_entropy(pred, y_oc, reduction="none") * pesos).mean()
    perdida.backward()
    optimizador.step()

print(f"\nMidiendo {N_LOTES_MEDICION} lotes reales (forward + backward + optimizer.step)...")
t0 = time.time()
for _ in range(N_LOTES_MEDICION):
    try:
        X, y_oc, y_ct = next(it)
    except StopIteration:
        it = iter(loader_train)
        X, y_oc, y_ct = next(it)
    optimizador.zero_grad()
    pred = modelo(X)
    pesos = torch.where(y_oc == 1, peso_pos_t, peso_neg_t)
    perdida = (F.binary_cross_entropy(pred, y_oc, reduction="none") * pesos).mean()
    perdida.backward()
    optimizador.step()
t_total = time.time() - t0
t_por_lote = t_total / N_LOTES_MEDICION

print(f"\n{N_LOTES_MEDICION} lotes reales en {t_total:.2f}s -> {t_por_lote*1000:.1f} ms/lote")
print(f"Tiempo estimado por época (esta combinación, la más grande): {t_por_lote*n_lotes_por_epoca/60:.1f} minutos")
print(f"Techo (peor caso, SIN parada temprana, 15 épocas x 2 modelos x 9 combinaciones,")
print(f"  asumiendo que las otras 8 combinaciones son en promedio más chicas que esta):")
tiempo_techo_horas = t_por_lote * n_lotes_por_epoca * 15 * 2 * 9 / 3600
print(f"  ~{tiempo_techo_horas:.1f} horas (sobreestimado -- la parada temprana normalmente corta antes,")
print(f"  y las otras combinaciones probablemente tengan menos celdas que {mejor_panel.stem}).")
