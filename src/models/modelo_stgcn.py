"""
Módulo de modelado ST-GCN (Fase 4, notebook ``09_modelo_stgcn.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco.

Decisión metodológica (2026-09-21): se entrena sobre el grafo completo de
cada ciudad (todas las celdas activas como nodos), no sobre una muestra de
celdas como en LSTM (notebook 08): muestrear celdas rompería la estructura
de vecindad. El costo es de tiempo y memoria, no de validez.

Arquitectura: GCN espacial (aplicada en cada paso de tiempo, con pesos
compartidos) + GRU temporal por nodo, patrón conocido como "GCN-GRU" o
"T-GCN". Se implementa directamente porque ``torch_geometric_temporal``
presentó conflictos de dependencias con la versión de PyTorch del proyecto.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset

VENTANA_FRANJAS_STGCN: int = 28  # ventana de 7 días, como en LSTM (ver notebook 08)

# Marca de versión: el notebook 09 la verifica al arrancar para detectar copias
# antiguas de este archivo (sin conexión residual ni soporte de GPU).
VERSION_MODELO_STGCN: str = "2026-10-06-gpu"


def construir_edge_index(celdas: pl.DataFrame, tipo: str = "reina") -> tuple[torch.Tensor, dict]:
    """Construye el ``edge_index`` de PyTorch Geometric a partir de la
    contigüidad espacial de las celdas, con la misma lógica de
    ``construir_pesos_espaciales_grid`` del notebook 04 (torre/reina
    sobre una grilla dispersa), en el formato de ``torch_geometric``.

    Parameters
    ----------
    celdas : pl.DataFrame
        Columnas ``celda_x``, ``celda_y``. El orden de las filas define
        el índice de nodo 0..n-1 y debe coincidir con el de la matriz de
        features por nodo.
    tipo : {"torre", "reina"}, default "reina"

    Returns
    -------
    tuple[torch.Tensor, dict]
        ``edge_index`` (2, n_aristas), formato PyTorch Geometric
        (grafo no dirigido representado con ambas direcciones), y
        ``id_por_coord`` (dict (celda_x, celda_y) -> índice de nodo,
        para poder mapear resultados de vuelta a celdas reales).
    """
    if tipo not in ("torre", "reina"):
        raise ValueError(f"tipo debe ser 'torre' o 'reina', recibido: {tipo!r}")

    coords = celdas.select(["celda_x", "celda_y"]).to_numpy()
    id_por_coord = {(int(x), int(y)): i for i, (x, y) in enumerate(coords)}

    desplazamientos_torre = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    desplazamientos_reina = desplazamientos_torre + [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    desplazamientos = desplazamientos_reina if tipo == "reina" else desplazamientos_torre

    origenes, destinos = [], []
    for (x, y), i in id_por_coord.items():
        for dx, dy in desplazamientos:
            vecino = (x + dx, y + dy)
            if vecino in id_por_coord:
                origenes.append(i)
                destinos.append(id_por_coord[vecino])

    edge_index = torch.tensor([origenes, destinos], dtype=torch.long)
    return edge_index, id_por_coord


def construir_tensor_grafo_temporal(
    panel: pl.DataFrame, id_por_coord: dict, columnas_features: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pivotea el panel (una fila por celda-franja-día) a un tensor
    denso ``(n_timestamps, n_celdas, n_features)``, una vez por combinación.
    Como el panel es denso, se usa asignación vectorizada de NumPy en lugar
    de un bucle por fila.

    Parameters
    ----------
    panel : pl.DataFrame
    id_por_coord : dict
        Salida de ``construir_edge_index``; define el índice de nodo de
        cada celda, en el mismo orden que las aristas del grafo.
    columnas_features : list[str]

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ``tensor_features`` (n_timestamps, n_celdas, n_features),
        ``tensor_ocurre`` (n_timestamps, n_celdas),
        ``tensor_conteo`` (n_timestamps, n_celdas),
        ``timestamps_ordenados`` (n_timestamps,), para mapear
        cortes de fecha (train/val/test) a índices de tiempo.
    """
    tabla_nodos = pl.DataFrame(
        [{"celda_x": cx, "celda_y": cy, "nodo_id": nid} for (cx, cy), nid in id_por_coord.items()]
    )
    panel_con_nodo = panel.join(tabla_nodos, on=["celda_x", "celda_y"], how="inner")

    timestamps_ordenados = panel_con_nodo["timestamp_franja"].unique().sort()
    n_timestamps = len(timestamps_ordenados)
    n_celdas = len(id_por_coord)
    n_features = len(columnas_features)

    tiempo_a_indice = {t: i for i, t in enumerate(timestamps_ordenados.to_list())}
    panel_con_nodo = panel_con_nodo.with_columns(
        pl.col("timestamp_franja").replace_strict(tiempo_a_indice).alias("indice_tiempo")
    )

    tensor_features = np.zeros((n_timestamps, n_celdas, n_features), dtype=np.float32)
    tensor_ocurre = np.zeros((n_timestamps, n_celdas), dtype=np.float32)
    tensor_conteo = np.zeros((n_timestamps, n_celdas), dtype=np.float32)

    indices_tiempo = panel_con_nodo["indice_tiempo"].to_numpy()
    indices_nodo = panel_con_nodo["nodo_id"].to_numpy()
    matriz_features = panel_con_nodo.select(columnas_features).to_numpy().astype(np.float32)
    ocurre_vals = panel_con_nodo["ocurre"].cast(pl.Int8).to_numpy().astype(np.float32)
    conteo_vals = panel_con_nodo["conteo"].to_numpy().astype(np.float32)

    tensor_features[indices_tiempo, indices_nodo] = matriz_features
    tensor_ocurre[indices_tiempo, indices_nodo] = ocurre_vals
    tensor_conteo[indices_tiempo, indices_nodo] = conteo_vals

    return tensor_features, tensor_ocurre, tensor_conteo, timestamps_ordenados.to_numpy()


def calcular_cortes_temporales(
    n_timestamps: int, prop_train: float = 0.7, prop_val: float = 0.2,
) -> tuple[int, int]:
    """Índices de corte train/val/test, con la misma lógica (y el mismo ajuste
    de precisión de punto flotante) que ``modelo_hurdle.split_temporal``.
    """
    idx_corte_train = round(n_timestamps * prop_train)
    idx_corte_val = round(n_timestamps * (prop_train + prop_val))
    return idx_corte_train, idx_corte_val


class SecuenciasGrafoDataset(Dataset):
    """Dataset de PyTorch para secuencias de grafo con acceso perezoso:
    cada ``__getitem__`` recorta una ventana del tensor base
    (``construir_tensor_grafo_temporal``), sin materializar todas las
    ventanas solapadas.

    El target de cada secuencia (índice ``t``) es posterior a su ventana de
    entrada (``[t-ventana, t)``), sin fuga de información.
    """

    def __init__(
        self, tensor_features: np.ndarray, tensor_ocurre: np.ndarray, tensor_conteo: np.ndarray,
        ventana: int, indice_inicio: int = 0, indice_fin: int | None = None,
    ):
        self.tensor_features = tensor_features
        self.tensor_ocurre = tensor_ocurre
        self.tensor_conteo = tensor_conteo
        self.ventana = ventana
        self.indice_inicio_efectivo = max(indice_inicio, ventana)
        self.indice_fin = indice_fin if indice_fin is not None else tensor_features.shape[0]

    def __len__(self) -> int:
        return max(0, self.indice_fin - self.indice_inicio_efectivo)

    def __getitem__(self, idx: int):
        t = self.indice_inicio_efectivo + idx
        X = self.tensor_features[t - self.ventana : t]  # (ventana, n_celdas, n_features)
        y_ocurre = self.tensor_ocurre[t]  # (n_celdas,)
        y_conteo = self.tensor_conteo[t]  # (n_celdas,)
        return (
            torch.from_numpy(X).float(),
            torch.from_numpy(y_ocurre).float(),
            torch.from_numpy(y_conteo).float(),
        )


# --------------------------------------------------------------------------- #
# ARQUITECTURA GCN (espacial) + GRU (temporal)
# --------------------------------------------------------------------------- #

def replicar_edge_index_lote(edge_index: torch.Tensor, n_nodos: int, tamano_lote: int) -> torch.Tensor:
    """Replica ``edge_index`` para un lote de ``tamano_lote`` grafos
    idénticos, desplazando los índices de nodo de cada copia (equivalente a
    ``torch_geometric.data.Batch``).

    Desde 2026-09-26 ``ModeloSTGCN`` no la usa (ver
    ``construir_adyacencia_normalizada``); se conserva por compatibilidad.
    """
    n_aristas = edge_index.shape[1]
    desplazamientos = torch.arange(tamano_lote, device=edge_index.device).repeat_interleave(n_aristas) * n_nodos
    edge_index_repetido = edge_index.repeat(1, tamano_lote)
    return edge_index_repetido + desplazamientos


def construir_adyacencia_normalizada(edge_index: torch.Tensor, n_celdas: int) -> torch.Tensor:
    """Construye la matriz de adyacencia normalizada simétrica de Kipf &
    Welling, ``D^(-1/2) (A + I) D^(-1/2)``, como tensor disperso
    (``torch.sparse_coo_tensor``), la misma fórmula que aplica
    ``torch_geometric.nn.GCNConv`` por defecto (autolazos y normalización
    simétrica).

    Se construye una vez por ciudad, ya que el grafo no cambia entre lotes ni
    épocas; la implementación anterior la recalculaba en cada paso de tiempo,
    lote y época (reescritura de rendimiento del 2026-09-26).

    Con el autolazo, un nodo aislado tiene grado 1 y peso 1.0 hacia sí mismo.

    Parameters
    ----------
    edge_index : torch.Tensor
        Salida de ``construir_edge_index`` (2, n_aristas).
    n_celdas : int

    Returns
    -------
    torch.Tensor
        Tensor disperso COO (n_celdas, n_celdas), ya coalescido.
    """
    autolazos = torch.arange(n_celdas, dtype=torch.long)
    origen = torch.cat([edge_index[0], autolazos])
    destino = torch.cat([edge_index[1], autolazos])

    grados = torch.zeros(n_celdas, dtype=torch.float32)
    grados.scatter_add_(0, origen, torch.ones_like(origen, dtype=torch.float32))

    grado_inv_sqrt = grados.pow(-0.5)
    grado_inv_sqrt[torch.isinf(grado_inv_sqrt)] = 0.0  # solo por seguridad; con autolazo, grado siempre >= 1

    valores = grado_inv_sqrt[origen] * grado_inv_sqrt[destino]
    indices = torch.stack([origen, destino])
    return torch.sparse_coo_tensor(indices, valores, (n_celdas, n_celdas)).coalesce()


class CapaGCNVectorizada(torch.nn.Module):
    """Una capa de convolución en grafo, matemáticamente equivalente a
    ``torch_geometric.nn.GCNConv`` (``f(X,A) = Â_norm @ X @ W + b``),
    reescrita para aplicar la propagación a todos los pasos de tiempo y
    muestras del lote en una sola multiplicación dispersa. Sigue el mismo
    orden de operaciones que ``GCNConv`` (transformación lineal, propagación
    y sesgo), por lo que es la misma fórmula, no una aproximación.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.pesos = torch.nn.Linear(in_features, out_features, bias=False)
        self.sesgo = torch.nn.Parameter(torch.zeros(out_features))

    def forward(self, x: torch.Tensor, adyacencia_normalizada: torch.Tensor) -> torch.Tensor:
        """``x``: (n_celdas, M, in_features) -> (n_celdas, M, out_features).

        ``M`` es cualquier combinación aplanada de (lote, ventana). La
        adyacencia solo mezcla a lo largo de la dimensión de nodos, por lo
        que las muestras del lote no se contaminan entre sí.
        """
        n_celdas, m, _ = x.shape
        transformado = self.pesos(x)  # (n_celdas, M, out_features): transforma antes de propagar, como GCNConv
        out_features = transformado.shape[-1]
        transformado_2d = transformado.reshape(n_celdas, m * out_features)
        agregado_2d = torch.sparse.mm(adyacencia_normalizada, transformado_2d)  # (n_celdas, M*out_features)
        agregado = agregado_2d.reshape(n_celdas, m, out_features)
        return agregado + self.sesgo


class ModeloSTGCN(torch.nn.Module):
    """GCN espacial (pesos compartidos en el tiempo) + GRU temporal
    (pesos compartidos entre nodos), con salida por nodo: sigmoide para
    ocurrencia o lineal para magnitud según ``activacion_salida``.

    Decisión metodológica (2026-09-26): ``conexion_residual`` (por defecto
    ``True``) concatena en cada paso las features crudas del nodo con su
    embedding post-GCN antes de la GRU.

    Motivación: en una validación sintética (ocurrencia determinada por el
    historial propio del nodo), sin esta conexión un nodo con vecinos obtuvo
    AUC de validación 0.35, frente a 0.73 de un nodo aislado con la misma
    arquitectura; 40 épocas y 5x la tasa de aprendizaje solo llevaron el AUC
    a ~0.53. Es consistente con el "oversmoothing" de las GNN (Li, Han y Wu,
    2018, AAAI): la normalización simétrica diluye la señal propia del nodo
    cuando sus vecinos no aportan información equivalente.
    """

    def __init__(
        self, n_features: int, n_celdas: int, edge_index: torch.Tensor,
        hidden_gcn: int = 32, hidden_gru: int = 32, n_capas_gcn: int = 2,
        activacion_salida: str = "sigmoid", conexion_residual: bool = True,
    ):
        super().__init__()

        self.n_celdas = n_celdas
        self.activacion_salida = activacion_salida
        self.conexion_residual = conexion_residual

        # Adyacencia normalizada precomputada una vez por ciudad. No se usa
        # ``register_buffer`` (tensor disperso; además entraría en el ``state_dict``):
        # se mueve al dispositivo de la entrada en ``forward``, para correr en CPU o
        # GPU sin alterar los checkpoints.
        self.adyacencia_normalizada = construir_adyacencia_normalizada(edge_index, n_celdas)

        capas = []
        for i in range(n_capas_gcn):
            capas.append(CapaGCNVectorizada(n_features if i == 0 else hidden_gcn, hidden_gcn))
        self.capas_gcn = torch.nn.ModuleList(capas)

        dim_entrada_gru = hidden_gcn + n_features if conexion_residual else hidden_gcn
        self.gru = torch.nn.GRU(dim_entrada_gru, hidden_gru, batch_first=True)
        self.salida = torch.nn.Linear(hidden_gru, 1)

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """``X``: (batch, ventana, n_celdas, n_features) -> salida (batch, n_celdas).

        Reescritura de rendimiento (2026-09-26): la versión original aplicaba
        ``GCNConv`` en un bucle sobre los 28 pasos de tiempo (días de cómputo
        en las 9 combinaciones). Esta aplana lote y ventana en ``M`` y aplica
        cada capa GCN en una única multiplicación dispersa
        (``CapaGCNVectorizada``), con resultados numéricamente idénticos.
        """
        batch, ventana, n_celdas, n_features = X.shape

        # Mueve la adyacencia al dispositivo de la entrada (solo la primera vez).
        if self.adyacencia_normalizada.device != X.device:
            self.adyacencia_normalizada = self.adyacencia_normalizada.to(X.device)

        # (batch, ventana, n_celdas, n_features) -> (n_celdas, batch*ventana, n_features):
        # los nodos quedan primero (la adyacencia actúa sobre ellos) y lote y ventana
        # se aplanan en "M".
        x = X.permute(2, 0, 1, 3).reshape(n_celdas, batch * ventana, n_features)
        x_crudo = x

        for capa in self.capas_gcn:
            x = torch.relu(capa(x, self.adyacencia_normalizada))

        if self.conexion_residual:
            x = torch.cat([x, x_crudo], dim=-1)

        # (n_celdas, batch*ventana, dim) -> (batch*n_celdas, ventana, dim) para la GRU
        dim = x.shape[-1]
        x = x.reshape(n_celdas, batch, ventana, dim).permute(1, 0, 2, 3)  # (batch, n_celdas, ventana, dim)
        secuencia = x.reshape(batch * n_celdas, ventana, dim)

        _, h_n = self.gru(secuencia)
        salida = self.salida(h_n.squeeze(0)).reshape(batch, n_celdas)

        if self.activacion_salida == "sigmoid":
            return torch.sigmoid(salida)
        return salida


def calcular_pesos_pos_neg(tensor_ocurre_train: np.ndarray) -> tuple[float, float]:
    """Pesos balanceados (negativo, positivo) para ponderar la pérdida
    de la Etapa 1, con el mismo criterio que ``modelo_lstm.calcular_pesos_clase_lstm``,
    calculados sobre todos los nodos y pasos de entrenamiento. Sin ponderar,
    con <1%-3% de positivos, la red converge a una salida casi constante.
    """
    n_total = tensor_ocurre_train.size
    n_pos = float(tensor_ocurre_train.sum())
    n_neg = n_total - n_pos
    if n_pos == 0 or n_neg == 0:
        return 1.0, 1.0
    return float(n_total / (2 * n_neg)), float(n_total / (2 * n_pos))
