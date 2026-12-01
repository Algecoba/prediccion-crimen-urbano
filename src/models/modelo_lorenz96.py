"""
Módulo Urban-Lorenz-96 (Fase 4, notebook ``10_modelo_lorenz96.ipynb``)
para el proyecto de predicción de riesgo de hurto, robo y atraco.

Adaptación de Lorenz (1996) a un grafo espacial urbano, con forzamiento
F_i(t) aprendido por una red neuronal a partir de variables exógenas,
resuelta como una Neural ODE (Chen et al. 2018) vía ``torchdiffeq``
con solver RK4 de paso fijo.

Decisiones de diseño (2026-09-21):
1. La matriz de adyacencia A_ij reutiliza el grafo de contigüidad del
   notebook 09 (``modelo_stgcn.construir_edge_index``), de modo que
   ST-GCN y Lorenz-96 comparten grafo y difieren solo en la dinámica.
2. Solver RK4 de paso fijo (no el adaptativo ``dopri5``), con costo
   acotado y predecible.
3. Salida Hurdle de dos etapas (sigmoide + regresor lineal), como
   RF/XGBoost/LSTM/ST-GCN, para comparar los 5 modelos con PAI/PEI.

Generalización del acoplamiento: la fórmula original de Lorenz-96 usa
índices circulares (X_{i-1}, X_{i-2}) que no existen en un grafo espacial
general. El término cuadrático se generaliza a
``acoplamiento_i = Σ_{j∈vecinos(i)} (X_j - X_i) · X_j``, que conserva la no
linealidad del original sin imponer un orden circular. Es una adaptación
propia, no una fórmula tomada de Lorenz (1996); Fang et al. (2021) usan una
formulación distinta de ODE en grafo.

Historial de estabilidad numérica (detalle en el notebook 10):
- 2026-09-28: pérdida ``NaN`` en magnitud (Chicago_atraco) por features sin
  estandarizar. Se añaden estandarización ajustada solo sobre train, recorte
  del estado y del forzamiento, y guardián de ``NaN`` en el entrenamiento.
- 2026-09-29: reducir la tasa de aprendizaje de magnitud no resolvió la
  saturación. Causa: ``torch.clamp`` tiene gradiente exactamente cero fuera
  de su banda, por lo que ningún ``lr`` saca al estado de esa zona.
- 2026-10-06: recorte suave ``B * tanh(x / B)`` en ``derivada()`` y
  ``forward()`` (±30 estado, ±10 forzamiento; en ``x=45``, ``B=30`` el
  gradiente es ~0.18 frente a 0.0 con ``clamp``), y objetivo de magnitud en
  ``log1p`` (revertido con ``expm1``) por la cola pesada de los conteos. La
  tasa de aprendizaje vuelve a ser la misma para ambas etapas y se conserva
  ``clip_grad_norm_``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchdiffeq import odeint

from models.modelo_stgcn import replicar_edge_index_lote

# Marca de versión: el notebook 10 la verifica al arrancar para detectar copias
# antiguas de este archivo (recorte duro con gradiente cero).
VERSION_MODELO_LORENZ96: str = "2026-10-09-lectura"


class ModeloLorenz96(nn.Module):
    """Urban-Lorenz-96: dinámica no lineal en grafo con forzamiento
    F_i(t) aprendido, resuelta vía Neural ODE (RK4, paso fijo).

    El estado latente X_i se integra un paso discreto (una franja) a
    la vez, manteniendo el forzamiento F_i(t) constante durante ese
    paso (las variables exógenas solo se conocen en instantes discretos);
    F_i(t) se recalcula en cada paso de la ventana.
    """

    def __init__(
        self, n_features: int, n_celdas: int, edge_index: torch.Tensor,
        hidden_forzamiento: int = 16, activacion_salida: str = "sigmoid",
        n_subpasos_por_franja: int = 4, escala_tiempo: float = 1.0,
        usar_lectura: bool = True,
    ):
        super().__init__()
        self.n_celdas = n_celdas
        self.register_buffer("edge_index_base", edge_index)
        self.activacion_salida = activacion_salida
        self.n_subpasos_por_franja = n_subpasos_por_franja
        self.escala_tiempo = escala_tiempo  # duración (en tiempo de la ODE) de cada franja

        self.mlp_forzamiento = nn.Sequential(
            nn.Linear(n_features, hidden_forzamiento),
            nn.Tanh(),
            nn.Linear(hidden_forzamiento, 1),
        )
        # Capa de lectura afín (2026-10-09): a·estado + b separa la escala del estado
        # latente de la de la salida y permite representar la tasa base (logit ~ -3).
        # Se inicializa como identidad (a=1, b=0).
        self.lectura = None
        if usar_lectura:
            self.lectura = nn.Linear(1, 1)
            with torch.no_grad():
                self.lectura.weight.fill_(1.0)
                self.lectura.bias.zero_()
        self._edge_index_lote_actual = None  # se fija por forward(), lo usa self.derivada()

    def calcular_acoplamiento(self, X_flat: torch.Tensor, edge_index_lote: torch.Tensor) -> torch.Tensor:
        """``acoplamiento_i = Σ_j∈vecinos(i) (X_j - X_i) · X_j``:
        generalización a grafo del término cuadrático de Lorenz-96
        (ver docstring del módulo). Vectorizado con ``scatter_add_``
        sobre las aristas del grafo (ya replicado para el lote).
        """
        origen, destino = edge_index_lote[0], edge_index_lote[1]
        contribucion_arista = (X_flat[origen] - X_flat[destino]) * X_flat[origen]
        salida = torch.zeros_like(X_flat)
        salida.scatter_add_(0, destino, contribucion_arista)
        return salida

    def derivada(self, t: torch.Tensor, X_flat: torch.Tensor) -> torch.Tensor:
        """``dX_i/dt = acoplamiento_i - X_i + F_i(t)``, con la firma que
        exige ``torchdiffeq.odeint`` (recibe ``t`` aunque F sea constante
        durante el paso).

        El recorte del estado se aplica aquí y no solo en ``forward()``:
        ``odeint`` evalúa la derivada varias veces dentro de cada paso RK4
        (etapas k1..k4) y el estado puede desbordar en una etapa intermedia
        (observado bajo estrés sintético con features sin estandarizar).
        """
        BANDA_ESTADO = 30.0
        X_acotado = BANDA_ESTADO * torch.tanh(X_flat / BANDA_ESTADO)  # recorte suave (ver historial en el docstring del módulo)
        acoplamiento = self.calcular_acoplamiento(X_acotado, self._edge_index_lote_actual)
        return acoplamiento - X_acotado + self._forzamiento_actual

    def forward(self, X_features: torch.Tensor) -> torch.Tensor:
        """``X_features``: (batch, ventana, n_celdas, n_features) ->
        salida (batch, n_celdas).

        Salvaguarda numérica (2026-09-28): el acoplamiento cuadrático es
        inestable bajo RK4 de paso fijo y, al encadenar 28 integraciones, el
        crecimiento numérico se compone hasta desbordar ``float32`` y producir
        ``NaN`` en ``backward()``. Tras cada integración se recorta el estado a
        ±30, una banda amplia frente al atractor clásico de Lorenz-96 (±10-20).
        Complementa, sin sustituir, la estandarización de features del notebook 10.
        """
        batch, ventana, n_celdas, n_features = X_features.shape
        self._edge_index_lote_actual = replicar_edge_index_lote(self.edge_index_base, n_celdas, batch)

        estado = torch.zeros(batch * n_celdas, device=X_features.device)
        t_eval = torch.linspace(0.0, self.escala_tiempo, self.n_subpasos_por_franja + 1, device=X_features.device)

        BANDA_ESTADO = 30.0
        BANDA_FORZAMIENTO = 10.0

        for t in range(ventana):
            x_t = X_features[:, t].reshape(batch * n_celdas, n_features)
            # Recorte suave (tanh), no duro: `torch.clamp` tiene gradiente cero fuera
            # de banda (ver historial en el docstring del módulo).
            self._forzamiento_actual = BANDA_FORZAMIENTO * torch.tanh(
                self.mlp_forzamiento(x_t).squeeze(-1) / BANDA_FORZAMIENTO
            )
            trayectoria = odeint(self.derivada, estado, t_eval, method="rk4")
            estado = BANDA_ESTADO * torch.tanh(trayectoria[-1] / BANDA_ESTADO)

        salida = estado.reshape(batch, n_celdas)
        if self.lectura is not None:
            salida = self.lectura(salida.unsqueeze(-1)).squeeze(-1)
        if self.activacion_salida == "sigmoid":
            return torch.sigmoid(salida)
        return salida
