
"""app.py - Plataforma de visualización de riesgo delictivo (tesis de maestría).

Ejecutar:  streamlit run app.py
Lee solo la carpeta ./datos (generada por el notebook 14); no necesita Drive, modelos ni paneles.
Todas las cifras salen de los CSV/parquet de ./datos: no hay valores escritos a mano.
"""
import json
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import folium
from branca.colormap import linear
from streamlit_folium import st_folium

st.set_page_config(page_title="Riesgo delictivo urbano", page_icon="🗺️", layout="wide")

DIR_DATOS = Path(os.environ.get("PLATAFORMA_DIR", Path(__file__).resolve().parent)) / "datos"

CIUDADES = {"Chicago": "Chicago", "Los_Angeles": "Los Ángeles", "Nueva_York": "Nueva York"}
MODALIDADES = {"hurto": "Hurto", "robo": "Robo", "atraco": "Atraco"}
ETIQUETA = {"B1_historia_train": "B1 historia de entrenamiento", "B2_persistencia_720h": "B2 persistencia 720 h",
            "B3_persistencia_168h": "B3 persistencia 168 h", "rf": "Random Forest", "xgb": "XGBoost",
            "lstm": "LSTM", "stgcn": "ST-GCN", "lorenz96": "Lorenz-96"}
COLOR = {"rf": "#2a78d6", "xgb": "#eb6834", "lstm": "#1baf7a", "stgcn": "#eda100", "lorenz96": "#e87ba4",
         "B1_historia_train": "#33332f", "B2_persistencia_720h": "#85847e", "B3_persistencia_168h": "#bdbcb6"}
ORDEN_METODOS = ["B1_historia_train", "B2_persistencia_720h", "B3_persistencia_168h", "rf", "xgb", "lstm", "stgcn", "lorenz96"]


# --------------------------------------------------------------------------- carga (con caché)
@st.cache_data
def cargar_metadatos() -> dict:
    return json.loads((DIR_DATOS / "metadatos.json").read_text(encoding="utf-8"))


@st.cache_data
def cargar_geometria(combo: str) -> pd.DataFrame:
    return pd.read_parquet(DIR_DATOS / f"geometria_{combo}.parquet")


@st.cache_data
def cargar_matrices(combo: str) -> dict:
    """tiempos (datetime64), C (incidentes celda x franja) y p_<método> (percentil de riesgo 0-255 por franja)."""
    z = np.load(DIR_DATOS / f"riesgo_{combo}.npz")
    return {k: z[k] for k in z.files}


FRANJAS = {0: "Madrugada (00–06 h)", 6: "Mañana (06–12 h)", 12: "Tarde (12–18 h)", 18: "Noche (18–24 h)"}


@st.cache_data
def cargar_pei() -> pd.DataFrame:
    """Tabla prospectiva con celdas 'media [lo, hi]' -> formato largo."""
    crudo = pd.read_csv(DIR_DATOS / "prospectivo_tabla_consolidada_pei10_ic.csv")
    filas = []
    for _, f in crudo.iterrows():
        ciudad, modalidad = f["evaluado_en"].rsplit("_", 1)
        for m in ORDEN_METODOS:
            if m not in crudo.columns:
                continue
            g = re.match(r"\s*([\d.]+)\s*\[\s*([\d.]+)\s*,\s*([\d.]+)\s*\]", str(f[m]))
            if g:
                media, lo, hi = map(float, g.groups())
                filas.append(dict(ciudad=ciudad, modalidad=modalidad, metodo=m, pei=media, lo=lo, hi=hi))
    return pd.DataFrame(filas)


@st.cache_data
def cargar_transferencia() -> pd.DataFrame:
    t = pd.read_csv(DIR_DATOS / "prospectivo_transferibilidad_ic.csv")
    t = t[t["umbral"].round(2) == 0.10].copy()
    t["origen"] = t["entrenado_en"].str.rsplit("_", n=1).str[0]
    t["destino"] = t["evaluado_en"].str.rsplit("_", n=1).str[0]
    if "modalidad" not in t.columns:            # tolerancia: derivar de evaluado_en si el CSV no la trae
        t["modalidad"] = t["evaluado_en"].str.rsplit("_", n=1).str[1]
    if "es_propio" not in t.columns:
        t["es_propio"] = t["entrenado_en"] == t["evaluado_en"]
    faltan = {"algoritmo", "delta_vs_persistencia", "compatible"} - set(t.columns)
    if faltan:
        st.error(f"El CSV de transferibilidad no tiene las columnas esperadas: {sorted(faltan)}. Columnas: {list(t.columns)}")
        st.stop()
    return t


def faltan_datos() -> list[str]:
    req = ["metadatos.json", "prospectivo_tabla_consolidada_pei10_ic.csv", "prospectivo_transferibilidad_ic.csv"]
    return [r for r in req if not (DIR_DATOS / r).exists()]


# --------------------------------------------------------------------------- cabecera
st.title("🗺️ Plataforma de riesgo delictivo urbano")
st.caption("Tesis de Maestría en IA · predicción espaciotemporal de hurto, robo y atraco (Los Ángeles, Chicago, Nueva York)")

if faltan_datos():
    st.error(f"Faltan archivos en {DIR_DATOS}: {', '.join(faltan_datos())}. Ejecute el notebook 14 para generarlos.")
    st.stop()

meta = cargar_metadatos()
tab_mapa, tab_pei, tab_transf, tab_met = st.tabs(["🗺️ Mapa de riesgo", "📊 Comparativo PEI@10 %", "🔁 Transferibilidad", "📋 Metodología y límites"])


# --------------------------------------------------------------------------- 1. mapa
with tab_mapa:
    c1, c2, c3 = st.columns(3)
    ciudad = c1.selectbox("Ciudad", list(CIUDADES), format_func=CIUDADES.get)
    modalidad = c2.selectbox("Modalidad", list(MODALIDADES), format_func=MODALIDADES.get)
    combo = f"{ciudad}_{modalidad}"
    if combo not in meta["combinaciones"]:
        st.warning(f"No hay artefactos para {combo}."); st.stop()
    info = meta["combinaciones"][combo]
    metodos = info["metodos"]
    por_defecto = metodos.index("xgb") if "xgb" in metodos else 0
    metodo = c3.selectbox("Modelo", metodos, index=por_defecto, format_func=ETIQUETA.get)

    mat = cargar_matrices(combo); geo = cargar_geometria(combo)
    tiempos = pd.to_datetime(mat["tiempos"])
    f1, f2, f3 = st.columns([1, 1, 1])
    fecha = f1.date_input("Fecha (período de prueba)", value=tiempos.max().date(), min_value=tiempos.min().date(), max_value=tiempos.max().date())
    horas = sorted(tiempos[tiempos.date == fecha].hour.unique())
    if not horas:
        st.warning("No hay franjas para esa fecha en el período de prueba."); st.stop()
    hora = f2.selectbox("Franja horaria", horas, format_func=lambda h: FRANJAS.get(int(h), f"{int(h):02d}–{int(h) + 6:02d} h"))
    pct_top = f3.slider("Hotspot = % de celdas de mayor riesgo", 5, 20, 10)

    idx = int(np.flatnonzero((tiempos.date == fecha) & (tiempos.hour == hora))[0])
    p = mat[f"p_{metodo}"][:, idx].astype(int)            # percentil de riesgo (0-255) de cada celda en esta franja
    obs = mat["C"][:, idx].astype(int)
    es_hot = p >= int(np.ceil(255 * (1 - pct_top / 100)))
    n_obs = int(obs.sum()); n_cap = int(obs[es_hot].sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Celdas activas (500 m)", f"{len(geo):,}".replace(",", "."))
    m2.metric("Celdas hotspot", f"{int(es_hot.sum()):,}".replace(",", "."))
    m3.metric("Incidentes observados en la franja", n_obs)
    m4.metric("Dentro del hotspot", f"{n_cap}" + (f" ({n_cap / n_obs:.0%})" if n_obs else ""))
    st.caption(
        "Cada franja es un caso individual: con pocos incidentes el porcentaje capturado es muy ruidoso. "
        "La medida de desempeño de la tesis es el PEI@10 % prospectivo promediado sobre todas las franjas (pestaña Comparativo), no esta captura."
    )

    mostrar = p >= int(np.ceil(255 * 0.70))                 # se dibuja el 30 % de mayor riesgo; el hotspot va con borde negro
    cmap = linear.YlOrRd_09.scale(0.70, 1.0); cmap.caption = "Percentil de riesgo de la celda en esta franja (1 = mayor)"
    mapa = folium.Map(location=[float(geo["lat_c"].mean()), float(geo["lon_c"].mean())], zoom_start=11, tiles="OpenStreetMap")
    feats = []
    for k in np.flatnonzero(mostrar):
        f = geo.iloc[k]
        ring = [[f.lon_sw, f.lat_sw], [f.lon_se, f.lat_se], [f.lon_ne, f.lat_ne], [f.lon_nw, f.lat_nw], [f.lon_sw, f.lat_sw]]
        feats.append({"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [ring]},
                      "properties": {"pct": float(p[k] / 255), "obs": int(obs[k]), "hot": "sí" if es_hot[k] else "no"}})
    folium.GeoJson(
        {"type": "FeatureCollection", "features": feats},
        style_function=lambda ft: {"fillColor": cmap(ft["properties"]["pct"]), "fillOpacity": 0.6,
                                   "color": "#000000" if ft["properties"]["hot"] == "sí" else "#999999",
                                   "weight": 1.2 if ft["properties"]["hot"] == "sí" else 0.2},
        tooltip=folium.GeoJsonTooltip(fields=["pct", "obs", "hot"], aliases=["Percentil de riesgo", "Incidentes observados", "Hotspot"], localize=True),
    ).add_to(mapa)
    for k in np.flatnonzero(obs > 0):
        f = geo.iloc[k]
        folium.CircleMarker([f.lat_c, f.lon_c], radius=3 + 1.5 * float(np.sqrt(obs[k])), color="#111", weight=0.5,
                            fill=True, fill_color="#111", fill_opacity=0.85).add_to(mapa)
    cmap.add_to(mapa)
    st_folium(mapa, height=560, use_container_width=True, returned_objects=[])
    st.caption("El riesgo es un **índice relativo** para ordenar celdas (los modelos se entrenaron con submuestreo de negativos; no es una probabilidad calibrada). "
               "El mapa muestra el percentil de cada celda; el percentil se guarda en 256 niveles, por lo que el tamaño del hotspot puede variar en ±0,4 %. "
               "Puntos negros: **celdas** con incidentes (el dataset LAPD está anonimizado por bloque; no son incidentes individuales). Se dibuja solo el 30 % de mayor riesgo.")


# --------------------------------------------------------------------------- 2. comparativo
with tab_pei:
    pei = cargar_pei()
    st.subheader("PEI@10 % prospectivo (media macro por franja de 6 h; IC 95 % por bootstrap de bloques móviles semanales)")
    ciu = st.selectbox("Ciudad", list(CIUDADES), format_func=CIUDADES.get, key="ciu_pei")
    d = pei[pei.ciudad == ciu].copy()
    d["Método"] = d["metodo"].map(ETIQUETA); d["Modalidad"] = d["modalidad"].map(MODALIDADES)
    fig = go.Figure()
    for m in ORDEN_METODOS:
        s = d[d.metodo == m]
        if s.empty:
            continue
        fig.add_bar(x=s["Modalidad"], y=s["pei"], name=ETIQUETA[m], marker_color=COLOR[m],
                    error_y=dict(type="data", symmetric=False, array=(s["hi"] - s["pei"]).tolist(), arrayminus=(s["pei"] - s["lo"]).tolist()))
    fig.update_layout(barmode="group", yaxis_title="PEI@10 %", yaxis_range=[0, max(0.7, d["hi"].max() * 1.1)], height=470, legend_title_text="")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("El IC mide la variabilidad de **evaluar** modelos ya entrenados sobre un único período de prueba, no la de reentrenar. "
               "Barras con IC solapados no implican diferencia significativa; la inferencia está en las diferencias pareadas de la tesis. "
               "El PEI máximo teórico es 1,0 (oráculo por franja), no alcanzable en la práctica.")
    tabla = pei.assign(valor=lambda x: x.pei.round(3).astype(str) + " [" + x.lo.round(3).astype(str) + ", " + x.hi.round(3).astype(str) + "]")
    ancho = tabla.pivot_table(index=["ciudad", "modalidad"], columns="metodo", values="valor", aggfunc="first")
    ancho = ancho[[m for m in ORDEN_METODOS if m in ancho.columns]].rename(columns=ETIQUETA)
    st.dataframe(ancho, use_container_width=True)


# --------------------------------------------------------------------------- 3. transferibilidad
with tab_transf:
    t = cargar_transferencia()
    st.subheader("Transferibilidad entre ciudades (solo Random Forest y XGBoost)")
    st.caption("Δ = PEI@10 % del modelo transferido − PEI@10 % de la persistencia de 720 h (B2) de la ciudad destino. "
               "Δ > 0: el modelo transferido supera a B2; Δ < 0: queda por debajo. † = par con Chicago, cuyo conjunto de variables difiere (sin dist_bar_m).")
    algo = st.radio("Algoritmo", ["rf", "xgb"], format_func=ETIQUETA.get, horizontal=True)
    ords = list(CIUDADES)
    cols = st.columns(3)
    lim = float(t[t.algoritmo == algo]["delta_vs_persistencia"].abs().max())
    for col, mod in zip(cols, MODALIDADES):
        s = t[(t.algoritmo == algo) & (t.modalidad == mod)]
        Z = np.full((3, 3), np.nan); T = [[""] * 3 for _ in range(3)]
        for _, f in s.iterrows():
            i, j = ords.index(f.origen), ords.index(f.destino)
            Z[i, j] = f.delta_vs_persistencia
            T[i][j] = f"{f.delta_vs_persistencia:+.3f}" + ("" if bool(f.compatible) else " †") + ("\n(propio)" if bool(f.es_propio) else "")
        h = go.Figure(go.Heatmap(z=Z, x=[CIUDADES[c] for c in ords], y=[CIUDADES[c] for c in ords], text=T, texttemplate="%{text}",
                                 zmin=-lim, zmax=lim, zmid=0, colorscale=[[0, "#eb6834"], [0.5, "#f0efec"], [1, "#2a78d6"]], showscale=False))
        h.update_layout(title=MODALIDADES[mod], height=330, margin=dict(l=10, r=10, t=40, b=10), yaxis_autorange="reversed",
                        xaxis_title="Evaluado en", yaxis_title="Entrenado en")
        col.plotly_chart(h, use_container_width=True)
    # Resumen calculado desde el CSV (no escrito a mano)
    tt = t[t.algoritmo == algo]
    res = pd.DataFrame({
        "Escenario": ["Modelo propio (diagonal)", "Transferido (todos los pares)", "Transferido LA↔NY", "Transferido con Chicago"],
        "Pares": [int(tt.es_propio.sum()), int((~tt.es_propio).sum()),
                  int(((~tt.es_propio) & (tt.compatible)).sum()), int(((~tt.es_propio) & (~tt.compatible)).sum())],
        "Δ medio vs B2 destino": [tt[tt.es_propio].delta_vs_persistencia.mean(), tt[~tt.es_propio].delta_vs_persistencia.mean(),
                                  tt[(~tt.es_propio) & tt.compatible].delta_vs_persistencia.mean(),
                                  tt[(~tt.es_propio) & ~tt.compatible].delta_vs_persistencia.mean()],
    })
    st.dataframe(res.round({"Δ medio vs B2 destino": 3}), use_container_width=True, hide_index=True)
    st.info("**Hipótesis (no contrastada):** la caída de XGBoost al transferir sugiere dependencia de las escalas absolutas de cada ciudad "
            "(conteos, densidades, distancias). Un experimento natural es normalizar por ciudad y repetir. "
            "Las redes (LSTM, ST-GCN, Lorenz-96) no se transfirieron.")


# --------------------------------------------------------------------------- 4. metodología
with tab_met:
    st.markdown(f"""
### Qué muestra esta plataforma
- **Mapas:** riesgo predicho por celda de 500 m sobre el **período de prueba histórico** (último tramo cronológico, tras el corte 70/20/10). No son pronósticos en tiempo real.
- **Comparativo y transferibilidad:** resultados de la evaluación **prospectiva por franja** de la tesis (métrica primaria PEI@10 %, declarada a priori).

### Modelo y evaluación
- Estructura *hurdle* de dos etapas: `riesgo = P(ocurre) × magnitud`. Partición cronológica (sin validación cruzada aleatoria).
- Cada franja de 6 h del test se evalúa rankeando celdas con información anterior a la franja; PEI macro = media de la fracción capturada respecto del oráculo.
- Líneas base: B1 (mapa estático de entrenamiento), B2 (persistencia 720 h), B3 (persistencia 168 h).

### Límites que hay que declarar
- **El mapa de riesgo no demuestra superioridad predictiva:** en la evaluación prospectiva ningún algoritmo supera de forma robusta a B1 en todas las combinaciones (ver pestaña Comparativo y diferencias pareadas de la tesis).
- Los datos de LAPD están anonimizados por bloque, con cambio UCR → NIBRS (2024-03-07) y *zero-inflation*. Los modelos de árboles se entrenaron con submuestreo de negativos: el riesgo es un **índice de orden**, no una probabilidad calibrada.
- Chicago carece de `dist_bar_m` (los pares con Chicago son no compatibles).
- Los modelos describen asociaciones aprendidas, no causalidad.

### Trazabilidad
Artefactos generados el {meta['generado']} desde el proyecto (versión de la plataforma {meta['version']}). Métodos disponibles por combinación y período de prueba en `datos/metadatos.json`.
""")


# --------------------------------------------------------------------------- pie
st.divider()
st.caption("Proyecto de tesis de maestría desarrollado con apoyo de IA generativa (ver DISCLAIMER_IA.md). Muestra resultados históricos del período de prueba: "
           "no es una herramienta operativa ni sirve para decisiones sobre personas o barrios. Los datos policiales tienen subregistro y sesgos.")

