# Predicción de Crimen Urbano mediante Aprendizaje Automático

Repositorio de código de la tesis de maestría:  
**"Modelo Predictivo de Riesgo de Hurto, Robo y Atraco Urbano mediante Aprendizaje Automático: Análisis Espaciotemporal Comparativo Multiciudad"**

Autor: Alejandro Corrales Barrera  
Programa: Maestría en Inteligencia Artificial - Universidad Simón Bolívar  
Año: 2026

---

## Descripción

El proyecto predice el riesgo de hurto, robo y atraco en Los Ángeles, Chicago y Nueva York sobre una grilla de celdas de 500 m y franjas de 6 horas. Compara cinco algoritmos (Random Forest, XGBoost, LSTM, ST-GCN y Urban-Lorenz-96) bajo una arquitectura hurdle de dos etapas (ocurrencia y magnitud) frente a tres líneas base sin entrenamiento. La evaluación principal es el PEI@10 % prospectivo con intervalos de confianza por bootstrap de bloques, y se analiza además la transferibilidad de los modelos entre ciudades.

---

## Estructura del repositorio

```
prediccion-crimen-urbano/
├── notebooks/                  # Notebooks del pipeline, en orden numérico
│   └── medir_velocidad_stgcn.py    # Script auxiliar para estimar el tiempo de entrenamiento de ST-GCN
├── src/                        # Módulos Python reutilizables
│   ├── preprocessing/          # Ingesta, armonización NIBRS e ingeniería de características
│   ├── eda/                    # Análisis temporal, espacial y dimensional
│   ├── models/                 # Panel, modelos (RF, XGBoost, LSTM, ST-GCN, Lorenz-96) y evaluación
│   └── visualization/          # Figuras de la tesis
├── data/
│   └── raw/
│       ├── clima/              # Precipitación horaria (Open-Meteo), 5 puntos por ciudad
│       └── pois_osm/           # Puntos de interés de OpenStreetMap
├── outputs/                    # Resultados: tablas CSV, figuras y modelos
│   ├── figuras/                # Figuras en PNG (300 dpi) y PDF
│   ├── modelos/                # Checkpoints de LSTM (.keras), ST-GCN y Lorenz-96 (.pt)
│   └── plataforma/             # Plataforma web (app.py) y sus datos
├── requirements.txt
├── DISCLAIMER_IA.md
└── LICENSE
```

---

## Datos

Los datos provienen de los portales oficiales de datos abiertos:
- **LAPD**: https://catalog.data.gov/dataset/crime-data-from-2020-to-present
- **CPD**: https://data.cityofchicago.org/Public-Safety/Crimes-2001-to-Present/ijzp-q8t2
- **NYPD**: https://data.cityofnewyork.us/Public-Safety/NYPD-Complaint-Data-Historic/qgea-i56i

Periodo de análisis: 2021-2024. Corpus consolidado: 1,370,474 registros.

Los archivos CSV en bruto no se incluyen por su tamaño. Deben descargarse de los portales indicados y guardarse en `data/raw/` como `LAPD_Crimes.csv`, `CPD_Crimes.csv` y `NYPD_Crimes.csv`.

Tampoco se incluyen los datos derivados (`data/processed/`, `data/features/`, `data/panel/`), los modelos Random Forest y XGBoost (`.joblib`, 2,4 GB) ni las cachés de inferencia (`outputs/cache_franjas/`). Todos se regeneran ejecutando el pipeline.

Los datos de clima (`data/raw/clima/`) y de puntos de interés (`data/raw/pois_osm/`) sí se incluyen. Se descargaron una sola vez en Google Colab desde Open-Meteo y la API Overpass de OpenStreetMap con notebooks auxiliares que no forman parte de este repositorio.

---

## Requisitos

```bash
pip install -r requirements.txt
```

Desarrollado con Python 3.11. Los notebooks 09 a 14 están preparados para Google Colab (montan Drive y detectan la carpeta del proyecto), aunque también pueden ejecutarse en local. ST-GCN y Urban-Lorenz-96 se entrenaron con GPU (Colab T4).

---

## Uso

Ejecutar los notebooks de `notebooks/` en orden numérico:

1. `00_exploracion_datasets` - Inspección de los CSV crudos (columnas, tipos, formatos de fecha).
2. `01_ingesta_y_limpieza` - Carga, armonización de las clasificaciones delictivas a hurto, robo y atraco, filtrado de coordenadas y del periodo 2021-2024.
3. `02_ingenieria_caracteristicas` - Grilla de 500 m, codificación cíclica, densidad histórica sin fuga de información, distancia a puntos de interés y precipitación.
4. `03_eda_temporal` - Distribuciones horaria, semanal y mensual; descomposición STL; diagnóstico de meses incompletos.
5. `04_eda_espacial` - Densidad KDE, índice de Moran, hotspots Getis-Ord Gi* y DBSCAN.
6. `05_pca_umap` - Comparación de las tres ciudades en el espacio de features (PCA y UMAP).
7. `06_modelo_rf` - Construcción del panel celda × franja × día y modelo Random Forest de dos etapas.
8. `07_modelo_xgb` - XGBoost de dos etapas con `scale_pos_weight`.
9. `08_modelo_lstm` - LSTM de dos etapas con ventana de 7 días.
10. `09_modelo_stgcn` - ST-GCN (GCN espacial + GRU temporal) sobre el grafo completo de cada ciudad.
11. `10_modelo_lorenz96` - Urban-Lorenz-96: dinámica de Lorenz-96 generalizada a grafos y resuelta como Neural ODE.
12. `11_comparacion_final` - Evaluación prospectiva por franja, líneas base, intervalos de confianza y transferibilidad.
13. `12_figuras_y_mapas` - Figuras y mapas de resultados a partir de las cachés del notebook 11.
14. `13_figuras_tesis_9_a_14` - Figuras 9 a 14 del documento de tesis.
15. `14_plataforma_web` - Genera la plataforma web de visualización de riesgo en `outputs/plataforma/`.

### Plataforma web

`14_plataforma_web.ipynb` empaqueta las cachés de riesgo y los resultados prospectivos en `outputs/plataforma/`. La aplicación no necesita modelos ni paneles para ejecutarse:

```bash
cd outputs/plataforma
pip install -r requirements.txt
streamlit run app.py
```

---

## Resultados principales

PEI@10 % prospectivo, media de las 9 combinaciones ciudad × modalidad (`outputs/prospectivo_medias_por_algoritmo.csv`).

| Modelo | PEI@10% | Delta transferencia |
|---|---|---|
| XGBoost | 0.436 | -0.150 |
| ST-GCN | 0.432 | - |
| Random Forest | 0.422 | -0.009 |
| Urban-Lorenz-96 | 0.414 | - |
| LSTM | 0.398 | - |
| Baseline B1 (histórico de entrenamiento) | 0.438 | - |
| Baseline B2 (persistencia 30 días) | 0.395 | - |
| Baseline B3 (persistencia 7 días) | 0.311 | - |

**Delta transferencia**: media, sobre los 18 pares origen-destino (6 pares × 3 modalidades), de la diferencia entre el PEI@10 % del modelo transferido y el de la línea base B2 en la ciudad destino (`outputs/prospectivo_transferibilidad_ic.csv`). Solo se calcula para RF y XGBoost, porque el escalador de LSTM y el grafo de ST-GCN y Lorenz-96 son específicos de cada ciudad. Los pares que involucran a Chicago tienen un conjunto de variables distinto (sin `dist_bar_m`) y se marcan como no compatibles en el CSV.

Los resultados por combinación, con intervalos de confianza al 95 %, están en `outputs/prospectivo_tabla_consolidada_pei10_ic.csv`.

---

## Uso de IA generativa

Ver [DISCLAIMER_IA.md](DISCLAIMER_IA.md).

---

## Licencia

Este proyecto se distribuye bajo la licencia MIT. Ver [LICENSE](LICENSE).

---

## Citación

Si utilizas este código en tu investigación, por favor cita:

> Corrales Barrera, A. (2026). *prediccion-crimen-urbano* [Repositorio de código]. GitHub. https://github.com/Algecoba/prediccion-crimen-urbano
