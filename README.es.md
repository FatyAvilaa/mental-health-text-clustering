# Clustering de texto en salud mental: embeddings híbridos semántica + emociones

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)

> 🇬🇧 English version: [README.md](README.md)

Descubrimiento no supervisado de temas recurrentes en mensajes de chat en español de personas
con **ansiedad, depresión y trastornos de la conducta alimentaria (TCA)**. Cada frase se
representa con un **vector híbrido** (embedding semántico multilingüe + perfil de 28 emociones)
y se agrupa con una **implementación propia de K-Means** (distancia coseno, k-means++, criterios
de parada y métricas de validez escritos desde cero).

Proyecto de la asignatura *Minería de Datos*, Universidad del País Vasco (UPV/EHU), España.

![Clustering final, K=15](docs/figures/final_umap_k15.png)

## Por qué importa

El texto de comunidades de apoyo es voluminoso, ruidoso y sin etiquetas temáticas. Saber *de qué*
hablan las personas y *con qué tono emocional* sirve para triaje de moderación, análisis de
contenido e investigación de riesgo temprano. El proyecto ofrece un pipeline reproducible de
extremo a extremo, desde JSON crudos hasta clústeres interpretables, midiendo cada decisión.

## Aspectos destacados

- **Pipeline completo**: ingesta → limpieza/segmentación → partición sin fuga → embeddings → clustering → evaluación → recuperación de vecinos.
- **Representación híbrida (796-d)**: embedding de frase de 768-d + 28 probabilidades GoEmotions. Cada bloque se normaliza por separado y se pondera con `β` para que las emociones no queden ahogadas por la semántica.
- **K-Means propio** (`src/mhcluster/kmeans.py`): métricas coseno / euclídea / Minkowski, tres inicializaciones (`kmeans++`, `random`, `2k_separated`), dos criterios de parada, reparación de clústeres vacíos y reinicios múltiples.
- **Índices de validez propios** (`src/mhcluster/metrics.py`): Silhouette, Davies–Bouldin, Calinski–Harabasz y variante esférica (coseno).
- **Validado contra scikit-learn**: ARI 0,94 / NMI 0,91 frente a `sklearn.KMeans`.
- **Higiene de datos**: partición por grupo de mensaje (`id_message`), estratificada por etiqueta, con aserción automática de que no hay fuga entre train y test.

## Resultados

| Elemento | Valor |
|---|---|
| Frases tras la limpieza | 28.747 (de 28.085 mensajes originales) |
| Train / test | 23.011 / 5.736 frases (80/20, agrupado y estratificado) |
| Embedding híbrido | 796 dimensiones (768 semánticas + 28 emocionales) |
| K seleccionado | 15 |
| Silhouette (coseno) con K = 15 | 0,569 |
| Davies–Bouldin con K = 15 | 0,553 |
| K-Means propio vs. scikit-learn | ARI 0,939 · NMI 0,914 · AMI 0,914 |

Un experimento aparte varió `β` (peso de las emociones) entre 0,05 y 0,90 sobre un espacio
reducido con UMAP: añadir emociones mejora claramente la separación (Silhouette 0,49 con
β = 0,05 frente a ≈ 0,67 con β ≥ 0,4 para K = 6). Las salidas completas están en el notebook.

> Son métricas internas de calidad en una tarea no supervisada. Las etiquetas de trastorno solo
> se usaron para comprobar el balance de la partición e interpretar clústeres.

## Estructura

```
├── clustering.ipynb      # pipeline completo con salidas
├── src/mhcluster/        # preprocessing · embeddings · hybrid · kmeans · metrics · cli
├── tests/                # 15 tests unitarios (CI en GitHub Actions)
├── docs/METHODOLOGY.md   # decisiones de diseño (en inglés)
├── data/README.md        # cómo obtener / colocar los datos
├── docs/figures/         # figuras de resultados
└── LICENSE
```

## Uso

```bash
git clone https://github.com/FatyAvilaa/mental-health-text-clustering.git
cd mental-health-text-clustering
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[embeddings,notebook,dev]"
pytest   # 15 tests, sin datos
```

Coloca el corpus según [`data/README.md`](data/README.md) y ejecuta `clustering.ipynb`.

## Datos, ética y limitaciones

- El corpus contiene **mensajes reales de usuarios** sobre salud mental y **no se incluye**; solo se publican código y figuras agregadas.
- Los clústeres describen patrones de lenguaje, **no diagnósticos**. No es una herramienta clínica.
- El Silhouette de `metrics_custom.py` construye una matriz `n × n`: apto para decenas de miles de filas, no millones.

## Licencia

[MIT](LICENSE).
