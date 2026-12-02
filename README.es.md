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
- **Vector híbrido reutilizable** (`HybridEncoder`): se ajusta en train, se guarda/carga (`.save`, `.load`) y se reconstruye desde el `.npz` del notebook (`from_hybrid_npz`); el test y las frases nuevas usan las estadísticas de train.
- **Clústeres como etiquetas nuevas** (`ClusterModel`): una frase nueva (o el test) se limpia, se vectoriza, se funde con el codificador de train y se asigna al centroide más cercano; `mhcluster predict` / `assign`.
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
| **Test retenido** (5.736 frases → centroides de train) | Silhouette 0,567 · Davies–Bouldin 0,563 · similitud media al centroide 0,842 (train: 0,843) · ningún clúster vacío · proporciones train vs test: distancia JS 0,023 |
| Clústeres vs. carpeta de tarea (test) | ARI 0,010: esperable, cada carpeta mezcla casos y controles (caso vs control, más abajo) |
| **Usuarios: caso vs control con 15 números** | AUC 0,84 ansiedad · 0,82 depresión · 0,79 TCA (CV 5×5 por usuario); split oficial Train→Test: 0,84 depresión, 0,77 TCA |

Un experimento aparte varió `β` (peso de las emociones) entre 0,05 y 0,90 sobre un espacio
reducido con UMAP: añadir emociones mejora claramente la separación (Silhouette 0,49 con
β = 0,05 frente a ≈ 0,67 con β ≥ 0,4 para K = 6). Las salidas completas están en el notebook.

<p align="center">
  <img src="docs/figures/test_cluster_shares.png" width="70%">
</p>

Los clústeres se mantienen con frases no vistas: geometría y tamaños estables.

## Más allá de la frase: qué dicen los 15 clústeres con nombre sobre las personas

Los clústeres se encontraron **sin etiquetas** y resultan ser *maneras de hablar* (preguntar, asentir, desear,
reír, miedo, tristeza…) más que temas. Cada uno se nombró a partir de sus palabras distintivas, su firma
emocional y sus frases más típicas ([`docs/cluster_names.json`](docs/cluster_names.json)). Cada persona queda
resumida por **15 números**: la proporción de sus frases en cada clúster. Las etiquetas caso/control
(`gold_a.txt`) solo se usan para evaluar.

![Marcadores de riesgo](docs/figures/risk_markers.png)

- Los clústeres no supervisados recuperan marcadores clínicamente sensatos: **Tristeza y dolor emocional** separa
  depresión (AUC 0,79) y **Ansiedad y miedo** separa ansiedad (AUC 0,87), sin que nadie se lo pidiera.
- Los controles hablan más de *Charla cotidiana*, *Saludos y alegría con emojis* y *Preguntas al grupo*.
- **Detección temprana**: con las primeras 12 frases de una persona, la depresión ya llega a AUC 0,79.

<p align="center"><img src="docs/figures/early_detection.png" width="62%"></p>

**Interpretable frente a máxima precisión.** El vector medio de 796-d rinde más (0,92 depresión, 0,99 TCA en el
split oficial), pero mezcla el *tema* (comida, peso, deporte) y quizá cómo se armó el corpus, y no se puede
explicar. El perfil de 15 números cambia algo de precisión por legibilidad.

## Descubrimiento más allá de la clasificación

`scripts/discovery_analysis.py` busca patrones nuevos sin usar etiquetas (`mhcluster.discovery`, `sequences`, `archetypes`):

- **Temas frente a tono.** Un clustering por densidad (UMAP + HDBSCAN) solo sobre el significado encuentra ~76 islas de temas (28 % de las frases; el resto es un continuo sin tema propio). El tono sale solo del bloque de emociones (10 grupos). Cruzados: los temas de salud y tratamiento llevan 3,5 veces la tristeza esperada, los de comunidad 4,5 veces la gratitud, y los de cuerpo/comida y deporte son sobre todo neutrales.
- **El clúster cajón de sastre es un continuo.** Re-agrupar el clúster más grande (29 %) da una Silhouette de ~0,04: no hay subclústeres ocultos, solo un gradiente. Se reporta como resultado negativo.
- **Tipos de personas.** Agrupar a las personas (proporciones por clúster + volumen, longitud, horario nocturno) da 7 tipos; dos de ellos (desahogo nocturno, miedo) tienen un 85-86 % de casos sin haber usado nunca las etiquetas.
- **Secuencias y tiempo.** Los patrones se repiten en ráfagas; las transiciones entre patrones distintos se contrastan con un barajado dentro de cada persona. Ansiedad y miedo y Preguntas al grupo bajan entre el primer y el último tercio del historial (corrección de Benjamini-Hochberg).

Todo está en la pestaña *Descubrimientos* de `docs/atlas.html`; los nombres en `docs/discovery_names.json`.

### Atlas interactivo

[`docs/atlas.html`](docs/atlas.html) es un único archivo sin conexión (sin texto de mensajes): mapa de las frases,
los 15 clústeres con nombre, marcadores de riesgo, curva de detección temprana y un mapa de calor con la huella
de cada persona. Ábrelo en el navegador. Para regenerarlo:

```bash
python scripts/user_analysis.py --project ../Proyecto --corpus ruta/al/corpus   # requiere descomprimir corpus.zip
python scripts/discovery_analysis.py --project ../Proyecto --corpus ruta/al/corpus
python scripts/build_atlas.py
```

> Son métricas internas de calidad en una tarea no supervisada. Las etiquetas de trastorno solo
> se usaron para comprobar el balance de la partición e interpretar clústeres.

## Estructura

```
├── clustering.ipynb      # pipeline completo con salidas
├── src/mhcluster/        # preprocessing · embeddings · hybrid · kmeans · model · evaluate · metrics · cli
├── scripts/              # evaluate_notebook_artifacts · user_analysis · discovery_analysis · build_atlas
├── docs/atlas.html       # explorador interactivo (sin conexión, sin texto de mensajes)
├── tests/                # 31 tests unitarios (CI en GitHub Actions)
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
pytest   # 31 tests, sin datos
```

Coloca el corpus según [`data/README.md`](data/README.md) y ejecuta `clustering.ipynb`.

### Usar los clústeres como etiquetas

```bash
mhcluster predict --model results/cluster_model.npz --text "Hoy me siento muy triste y no tengo ganas de nada"
mhcluster assign  --model results/cluster_model.npz --train hibrido_train.npz --test hibrido_test.npz --examples 5
```

`mhcluster cluster` genera `results/cluster_model.npz` (centroides + codificador híbrido ajustado en train).
Si ya tienes los artefactos del notebook (`hibrido_train5.npz`, `hibrido_test.npz`, el `.pkl`) usa
`mhcluster export-model` o `scripts/evaluate_notebook_artifacts.py` (reconstruye el híbrido de test con las
estadísticas de train y lo evalúa).

## Datos, ética y limitaciones

- El corpus contiene **mensajes reales de usuarios** sobre salud mental y **no se incluye**; solo se publican código y figuras agregadas.
- Los clústeres describen patrones de lenguaje, **no diagnósticos**. No es una herramienta clínica. Los casos y controles de cada tarea pueden venir de comunidades distintas, así que parte del AUC puede reflejar cómo se armó el corpus.
- El Silhouette de `metrics_custom.py` construye una matriz `n × n`: apto para decenas de miles de filas, no millones.

## Licencia

[MIT](LICENSE).
