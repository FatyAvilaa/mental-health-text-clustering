# Datos / Data

Este repositorio **no incluye datos**. El corpus contiene mensajes reales de usuarios
(chats en español) facilitado en el marco de la asignatura de Minería de Datos de la
Universidad del País Vasco (UPV/EHU), y por su naturaleza sensible no se redistribuye.

*This repository ships no data. The corpus holds real users' Spanish-language chat messages,
provided for the Data Mining course at the University of the Basque Country (UPV/EHU); it is
sensitive and therefore not redistributed.*

## Estructura esperada / Expected layout

```
corpus/
  <Trastorno>/            # Ansiedad | Depresion | TCA
    <Subset>/             # Train | Trial | Test
      subject<ID>.json    # lista de {id_message, message, date}
      Gold/gold_a.txt     # CSV: Subject,label
```

Colócalo en la raíz del repositorio antes de ejecutar `clustering.ipynb`.
Las carpetas `clean_database/`, `embeddings/` y `clustering_results_custom/` se generan al
ejecutar el notebook y están ignoradas por git.
