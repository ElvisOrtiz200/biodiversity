# BioObserva IA — PRJ-14

Plataforma de ciencia ciudadana para la observación y validación de biodiversidad, con IA para clasificación y control de calidad. Se entrena con **datos públicos reales de iNaturalist** (Perú, 2023-2024, licencias Creative Commons).

## Requisitos

Python 3.10 o superior.

```powershell
pip install -r requirements.txt
```

## Ejecución (3 pasos)

```powershell
python descargar_datos.py     # 1. descarga ~14 400 observaciones y ~1 300 fotos (5-8 min)
python entrenar_modelos.py    # 2. entrena, evalúa y guarda modelos y pruebas (5-15 min, CPU)
streamlit run app.py          # 3. abre http://localhost:8501
```

Pruebas unitarias del módulo estadístico: `python -m pytest tests -q`.

## Estructura

| Ruta | Contenido |
|---|---|
| `app.py` | Punto de entrada de Streamlit (navegación) |
| `views/` | Páginas: inicio, registro, validación, exploración, modelos, pruebas, metodología |
| `core/inat.py` | Cliente de la API de iNaturalist |
| `core/features.py` | Variables del control de calidad (sin fuga de información) |
| `core/embeddings.py` | ResNet50 / EfficientNet-B0 preentrenadas (torchvision) |
| `core/train_species.py` | Clasificador de especies, predicción selectiva, fuera de catálogo, KDE geográfico |
| `core/train_quality.py` | Modelo de grado de investigación y logit con errores robustos por clúster |
| `core/stats_tests.py` | McNemar, Cochran Q, DeLong, Friedman + Nemenyi, Nadeau-Bengio, Wilcoxon, bootstrap, chi², Kruskal-Wallis |
| `core/inference.py` | Motor de IA usado por la app |
| `core/db.py` | SQLite con observaciones y validaciones |
| `core/reports.py` | Generación de reportes Excel (.xlsx) y PDF |
| `views/reportes.py` | Página de descarga de reportes |
| `data/` | Datos descargados, imágenes, base local |
| `models/`, `artifacts/` | Modelos entrenados y resultados (JSON) |
| `reports/` | Excel y PDF guardados desde la app |

## Flujo de la demo

1. **Registrar observación**: suba una foto o pulse *Cargar foto de ejemplo aleatoria*, que toma una foto del test con observadores no vistos. La IA devuelve el top-5 de especies, la probabilidad de alcanzar grado de investigación, la plausibilidad geográfica, alertas y una prioridad.
2. **Validación experta**: la cola aparece ordenada por prioridad IA y el experto valida o rechaza. La pestaña de acuerdo muestra el κ de Cohen entre la IA y el experto.
3. **Clasificación de especies**, **Control de calidad** y **Pruebas estadísticas**: muestran los resultados reales obtenidos con el test.
4. **Reportes**: genera y descarga un **Excel** (varias hojas) y un **PDF** ejecutivo con métricas, pruebas y observaciones.

Datos: iNaturalist contributors (2024), https://www.inaturalist.org. Las fotos conservan su licencia CC y su autoría.
