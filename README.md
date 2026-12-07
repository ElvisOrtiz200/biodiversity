# BioObserva IA — PRJ-14

Plataforma de ciencia ciudadana para la observación y validación de biodiversidad, con IA para clasificación y control de calidad. Se entrena con **datos públicos reales de iNaturalist** (Perú, 2023-2024, licencias Creative Commons).

## Requisitos

Python 3.10 o superior.

```powershell
pip install -r requirements.txt
```

## Ejecución (3 pasos)

```powershell
python descargar_datos.py     # 1. descarga ~14 400 observaciones y ~1 500 fotos (5-8 min)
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

1. **Registrar observación**: suba una foto o pulse *Cargar foto de ejemplo aleatoria*, que toma una foto del test con observadores no vistos. La IA devuelve el top-5 de especies, la probabilidad de alcanzar grado de investigación, la plausibilidad geográfica, alertas y una prioridad. La sugerencia nunca se confirma automáticamente.
2. **Revisión humana (flujo demostrativo)**: la cola aparece ordenada por prioridad IA y la persona revisora valida o rechaza; la decisión queda registrada con actor, fecha y comentario. La pestaña de acuerdo calcula el κ de Cohen entre la IA y las decisiones registradas en la base local. Los casos de la evaluación del artículo (CP-01 a CP-06) usan un actor de prueba creado por el script (`experto_unt_cp06`) y **no constituyen validación por especialistas externos**; las métricas de los modelos miden concordancia con etiquetas de iNaturalist, no exactitud taxonómica verificada.
3. **Clasificación de especies**, **Control de calidad** y **Pruebas estadísticas**: muestran los resultados reales obtenidos con el test.
4. **Reportes**: genera y descarga un **Excel** (varias hojas) y un **PDF** ejecutivo con métricas, pruebas y observaciones.

## Reproducibilidad del artículo

La versión citada en el manuscrito es la etiqueta `v1.0-articulo`.

```powershell
pip install -r requirements.lock                     # entorno exacto de medición
python descargar_datos.py
python entrenar_modelos.py
python scripts/comparacion_pareada_modelos.py        # variantes, comparación pareada y calibración
python scripts/ablacion_contexto_aislado.py          # aporte aislado del contexto
python scripts/bootstrap_por_observador.py           # IC por clúster (observador)
python scripts/calidad_temporalidad_y_linea_base.py  # sensibilidad temporal y línea base de reglas
python scripts/analisis_ablacion_duplicados.py       # casi-duplicados entre entrenamiento y prueba
python scripts/medir_latencia.py; python scripts/medir_concurrencia.py
python tests/ejecutar_cp.py                          # casos funcionales CP-01 a CP-06
```

`data/procedencia/` contiene los parámetros exactos de las consultas a iNaturalist, los identificadores de ambos conjuntos con su partición y licencia, y los SHA-256 de entradas, modelos y artefactos. Como iNaturalist puede modificar o retirar registros, una descarga posterior puede diferir; los hashes permiten comprobar si los datos coinciden con los del artículo.

Alcance: el repositorio contiene el componente Streamlit evaluado en el artículo. El backend FastAPI y el frontend descritos en el manuscrito no forman parte de este repositorio ni de la evaluación.

## Licencia y datos

Código bajo licencia MIT (`LICENSE`). Datos: iNaturalist contributors (2024), https://www.inaturalist.org. Las fotos y observaciones conservan la licencia elegida por cada autor y no se redistribuyen en este repositorio.
