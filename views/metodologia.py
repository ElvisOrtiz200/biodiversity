import json

import streamlit as st

import config
from core.ui import load_json, sidebar_footer

sidebar_footer()
st.title("📚 Metodología (CRISP-DM)")
sp = load_json("especies_resultados.json") or {}
qc = load_json("calidad_resultados.json") or {}

st.markdown(f"""
### 1. Comprensión del negocio
Las plataformas de ciencia ciudadana reciben miles de registros cuya identificación debe verificarse.
La validación experta es el cuello de botella. **Objetivo**: un motor de IA que (a) sugiera la especie desde la foto,
(b) estime la calidad del registro y (c) detecte anomalías, para **priorizar la cola del validador experto**.
La IA no cambia el estado de una observación: solo la persona validadora lo hace.

### 2. Comprensión de los datos
- **Fuente**: API pública v1 de [iNaturalist](https://www.inaturalist.org) (`place_id={config.PLACE_ID}`, {config.PLACE_NAME}),
  observaciones con foto entre {config.DATE_FROM} y {config.DATE_TO}.
- **Dataset de calidad**: muestra aleatoria (`order_by=random`) de hasta 200 observaciones por mes y por grado
  (*research*, *needs_id*, *casual*) → {qc.get('n', '—')} observaciones, {qc.get('n_users', '—')} observadores.
  El muestreo estratificado por grado hace que la prevalencia de *research* ({qc.get('rg_rate', 0):.1%}) difiera de la poblacional.
- **Dataset de imágenes**: las {config.N_SPECIES} especies con más registros en grado de investigación en el periodo;
  hasta {config.IMGS_PER_SPECIES} fotos aleatorias por especie con licencia Creative Commons, con un máximo de
  {config.MAX_PER_USER_SPECIES} fotos por observador y especie para evitar pseudo-replicación → {sp.get('n', '—')} imágenes.
  Las subespecies se agrupan en su especie.
  La etiqueta es el **consenso comunitario** (grado de investigación), no una identificación individual.

### 3. Preparación
- Variables del control de calidad: precisión GPS, ocultamiento, cautiverio, hora y mes (codificación cíclica),
  coordenadas, n.º de fotos/sonidos, longitud de la descripción, megapíxeles, retraso en subir, experiencia del observador,
  nivel taxonómico y grupo de la identificación propia, uso de la sugerencia de visión, app y licencia.
- **Excluidas por fuga**: número de identificaciones, acuerdos/desacuerdos, comentarios y favoritos
  (se generan después del registro y determinan el grado).
- Imágenes: redimensionadas a 384 px, recorte central 224 px, normalización ImageNet, TTA con reflejo horizontal.

### 4. Modelado
| Componente | Modelos comparados |
|---|---|
| Clasificador de especies | ResNet50 + regresión logística · EfficientNet-B0 + RL · Ensemble · **Fusión multimodal** (ambos embeddings + mes + coordenadas) |
| Control de calidad | Regresión logística · Random Forest · HistGradientBoosting · XGBoost |
| Plausibilidad geográfica | KDE con distancia haversine por especie (ancho de banda ≈ 130 km) |
| Fuera de catálogo | Similitud coseno con el centroide de la clase (umbral = percentil 2 del entrenamiento) |

### 5. Evaluación
- Test del 20 % **agrupado por observador** (StratifiedGroupKFold) — mide la generalización a personas nuevas.
- Validación cruzada agrupada en el train (5 folds para especies; 5×2 para calidad).
- Métricas con IC 95 %: exactitud (Wilson), F1 macro y AUC (bootstrap), top-k, κ de Cohen, MCC, Brier.
- Pruebas: binomial, Friedman + Nemenyi, Nadeau-Bengio, Wilcoxon, McNemar, Cochran Q, DeLong,
  Spiegelhalter, chi², Kruskal-Wallis, logit con errores robustos por clúster; Holm para comparaciones múltiples.
- Predicción selectiva: el umbral de confianza se fija con predicciones fuera de fold para lograr ≥ 95 % de exactitud
  en las sugerencias aceptadas.

### 6. Despliegue
Aplicación Streamlit con base SQLite local: registro ciudadano → motor de IA → cola priorizada → validación experta,
con medición del acuerdo IA–experto (κ de Cohen) sobre las decisiones reales de la plataforma.

### Limitaciones
- El catálogo de especies se limita a las {config.N_SPECIES} más frecuentes; otras especies se señalan como "fuera de catálogo".
- La experiencia del observador se toma del perfil actual (fecha de descarga), no de la fecha del registro.
- Las especies dominantes son urbanas y costeras (sesgo propio de la participación ciudadana en Perú).
- La etiqueta comunitaria puede contener errores; el grado de investigación es un proxy de validez.

### Reproducibilidad
```
python descargar_datos.py     # descarga el dataset público (~5 min)
python entrenar_modelos.py    # entrena y evalúa (~5-10 min en CPU)
streamlit run app.py
```
Semilla: {config.SEED}. Bootstrap: {config.N_BOOT} réplicas.
""")
man = config.RAW_DIR / "manifest.json"
if man.exists():
    st.json(json.loads(man.read_text(encoding="utf-8")))
st.markdown("**Cita del dataset**: iNaturalist contributors, iNaturalist (2024). Observaciones de iNaturalist "
            "con licencias Creative Commons. https://www.inaturalist.org")
