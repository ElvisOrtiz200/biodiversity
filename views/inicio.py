import json

import streamlit as st

import config
from core import db
from core.ui import load_json, load_images_raw, load_quality_raw, sidebar_footer

sidebar_footer()
st.title("🦜 BioObserva IA")
st.subheader("Plataforma de ciencia ciudadana para observación y validación de biodiversidad")
st.markdown(
    "Los ciudadanos registran fotos de organismos; un **motor de IA** sugiere la especie, "
    "estima la **calidad** del registro y detecta **anomalías**; finalmente, una persona "
    "**validadora experta** decide. La IA prioriza y aporta evidencia, pero no sustituye la decisión humana."
)

sp = load_json("especies_resultados.json")
qc = load_json("calidad_resultados.json")
qraw, iraw = load_quality_raw(), load_images_raw()
obs = db.load()

c = st.columns(5)
c[0].metric("Observaciones reales (calidad)", f"{len(qraw):,}" if qraw is not None else "—")
c[1].metric("Fotos de entrenamiento", f"{len(iraw):,}" if iraw is not None else "—")
c[2].metric("Especies en el catálogo IA", sp["n_species"] if sp else "—")
if sp:
    best = next(r for r in sp["test"] if r["modelo"] == sp["deploy"])
    c[3].metric("Exactitud clasificador (test)", f"{best['accuracy']:.1%}",
                help=f"IC 95 %: {best['acc_ci_low']:.1%} – {best['acc_ci_high']:.1%}")
if qc:
    bq = next(r for r in qc["test"] if r["modelo"] == qc["best"])
    c[4].metric("AUC control de calidad (test)", f"{bq['auc']:.3f}",
                help=f"IC 95 %: {bq['auc_ci_low']:.3f} – {bq['auc_ci_high']:.3f}")

st.divider()
col1, col2 = st.columns([3, 2])
with col1:
    st.markdown("### Flujo de la plataforma")
    st.graphviz_chart("""
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#E8F5E9", fontname="Helvetica"];
  A [label="Ciudadano registra\\nfoto + ubicación"];
  B [label="Motor IA", fillcolor="#BBDEFB"];
  B1 [label="Clasificador de especies\\nResNet50 + EfficientNet-B0\\n+ metadatos"];
  B2 [label="Control de calidad\\nP(grado de investigación)"];
  B3 [label="Plausibilidad geográfica\\ny fuera de catálogo"];
  C [label="Prioridad y alertas", fillcolor="#FFF9C4"];
  D [label="Cola de validación\\nexperta"];
  E [label="Registro validado\\no rechazado", shape=cylinder, fillcolor="#C8E6C9"];
  A -> B; B -> B1; B -> B2; B -> B3; B1 -> C; B2 -> C; B3 -> C; C -> D; D -> E;
}
""")
    st.markdown("""
| Rol | Qué hace en la plataforma |
|---|---|
| Ciudadano observador | Registra observaciones con foto y recibe sugerencias inmediatas |
| Validador experto | Revisa la cola priorizada por la IA y decide |
| Investigador | Explora datos, métricas y pruebas estadísticas |
""")
with col2:
    st.markdown("### Estado de la plataforma local")
    st.metric("Observaciones registradas en la app", len(obs))
    if len(obs):
        st.bar_chart(obs["estado"].value_counts())
    man = config.RAW_DIR / "manifest.json"
    if man.exists():
        with st.expander("Manifiesto del dataset público"):
            st.json(json.loads(man.read_text(encoding="utf-8")))
