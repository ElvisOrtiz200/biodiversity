"""Descarga de reportes Excel y PDF."""
from datetime import datetime

import streamlit as st

import config
from core.reports import build_excel, build_pdf, collect_summary
from core.ui import sidebar_footer

sidebar_footer()
st.title("📄 Reportes")
st.caption(
    "Exporta un informe con el estado de la plataforma, métricas del motor de IA, "
    "pruebas estadísticas y las observaciones registradas. Formatos: Excel (.xlsx) y PDF."
)

s = collect_summary()
sb, qb = s["sb"], s["qb"]

c = st.columns(4)
c[0].metric("Observaciones en la app", s["obs_plataforma"])
c[1].metric("Validadas / Pendientes", f"{s['n_validadas']} / {s['n_pendientes']}")
if sb:
    c[2].metric("Exactitud clasificador", f"{sb['accuracy']:.1%}")
if qb:
    c[3].metric("AUC calidad", f"{qb['auc']:.3f}")

st.markdown("### Contenido del reporte")
st.markdown("""
| Sección | Excel | PDF |
|---|:---:|:---:|
| Resumen ejecutivo (datos, métricas, semilla) | ✅ | ✅ |
| Comparación de modelos (especies y calidad) | ✅ | ✅ |
| Métricas por especie | ✅ | — |
| Importancia de variables y logit robusto | ✅ | — |
| Pruebas estadísticas (binomial, Friedman, McNemar, DeLong…) | ✅ | ✅ |
| Observaciones de la plataforma | ✅ (todas) | ✅ (últimas 15) |
| Catálogo de especies y manifiesto iNaturalist | ✅ | — |
""")

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
nombre = st.text_input("Nombre del archivo (sin extensión)", f"bioobserva_reporte_{stamp}")

if st.button("Generar Excel y PDF", type="primary", use_container_width=True):
    with st.spinner("Generando reportes..."):
        st.session_state["reporte_xlsx"] = build_excel(s)
        st.session_state["reporte_pdf"] = build_pdf(s)
        st.session_state["reporte_nombre"] = nombre
    st.success("Listos para descargar.")

if "reporte_xlsx" in st.session_state:
    n = st.session_state.get("reporte_nombre", nombre)
    col1, col2, col3 = st.columns(3)
    col1.download_button(
        "📥 Descargar Excel (.xlsx)",
        data=st.session_state["reporte_xlsx"],
        file_name=f"{n}.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        use_container_width=True,
    )
    col2.download_button(
        "📥 Descargar PDF",
        data=st.session_state["reporte_pdf"],
        file_name=f"{n}.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    if col3.button("💾 Guardar ambos en /reports", use_container_width=True):
        xlsx = config.REPORTS_DIR / f"{n}.xlsx"
        pdf = config.REPORTS_DIR / f"{n}.pdf"
        xlsx.write_bytes(st.session_state["reporte_xlsx"])
        pdf.write_bytes(st.session_state["reporte_pdf"])
        st.success(f"Guardados en:\n- `{xlsx}`\n- `{pdf}`")

st.divider()
with st.expander("Vista previa del resumen", expanded=True):
    st.write({
        "Proyecto": s["proyecto"],
        "Generado": s["generado_en"],
        "Fuente": s["fuente"],
        "Observaciones plataforma": s["obs_plataforma"],
        "Acuerdo IA–experto": (
            f"{s['acuerdo_ia_experto']:.1%}" if s["acuerdo_ia_experto"] is not None else "—"
        ),
        "Clasificador": (s["sp"] or {}).get("deploy", "—"),
        "Exactitud / F1 / Top-3": (
            f"{sb['accuracy']:.1%} / {sb['f1_macro']:.3f} / {sb['top3']:.1%}" if sb else "—"
        ),
        "Calidad": (s["qc"] or {}).get("best", "—"),
        "AUC / F1 / Exactitud": (
            f"{qb['auc']:.3f} / {qb['f1']:.3f} / {qb['accuracy']:.1%}" if qb else "—"
        ),
    })

st.caption(f"Los archivos guardados quedan en `{config.REPORTS_DIR}`.")
