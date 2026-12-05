import io
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import cohen_kappa_score

from core import db
from core.stats_tests import wilson_ci
from core.ui import get_engine, sidebar_footer

sidebar_footer()
st.title("✅ Validación experta")
st.caption("Cola ordenada por la prioridad calculada por la IA. La decisión final es siempre humana.")

engine = get_engine()
classes = engine.species["classes"] if engine else []
common = engine.species["common_names"] if engine else {}

with st.sidebar:
    validador = st.text_input("Validador experto", value="experto_unt")
    orden = st.radio("Ordenar cola por", ["Prioridad IA (desc.)", "Más antiguas primero"])

tab_cola, tab_hist, tab_acuerdo = st.tabs(["Cola pendiente", "Historial", "Acuerdo IA vs. experto"])

with tab_cola:
    pend = db.load("Pendiente")
    if pend.empty:
        st.info("No hay observaciones pendientes. Registre algunas en **Registrar observación**.")
    else:
        pend = pend.sort_values("ia_prioridad", ascending=False) if orden.startswith("Prioridad") \
            else pend.sort_values("id")
        st.markdown(f"**{len(pend)}** observaciones pendientes")
        for _, o in pend.iterrows():
            alerts = json.loads(o["ia_alertas"] or "[]")
            top = json.loads(o["ia_top5"] or "[]")
            badge = "🔴" if o["ia_prioridad"] >= 50 else ("🟡" if alerts else "🟢")
            with st.expander(f"{badge} #{o['id']} · {common.get(o['ia_especie'], o['ia_especie'])} · "
                             f"prioridad {o['ia_prioridad']:.0f} · {o['observador']}"):
                c1, c2, c3 = st.columns([1, 1.2, 1.2])
                if o["imagen"] and Path(o["imagen"]).exists():
                    c1.image(o["imagen"], use_container_width=True)
                c2.markdown(f"**Propuesta ciudadana:** {o['especie_propuesta'] or '—'}  \n"
                            f"**IA:** *{o['ia_especie']}* ({o['ia_confianza']:.1%})  \n"
                            f"**P(grado investigación):** {o['ia_prob_rg']:.1%}  \n"
                            f"**Percentil geográfico:** "
                            f"{'—' if pd.isna(o['ia_geo_percentil']) else f'{o.ia_geo_percentil:.1f}'}  \n"
                            f"**Fecha / lugar:** {o['fecha_observacion']} · "
                            f"({o['latitud']:.4f}, {o['longitud']:.4f}) ±{o['precision_m']:.0f} m  \n"
                            f"**Recomendación:** {o['ia_recomendacion']}")
                for a in alerts:
                    c2.caption(f"⚠️ {a}")
                if top:
                    c2.caption("Top-5 IA: " + " · ".join(f"{s} {p:.0%}" for s, p in top))
                with c3.form(f"val_{o['id']}"):
                    default = o["especie_propuesta"] or o["ia_especie"]
                    opts = classes + ["Otra especie (fuera del catálogo)"]
                    esp = st.selectbox("Especie validada", opts,
                                       index=opts.index(default) if default in opts else 0, key=f"e{o['id']}")
                    com = st.text_input("Comentario", key=f"c{o['id']}")
                    b1, b2 = st.columns(2)
                    ok = b1.form_submit_button("Validar", type="primary", use_container_width=True)
                    ko = b2.form_submit_button("Rechazar", use_container_width=True)
                    if ok or ko:
                        db.validate(int(o["id"]), "Validada" if ok else "Rechazada",
                                    esp if ok else None, validador, com)
                        st.rerun()

with tab_hist:
    allobs = db.load()
    done = allobs[allobs["estado"] != "Pendiente"]
    if done.empty:
        st.info("Aún no hay validaciones.")
    else:
        st.dataframe(done[["id", "observador", "especie_propuesta", "ia_especie", "ia_confianza",
                           "estado", "especie_validada", "validador", "validado_en", "comentario"]],
                     hide_index=True, use_container_width=True)
        d1, d2 = st.columns(2)
        d1.download_button("Descargar CSV", done.to_csv(index=False).encode("utf-8"),
                           "validaciones.csv", "text/csv", use_container_width=True)
        buf = io.BytesIO()
        done.to_excel(buf, index=False, engine="openpyxl")
        d2.download_button("Descargar Excel", buf.getvalue(), "validaciones.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                           use_container_width=True)
        st.caption("Para el informe completo (métricas + pruebas) use la página **Reportes**.")
    with st.popover("Administración"):
        if st.button("Borrar todas las observaciones locales", type="secondary"):
            db.delete_all()
            st.rerun()

with tab_acuerdo:
    v = db.load("Validada")
    if len(v) < 2:
        st.info("Se necesitan al menos 2 observaciones validadas para medir el acuerdo IA–experto.")
    else:
        hit = (v["ia_especie"] == v["especie_validada"])
        lo, hi = wilson_ci(int(hit.sum()), len(v))
        c1, c2, c3 = st.columns(3)
        c1.metric("Acuerdo IA = experto", f"{hit.mean():.1%}", help=f"IC 95 % Wilson: {lo:.1%} – {hi:.1%}")
        kappa = cohen_kappa_score(v["ia_especie"], v["especie_validada"]) if v["especie_validada"].nunique() > 1 else float("nan")
        c2.metric("κ de Cohen", f"{kappa:.3f}" if pd.notna(kappa) else "n/a")
        c3.metric("Validadas", len(v))
        v = v.assign(acierto=hit.map({True: "IA acertó", False: "IA falló"}))
        fig = px.box(v, x="acierto", y="ia_confianza", points="all", color="acierto",
                     title="Confianza de la IA según acierto frente al experto")
        st.plotly_chart(fig, use_container_width=True)
