from datetime import date, datetime, time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

import config
from core import db
from core.ui import get_engine, load_images_raw, require, sidebar_footer

sidebar_footer()
st.title("📸 Registrar observación")
st.caption("El motor de IA analiza la observación al instante y la envía a la cola de validación experta.")

engine = get_engine()
require(engine, "el motor de IA entrenado")
classes = engine.species["classes"]
common = engine.species["common_names"]
fmt = lambda s: f"{s} — {common.get(s, '')}" if s in common else s

iraw = load_images_raw()
with st.sidebar:
    st.markdown("### Probar con una foto real")
    st.caption("Fotos del conjunto de test (observadores no vistos en entrenamiento).")
    if st.button("Cargar foto de ejemplo aleatoria", use_container_width=True):
        ex_path = config.ARTIFACTS_DIR / "especies_test_pred.parquet"
        ex = pd.read_parquet(ex_path) if ex_path.exists() else iraw
        row = ex.sample(1).iloc[0]
        meta = iraw.set_index("id").loc[row["id"]]
        st.session_state["ejemplo"] = {
            "path": row["image_path"], "lat": float(meta["latitude"]), "lon": float(meta["longitude"]),
            "fecha": pd.to_datetime(meta["observed_on"]).date(), "real": row["taxon_name"],
            "acc": float(meta["positional_accuracy"]) if pd.notna(meta["positional_accuracy"]) else 10.0}
    if "ejemplo" in st.session_state and st.button("Quitar ejemplo", use_container_width=True):
        del st.session_state["ejemplo"]

ex = st.session_state.get("ejemplo")
col_form, col_res = st.columns([1, 1.2])
with col_form:
    up = st.file_uploader("Foto del organismo", type=["jpg", "jpeg", "png", "webp"])
    img = None
    if up is not None:
        img = Image.open(up).convert("RGB")
    elif ex:
        img = Image.open(ex["path"]).convert("RGB")
        st.info(f"Usando foto de ejemplo. Especie real (comunidad iNaturalist): **{fmt(ex['real'])}**")
    if img is not None:
        st.image(img, use_container_width=True)

    with st.form("obs"):
        observador = st.text_input("Nombre del observador", value="ciudadano_demo")
        c1, c2 = st.columns(2)
        lat = c1.number_input("Latitud", value=ex["lat"] if ex else -8.1116, format="%.5f",
                              min_value=-90.0, max_value=90.0)
        lon = c2.number_input("Longitud", value=ex["lon"] if ex else -79.0288, format="%.5f",
                              min_value=-180.0, max_value=180.0)
        c3, c4 = st.columns(2)
        fecha = c3.date_input("Fecha de observación", value=ex["fecha"] if ex else date.today())
        hora = c4.time_input("Hora", value=time(9, 30))
        prec = st.slider("Precisión GPS (m)", 1, 5000, int(ex["acc"]) if ex else 15)
        propuesta = st.selectbox("Especie propuesta por el ciudadano (opcional)",
                                 ["(No sé / dejar a la IA)"] + classes, format_func=fmt)
        desc = st.text_area("Descripción / notas de campo", "")
        with st.expander("Perfil del observador (para el control de calidad)"):
            n_obs = st.number_input("Observaciones previas", 0, 100000, 25)
            n_ids = st.number_input("Identificaciones hechas a otros", 0, 100000, 10)
            n_sp = st.number_input("Especies registradas", 0, 20000, 15)
            cuenta = st.date_input("Fecha de creación de la cuenta", value=date(2023, 1, 1))
            n_fotos = st.number_input("Número de fotos adjuntas", 1, 20, 1)
            cautivo = st.checkbox("Organismo cautivo o cultivado")
            oculto = st.checkbox("Ocultar ubicación exacta")
        enviar = st.form_submit_button("Analizar y registrar", type="primary", use_container_width=True)

with col_res:
    if enviar:
        if img is None:
            st.error("Suba una foto o cargue un ejemplo.")
            st.stop()
        prop = None if propuesta.startswith("(") else propuesta
        now = datetime.now()
        form = {
            "positional_accuracy": prec, "obscured": oculto, "captive": cautivo,
            "time_observed_at": datetime.combine(fecha, hora).isoformat() + "-05:00",
            "observed_on": fecha.isoformat(), "created_at": now.isoformat() + "-05:00",
            "latitude": lat, "longitude": lon, "n_photos": n_fotos, "description": desc,
            "photo_width": img.width, "photo_height": img.height,
            "user_observations_count": n_obs, "user_identifications_count": n_ids,
            "user_species_count": n_sp, "user_created_at": cuenta.isoformat() + "T00:00:00+00:00",
            "proposed_species": prop, "owner_id_rank": "ninguno",
        }
        with st.spinner("Ejecutando motor de IA..."):
            r = engine.assess(img, form)

        st.markdown("### Resultado del motor de IA")
        m1, m2, m3 = st.columns(3)
        m1.metric("Especie sugerida", common.get(r["species"], r["species"]), help=r["species"])
        m2.metric("Confianza", f"{r['confidence']:.1%}")
        m3.metric("P(grado de investigación)", f"{r['p_research']:.1%}")
        m4, m5, m6 = st.columns(3)
        m4.metric("Plausibilidad geográfica",
                  f"P{r['geo_percentile']:.0f}" if r["geo_percentile"] is not None else "—")
        m5.metric("Similitud con el catálogo", f"{r['similarity']:.2f}")
        m6.metric("Prioridad de revisión", f"{r['priority']:.0f}/100")

        top = pd.DataFrame(r["top"], columns=["especie", "probabilidad"])
        top["nombre"] = top["especie"].map(lambda s: f"{common.get(s, s)} ({s})")
        fig = px.bar(top[::-1], x="probabilidad", y="nombre", orientation="h", text_auto=".1%",
                     color="probabilidad", color_continuous_scale="Greens", range_x=[0, 1])
        fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), coloraxis_showscale=False,
                          yaxis_title=None)
        st.plotly_chart(fig, use_container_width=True)

        color = {"Consistente: validación rápida sugerida": "success", "Revisión estándar": "info"}
        getattr(st, color.get(r["recommendation"], "warning"))(f"**{r['recommendation']}**")
        for a in r["alerts"]:
            st.markdown(f"- ⚠️ {a}")
        if ex:
            ok = r["species"] == ex["real"]
            st.markdown(f"Comparación con la comunidad: {'✅ coincide' if ok else '❌ no coincide'} "
                        f"(real: *{ex['real']}*)")

        dest = config.UPLOADS_DIR / f"obs_{now:%Y%m%d_%H%M%S_%f}.jpg"
        img.save(dest, "JPEG", quality=90)
        oid = db.insert_observation({
            "observador": observador, "especie_propuesta": prop, "fecha_observacion": fecha.isoformat(),
            "latitud": lat, "longitud": lon, "precision_m": prec, "descripcion": desc,
            "imagen": str(dest), "ia_especie": r["species"], "ia_confianza": r["confidence"],
            "ia_top5": r["top"], "ia_prob_rg": r["p_research"], "ia_geo_percentil": r["geo_percentile"],
            "ia_similitud": r["similarity"], "ia_alertas": r["alerts"], "ia_prioridad": r["priority"],
            "ia_recomendacion": r["recommendation"],
        })
        st.success(f"Observación #{oid} registrada con estado **Pendiente** de validación experta.")

        g = engine.species["geo"].get(prop or r["species"])
        ref = iraw[iraw["taxon_name"] == (prop or r["species"])][["latitude", "longitude"]]
        if len(ref):
            ref = ref.assign(tipo="Registros validados de la especie")
            pt = pd.DataFrame({"latitude": [lat], "longitude": [lon], "tipo": ["Nueva observación"]})
            mp = px.scatter_map(pd.concat([ref, pt]), lat="latitude", lon="longitude", color="tipo",
                                zoom=4, height=320, color_discrete_sequence=["#1565C0", "#C62828"],
                                map_style="open-street-map")
            mp.update_layout(margin=dict(l=0, r=0, t=0, b=0), legend=dict(orientation="h"))
            st.plotly_chart(mp, use_container_width=True)
    else:
        st.info("Complete el formulario (o cargue una foto de ejemplo desde la barra lateral) y pulse "
                "**Analizar y registrar**.")
        with st.expander("Especies que reconoce el motor de IA", expanded=True):
            st.dataframe(pd.DataFrame({"Especie": classes, "Nombre común": [common.get(c) for c in classes]}),
                         hide_index=True, use_container_width=True)
