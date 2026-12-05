import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from core.ui import GRADE_ES, load_images_raw, load_quality_raw, require, sidebar_footer

sidebar_footer()
st.title("🗺️ Exploración de datos")
st.caption("Observaciones reales de iNaturalist en Perú (2023-2024), muestreadas aleatoriamente por mes y grado de calidad.")

df = load_quality_raw()
require(df, "el dataset de observaciones")
df = df.copy()
df["grado"] = df["quality_grade"].map(GRADE_ES)
df["fecha"] = pd.to_datetime(df["observed_on"], errors="coerce")
df["mes"] = df["fecha"].dt.to_period("M").astype(str)

with st.sidebar:
    grados = st.multiselect("Grado de calidad", list(GRADE_ES.values()), default=list(GRADE_ES.values()))
    taxa = st.multiselect("Grupo taxonómico", sorted(df["iconic_taxon"].dropna().unique()))
d = df[df["grado"].isin(grados)]
if taxa:
    d = d[d["iconic_taxon"].isin(taxa)]

c = st.columns(5)
c[0].metric("Observaciones", f"{len(d):,}")
c[1].metric("Observadores", f"{d['user_id'].nunique():,}")
c[2].metric("Taxones", f"{d['taxon_id'].nunique():,}")
c[3].metric("Especies (rango species)", f"{d.loc[d['taxon_rank'] == 'species', 'taxon_id'].nunique():,}")
c[4].metric("% grado de investigación", f"{(d['quality_grade'] == 'research').mean():.1%}")

t1, t2, t3, t4 = st.tabs(["Mapa", "Taxonomía y calidad", "Temporal", "Observadores"])
with t1:
    m = d.dropna(subset=["latitude", "longitude"])
    fig = px.scatter_map(m.sample(min(len(m), 6000), random_state=0), lat="latitude", lon="longitude",
                         color="grado", hover_name="taxon_name", hover_data=["common_name", "user_login"],
                         zoom=4.2, center={"lat": -9.2, "lon": -75}, height=600, opacity=0.6,
                         map_style="open-street-map",
                         color_discrete_map={"Grado de investigación": "#2E7D32", "Necesita ID": "#F9A825",
                                             "Casual": "#757575"})
    fig.update_layout(margin=dict(l=0, r=0, t=0, b=0))
    st.plotly_chart(fig, use_container_width=True)
with t2:
    a, b = st.columns(2)
    ct = d.groupby(["iconic_taxon", "grado"]).size().reset_index(name="n")
    a.plotly_chart(px.bar(ct, x="n", y="iconic_taxon", color="grado", orientation="h",
                          title="Observaciones por grupo taxonómico y grado",
                          color_discrete_sequence=["#757575", "#2E7D32", "#F9A825"]),
                   use_container_width=True)
    pr = d.groupby("iconic_taxon")["quality_grade"].apply(lambda s: (s == "research").mean()).sort_values()
    b.plotly_chart(px.bar(pr, orientation="h", title="Proporción que alcanza grado de investigación",
                          labels={"value": "proporción", "iconic_taxon": ""}), use_container_width=True)
    top = d[d["quality_grade"] == "research"]["taxon_name"].value_counts().head(20)
    st.plotly_chart(px.bar(top[::-1], orientation="h", title="20 taxones más observados (grado de investigación)",
                           labels={"value": "observaciones", "taxon_name": ""}), use_container_width=True)
with t3:
    ts = d.groupby(["mes", "grado"]).size().reset_index(name="n")
    st.plotly_chart(px.line(ts, x="mes", y="n", color="grado", markers=True,
                            title="Observaciones de la muestra por mes"), use_container_width=True)
    tt = pd.to_datetime(d["time_observed_at"], errors="coerce", utc=True).dt.tz_convert("America/Lima").dt.hour
    st.plotly_chart(px.histogram(tt.dropna(), nbins=24, title="Hora del día de la observación (hora de Lima)",
                                 labels={"value": "hora"}), use_container_width=True)
with t4:
    a, b = st.columns(2)
    per_user = d.groupby("user_id").size()
    a.plotly_chart(px.histogram(np.log10(per_user), nbins=40,
                                title="Observaciones por usuario en la muestra (log10)",
                                labels={"value": "log10(n)"}), use_container_width=True)
    dd = d.assign(exp=np.log10(d["user_observations_count"].fillna(0) + 1))
    b.plotly_chart(px.box(dd, x="grado", y="exp", color="grado",
                          title="Experiencia del observador (log10 obs. totales)"), use_container_width=True)
    pa = d.assign(pa=np.log10(d["positional_accuracy"].clip(lower=1)))
    st.plotly_chart(px.violin(pa.dropna(subset=["pa"]), x="grado", y="pa", box=True, color="grado",
                              title="Precisión GPS declarada (log10 m)"), use_container_width=True)

st.subheader("Muestra de imágenes de entrenamiento")
im = load_images_raw()
if im is not None:
    sp = st.selectbox("Especie", sorted(im["taxon_name"].unique()))
    s = im[im["taxon_name"] == sp].head(12)
    cols = st.columns(6)
    for i, (_, r) in enumerate(s.iterrows()):
        cols[i % 6].image(r["image_path"], caption=f"@{r['user_login']}", use_container_width=True)
    st.caption("Fotos con licencia Creative Commons; autoría indicada bajo cada imagen.")
