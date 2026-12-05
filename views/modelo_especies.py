import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from core.ui import load_json, require, sidebar_footer

sidebar_footer()
st.title("🧠 Clasificación de especies por imagen")
r = load_json("especies_resultados.json")
require(r, "el resultado del entrenamiento de especies")

st.markdown(
    f"Transferencia de aprendizaje con **{r['n']} fotos reales** de **{r['n_species']} especies** "
    f"({r['n_users']} observadores). Test: **{r['n_test']} fotos de observadores nunca vistos** en el entrenamiento "
    f"(split agrupado por usuario)."
)

test = pd.DataFrame(r["test"])
dep = test[test["modelo"] == r["deploy"]].iloc[0]
c = st.columns(5)
c[0].metric("Exactitud", f"{dep['accuracy']:.1%}", help=f"IC95 Wilson {dep['acc_ci_low']:.1%}–{dep['acc_ci_high']:.1%}")
c[1].metric("F1 macro", f"{dep['f1_macro']:.3f}", help=f"IC95 bootstrap {dep['f1_ci_low']:.3f}–{dep['f1_ci_high']:.3f}")
c[2].metric("Top-3", f"{dep['top3']:.1%}")
c[3].metric("κ de Cohen", f"{dep['kappa']:.3f}")
c[4].metric("MCC", f"{dep['mcc']:.3f}")
st.caption(f"Modelo desplegado en la plataforma: **{r['deploy']}**.")

t1, t2, t3, t4 = st.tabs(["Comparación de modelos", "Matriz de confusión", "Por especie", "Control por confianza"])
with t1:
    show = test.copy()
    show["Exactitud (IC95)"] = show.apply(lambda x: f"{x.accuracy:.3f} [{x.acc_ci_low:.3f}, {x.acc_ci_high:.3f}]", axis=1)
    show["F1 macro (IC95)"] = show.apply(lambda x: f"{x.f1_macro:.3f} [{x.f1_ci_low:.3f}, {x.f1_ci_high:.3f}]", axis=1)
    show["F1 CV (media ± DE)"] = show.apply(lambda x: f"{x.cv_f1_media:.3f} ± {x.cv_f1_sd:.3f}", axis=1)
    st.dataframe(show[["modelo", "Exactitud (IC95)", "F1 macro (IC95)", "top3", "top5", "kappa", "mcc",
                       "F1 CV (media ± DE)"]].round(3), hide_index=True, use_container_width=True)
    fig = go.Figure()
    for _, x in test.iterrows():
        fig.add_trace(go.Scatter(x=[x.f1_macro], y=[x.modelo], mode="markers", marker_size=12,
                                 error_x=dict(type="data", symmetric=False, array=[x.f1_ci_high - x.f1_macro],
                                              arrayminus=[x.f1_macro - x.f1_ci_low]), name=x.modelo))
    fig.update_layout(title="F1 macro en test con IC 95 % (bootstrap, 2000 réplicas)", showlegend=False, height=320)
    st.plotly_chart(fig, use_container_width=True)
    cv = pd.DataFrame(r["cv_f1"]).melt(var_name="modelo", value_name="F1 macro")
    st.plotly_chart(px.box(cv, x="modelo", y="F1 macro", points="all", color="modelo",
                           title=f"F1 macro por fold (CV {config.CV_FOLDS} folds agrupada por observador)"),
                    use_container_width=True)
with t2:
    cm = np.array(r["confusion"])
    norm = st.toggle("Normalizar por fila (recall)", value=True)
    z = cm / cm.sum(1, keepdims=True) if norm else cm
    names = [f"{r['common_names'].get(s, s)}" for s in r["classes"]]
    fig = px.imshow(z, x=names, y=names, color_continuous_scale="Greens", text_auto=".2f" if norm else True,
                    labels=dict(x="Predicha", y="Real"), aspect="auto", height=750)
    st.plotly_chart(fig, use_container_width=True)
with t3:
    rep = pd.DataFrame(r["report"]).T
    rep = rep.loc[r["classes"]].reset_index().rename(columns={"index": "especie"})
    rep["nombre común"] = rep["especie"].map(r["common_names"])
    st.dataframe(rep[["especie", "nombre común", "precision", "recall", "f1-score", "support"]].round(3)
                 .sort_values("f1-score"), hide_index=True, use_container_width=True)
    st.plotly_chart(px.bar(rep.sort_values("f1-score"), x="f1-score", y="nombre común", orientation="h",
                           color="f1-score", color_continuous_scale="RdYlGn", height=600), use_container_width=True)
    p = config.ARTIFACTS_DIR / "especies_test_pred.parquet"
    if p.exists():
        ex = pd.read_parquet(p)
        st.markdown("**Errores del modelo en test**")
        err = ex[ex["taxon_name"] != ex["pred"]].sort_values("conf", ascending=False).head(12)
        cols = st.columns(6)
        for i, (_, e) in enumerate(err.iterrows()):
            cols[i % 6].image(e["image_path"], use_container_width=True,
                              caption=f"Real: {e['taxon_name']}\nIA: {e['pred']} ({e['conf']:.0%})")
with t4:
    sel = r["selective"]
    st.markdown(
        "La IA solo **acepta automáticamente** una sugerencia si su confianza supera un umbral elegido con "
        f"predicciones fuera de fold del entrenamiento para lograr ≥ {sel['objetivo_exactitud']:.0%} de exactitud. "
        "El resto va a revisión experta prioritaria."
    )
    a, b, c3, d = st.columns(4)
    a.metric("Umbral de confianza", f"{sel['umbral']:.2f}")
    b.metric("Cobertura automática (test)", f"{sel['cobertura_test']:.1%}")
    ci = sel.get("exactitud_ci") or [np.nan, np.nan]
    c3.metric("Exactitud en aceptadas", f"{sel['exactitud_aceptadas']:.1%}", help=f"IC95 {ci[0]:.1%}–{ci[1]:.1%}")
    d.metric("Exactitud en enviadas a revisión", f"{sel['exactitud_revision']:.1%}")
    rc = pd.concat([pd.DataFrame(r["risk_coverage_oof"]).assign(conjunto="CV (fuera de fold)"),
                    pd.DataFrame(r["risk_coverage_test"]).assign(conjunto="Test")])
    fig = px.line(rc, x="cobertura", y="exactitud", color="conjunto", hover_data=["umbral"],
                  title="Curva exactitud–cobertura (predicción selectiva)")
    fig.add_hline(y=sel["objetivo_exactitud"], line_dash="dot")
    st.plotly_chart(fig, use_container_width=True)
    ct = r["confidence_test"]
    st.markdown(f"La confianza separa aciertos de errores: AUROC = **{ct['auc_confianza']:.3f}**, "
                f"mediana en aciertos {ct['mediana_aciertos']:.2f} vs. errores {ct['mediana_errores']:.2f} "
                f"(Mann-Whitney unilateral p = {ct['p_value']:.2e}).")
