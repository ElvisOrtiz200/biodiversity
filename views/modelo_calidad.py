import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from core.ui import load_json, pval, require, sidebar_footer

sidebar_footer()
st.title("🛡️ Control de calidad de observaciones")
r = load_json("calidad_resultados.json")
require(r, "el resultado del entrenamiento de calidad")

st.markdown(
    "El modelo estima la probabilidad de que una observación alcance el **grado de investigación** "
    "(consenso comunitario ≥ 2/3 a nivel de especie) usando **solo información disponible al registrarla**: "
    "metadatos de la foto y GPS, la identificación propuesta por el ciudadano y su experiencia. "
    f"Datos: **{r['n']:,} observaciones reales** de **{r['n_users']:,} observadores**; test con observadores no vistos "
    f"({r['n_test']:,} obs.)."
)
test = pd.DataFrame(r["test"])
b = test[test["modelo"] == r["best"]].iloc[0]
c = st.columns(5)
c[0].metric("Mejor modelo", r["best"])
c[1].metric("AUC-ROC", f"{b['auc']:.3f}", help=f"IC95 bootstrap {b['auc_ci_low']:.3f}–{b['auc_ci_high']:.3f}")
c[2].metric("F1", f"{b['f1']:.3f}", help=f"IC95 {b['f1_ci_low']:.3f}–{b['f1_ci_high']:.3f}")
c[3].metric("Exactitud", f"{b['accuracy']:.1%}", help=f"IC95 Wilson {b['acc_ci_low']:.1%}–{b['acc_ci_high']:.1%}")
c[4].metric("Brier", f"{b['brier']:.3f}")

t1, t2, t3, t4 = st.tabs(["Comparación", "Curvas y calibración", "Importancia de variables", "Logit robusto (inferencia)"])
with t1:
    s = test.copy()
    s["AUC (IC95)"] = s.apply(lambda x: f"{x.auc:.3f} [{x.auc_ci_low:.3f}, {x.auc_ci_high:.3f}]", axis=1)
    s["F1 (IC95)"] = s.apply(lambda x: f"{x.f1:.3f} [{x.f1_ci_low:.3f}, {x.f1_ci_high:.3f}]", axis=1)
    s["AUC CV (media ± DE)"] = s.apply(lambda x: f"{x.cv_auc_media:.3f} ± {x.cv_auc_sd:.3f}", axis=1)
    st.dataframe(s[["modelo", "AUC (IC95)", "pr_auc", "F1 (IC95)", "accuracy", "kappa", "mcc", "brier",
                    "umbral", "AUC CV (media ± DE)"]].round(3), hide_index=True, use_container_width=True)
    cv = pd.DataFrame(r["cv_auc"]).melt(var_name="modelo", value_name="AUC")
    st.plotly_chart(px.box(cv, x="modelo", y="AUC", points="all", color="modelo",
                           title="AUC por fold (CV 5×2 estratificada y agrupada por observador)"),
                    use_container_width=True)
    cm = np.array(r["confusion"])
    st.plotly_chart(px.imshow(cm, x=["No RG", "RG"], y=["No RG", "RG"], text_auto=True,
                              color_continuous_scale="Blues", labels=dict(x="Predicho", y="Real"),
                              title=f"Matriz de confusión — {r['best']} (umbral {b['umbral']:.2f})", height=380),
                    use_container_width=True)
with t2:
    a, bb = st.columns(2)
    fig = go.Figure()
    for m, cur in r["roc_all"].items():
        auc = test.set_index("modelo").loc[m, "auc"]
        fig.add_trace(go.Scatter(x=cur["fpr"], y=cur["tpr"], name=f"{m} (AUC={auc:.3f})"))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), showlegend=False))
    fig.update_layout(title="Curvas ROC (test)", xaxis_title="1 - especificidad", yaxis_title="Sensibilidad",
                      legend=dict(x=0.4, y=0.05))
    a.plotly_chart(fig, use_container_width=True)
    cal = r["calibration"]
    fig2 = go.Figure([go.Scatter(x=cal["mean_pred"], y=cal["frac_pos"], mode="lines+markers", name=r["best"]),
                      go.Scatter(x=[0, 1], y=[0, 1], line=dict(dash="dot", color="grey"), name="Perfecta")])
    fig2.update_layout(title=f"Calibración (Brier = {cal['brier']:.3f}; Spiegelhalter p = {pval(cal['p_value'])})",
                       xaxis_title="Probabilidad predicha", yaxis_title="Frecuencia observada")
    bb.plotly_chart(fig2, use_container_width=True)
    pr = r["pr_best"]
    st.plotly_chart(px.area(x=pr["recall"], y=pr["precision"], labels={"x": "Recall", "y": "Precisión"},
                            title=f"Curva precisión–recall — {r['best']}"), use_container_width=True)
with t3:
    imp = pd.DataFrame(r["importance"]).head(20)
    fig = px.bar(imp[::-1], x="importancia", y="etiqueta", error_x="sd", orientation="h", height=600,
                 title="Importancia por permutación en test (caída media de AUC, 15 repeticiones)")
    st.plotly_chart(fig, use_container_width=True)
with t4:
    lg = pd.DataFrame(r["logit"])
    r2 = lg[lg["variable"] == "_pseudo_r2"].iloc[0]
    lg = lg[(lg["variable"] != "_pseudo_r2") & (lg["variable"] != "const")]
    st.markdown("Regresión logística con variables estandarizadas y **errores estándar robustos agrupados por "
                "observador** (cluster-robust, sandwich), que corrigen la dependencia entre observaciones del "
                "mismo usuario. Se ajusta con organismos silvestres: marcar *cautivo/cultivado* lleva por regla "
                "al grado casual (separación perfecta), así que se trata como regla dura y no como efecto a estimar. "
                f"Referencia del grupo taxonómico: Aves. Pseudo R² de McFadden = **{r2['coef']:.3f}**; razón de verosimilitud p = {pval(r2['p_value'])}.")
    lg["sig"] = lg["p_value"] < 0.05
    fig = go.Figure(go.Scatter(
        x=lg["odds_ratio"], y=lg["etiqueta"], mode="markers",
        marker=dict(color=np.where(lg["sig"], "#2E7D32", "#9E9E9E"), size=10),
        error_x=dict(type="data", symmetric=False, array=lg["or_ci_high"] - lg["odds_ratio"],
                     arrayminus=lg["odds_ratio"] - lg["or_ci_low"])))
    fig.add_vline(x=1, line_dash="dot")
    fig.update_layout(title="Odds ratio (IC 95 % robusto). Verde: p < 0.05", xaxis_type="log", height=650)
    st.plotly_chart(fig, use_container_width=True)
    show = lg[["etiqueta", "coef", "se_robusto", "odds_ratio", "or_ci_low", "or_ci_high", "z", "p_value"]].copy()
    show["p_value"] = show["p_value"].map(pval)
    st.dataframe(show.round(3), hide_index=True, use_container_width=True)
