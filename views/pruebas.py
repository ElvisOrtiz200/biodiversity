import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from core import stats_tests as stt
from core.ui import GRADE_ES, load_json, load_quality_raw, pval, require, sidebar_footer, test_card

sidebar_footer()
st.title("📐 Pruebas estadísticas")
st.caption(f"Nivel de significancia α = {config.ALPHA}. Las comparaciones múltiples se ajustan con Holm-Bonferroni.")

sp = load_json("especies_resultados.json")
qc = load_json("calidad_resultados.json")
require(sp and qc, "los resultados de entrenamiento")


def cd_diagram(fr: dict, title: str):
    ranks = pd.Series(fr["rangos_promedio"]).sort_values()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ranks.values, y=[0] * len(ranks), mode="markers+text", text=ranks.index,
                             textposition="top center", marker=dict(size=14, color="#1565C0")))
    x0 = ranks.values.min()
    fig.add_shape(type="line", x0=x0, x1=x0 + fr["cd_nemenyi"], y0=-0.3, y1=-0.3, line=dict(width=4, color="#C62828"))
    fig.add_annotation(x=x0 + fr["cd_nemenyi"] / 2, y=-0.45, text=f"CD Nemenyi = {fr['cd_nemenyi']:.2f}",
                       showarrow=False)
    fig.update_layout(title=title, xaxis_title="Rango promedio (1 = mejor)", yaxis_visible=False, height=260,
                      xaxis=dict(range=[0.5, fr["k_modelos"] + 0.5]))
    return fig


def mcnemar_table(lst):
    df = pd.DataFrame(lst)[["modelo_a", "modelo_b", "solo_a_acierta", "solo_b_acierta", "statistic",
                            "p_value", "p_holm", "decision_holm"]]
    df["p_value"] = df["p_value"].map(pval)
    df["p_holm"] = df["p_holm"].map(pval)
    return df.round(3)


def pairwise_table(lst):
    df = pd.DataFrame(lst)
    for c in ("p_nadeau_bengio", "p_wilcoxon", "p_nb_holm", "p_wilcoxon_holm"):
        df[c] = df[c].map(pval)
    return df.round(4)


t1, t2, t3, t4 = st.tabs(["Clasificador de especies", "Control de calidad", "Inferencia sobre los datos", "Guía de pruebas"])

with t1:
    st.markdown("#### 1. ¿El modelo es mejor que el azar?")
    test_card(sp["binomial"], f"Exactitud {sp['binomial']['accuracy']:.3f} frente a la clase mayoritaria "
                              f"{sp['binomial']['baseline']:.3f} (n = {sp['binomial']['n']}).")
    st.markdown("#### 2. Comparación de los 4 modelos en validación cruzada (F1 macro por fold)")
    test_card(sp["friedman"])
    st.plotly_chart(cd_diagram(sp["friedman"], "Diagrama de diferencia crítica (Friedman + Nemenyi)"),
                    use_container_width=True)
    st.markdown("Post hoc por pares: **t corregida de Nadeau-Bengio** (corrige el solapamiento de los conjuntos de "
                "entrenamiento entre folds) y **Wilcoxon de rangos con signo**, ambas con ajuste de Holm.")
    st.dataframe(pairwise_table(sp["pairwise_cv"]), hide_index=True, use_container_width=True)
    st.markdown("#### 3. Comparación en el conjunto de test (mismas fotos)")
    test_card(sp["cochran"])
    st.dataframe(mcnemar_table(sp["mcnemar"]), hide_index=True, use_container_width=True)
    st.markdown("#### 4. ¿La confianza de la IA es informativa para el control de calidad?")
    test_card(sp["confidence_test"], f"AUROC de la confianza para distinguir aciertos de errores = "
                                     f"{sp['confidence_test']['auc_confianza']:.3f}.")

with t2:
    st.markdown("#### 1. ¿El modelo es mejor que el azar?")
    test_card(qc["binomial"], f"Exactitud {qc['binomial']['accuracy']:.3f} frente a la clase mayoritaria "
                              f"{qc['binomial']['baseline']:.3f}.")
    st.markdown("#### 2. Comparación en CV 5×2 (AUC por fold)")
    test_card(qc["friedman"])
    st.plotly_chart(cd_diagram(qc["friedman"], "Diagrama de diferencia crítica (Friedman + Nemenyi)"),
                    use_container_width=True)
    st.dataframe(pairwise_table(qc["pairwise_cv"]), hide_index=True, use_container_width=True)
    st.markdown("#### 3. Comparación de AUC en test: prueba de DeLong")
    dl = pd.DataFrame(qc["delong"])
    dl["IC95 AUC A"] = dl["auc_a_ci"].map(lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]")
    dl["IC95 AUC B"] = dl["auc_b_ci"].map(lambda c: f"[{c[0]:.3f}, {c[1]:.3f}]")
    dl["p_value"] = dl["p_value"].map(pval)
    dl["p_holm"] = dl["p_holm"].map(pval)
    st.dataframe(dl[["modelo_a", "modelo_b", "auc_a", "IC95 AUC A", "auc_b", "IC95 AUC B", "z", "p_value",
                     "p_holm", "decision_holm"]].round(4), hide_index=True, use_container_width=True)
    st.markdown("#### 4. Comparación de clasificaciones: Cochran Q y McNemar")
    test_card(qc["cochran"])
    st.dataframe(mcnemar_table(qc["mcnemar"]), hide_index=True, use_container_width=True)
    st.markdown("#### 5. Calibración de probabilidades")
    test_card(qc["calibration"], f"Brier score = {qc['calibration']['brier']:.4f}")

with t3:
    df = load_quality_raw()
    require(df, "el dataset")
    df = df.copy()
    df["grado"] = df["quality_grade"].map(GRADE_ES)
    df["es_rg"] = np.where(df["quality_grade"] == "research", "Grado de investigación", "No RG")
    st.markdown("#### Asociación entre grupo taxonómico y grado de calidad")
    chi = stt.chi2_independence(df, "iconic_taxon", "grado")
    test_card(chi, f"V de Cramér = {chi['cramers_v']:.3f} · celdas con esperado < 5: "
                   f"{chi['pct_celdas_esperado_<5']:.1f} %")
    tab = chi["tabla"]
    resid = (tab - np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum()) / \
        np.sqrt(np.outer(tab.sum(1), tab.sum(0)) / tab.values.sum())
    st.plotly_chart(px.imshow(resid, text_auto=".1f", color_continuous_scale="RdBu_r", color_continuous_midpoint=0,
                              title="Residuos de Pearson (|r| > 2 indica celda que contribuye a la asociación)",
                              aspect="auto"), use_container_width=True)

    st.markdown("#### Uso de la sugerencia de visión por computadora y grado de calidad")
    chi2 = stt.chi2_independence(df.assign(vision=df["owner_id_vision"].map({True: "Usó IA", False: "No usó IA"})),
                                 "vision", "es_rg")
    test_card(chi2, f"V de Cramér = {chi2['cramers_v']:.3f}")
    st.dataframe(chi2["tabla"], use_container_width=True)

    st.markdown("#### Experiencia del observador según grado de calidad")
    kw = stt.kruskal_with_posthoc(df, "user_observations_count", "grado")
    test_card(kw, f"Tamaño del efecto ε² = {kw['epsilon2']:.3f}. Post hoc: Mann-Whitney con Holm; "
                  "r biserial de rangos como tamaño del efecto.")
    post = kw["posthoc"].copy()
    post["p"] = post["p"].map(pval)
    post["p_holm"] = post["p_holm"].map(pval)
    st.dataframe(post.round(3), hide_index=True, use_container_width=True)

    st.markdown("#### Precisión GPS según grado de calidad")
    kw2 = stt.kruskal_with_posthoc(df, "positional_accuracy", "grado")
    test_card(kw2, f"ε² = {kw2['epsilon2']:.3f}")
    post2 = kw2["posthoc"].copy()
    post2["p"] = post2["p"].map(pval)
    post2["p_holm"] = post2["p_holm"].map(pval)
    st.dataframe(post2.round(3), hide_index=True, use_container_width=True)

    st.markdown("#### Número de fotos según grado de calidad")
    kw3 = stt.kruskal_with_posthoc(df, "n_photos", "grado")
    test_card(kw3, f"ε² = {kw3['epsilon2']:.3f}")

with t4:
    st.markdown("""
| Prueba | Pregunta que responde | Supuestos / por qué se eligió |
|---|---|---|
| **Binomial exacta** | ¿El modelo supera la tasa sin información (clase mayoritaria)? | Unidades de test independientes |
| **IC de Wilson** | Incertidumbre de la exactitud | Mejor cobertura que Wald con n moderado |
| **Bootstrap percentil (2000)** | IC de F1 macro y AUC | No paramétrico; remuestrea unidades de test |
| **Friedman + Nemenyi** | ¿Difieren ≥ 3 modelos a través de folds? | No paramétrico, bloques = folds (Demšar, 2006) |
| **t corregida de Nadeau-Bengio** | Diferencia entre 2 modelos en CV | Corrige la dependencia por solapamiento de train entre folds |
| **Wilcoxon de rangos con signo** | Diferencia mediana entre 2 modelos en CV | No asume normalidad |
| **McNemar** | ¿Dos modelos tienen igual error sobre las mismas unidades? | Pareada; exacta si discordantes < 25 |
| **Q de Cochran** | Generalización de McNemar a k modelos | Respuestas binarias pareadas |
| **DeLong** | ¿Dos AUC correlacionados difieren? | No paramétrica, mismas unidades de test |
| **Spiegelhalter** | ¿Probabilidades calibradas? | Aproximación normal |
| **Chi² + V de Cramér + residuos** | Asociación entre variables categóricas | Esperados ≥ 5 en la mayoría de celdas |
| **Kruskal-Wallis + Mann-Whitney (Holm)** | Diferencias de distribución entre grupos | No paramétrica, robusta a asimetría y outliers |
| **Logit con SE cluster-robust** | Efecto de cada variable sobre P(RG) | Corrige la dependencia intra-observador |
| **Holm-Bonferroni** | Control del error familiar en comparaciones múltiples | Uniformemente más potente que Bonferroni |

**Prevención de fuga de información**: todas las particiones (test y folds) están **agrupadas por observador**,
de modo que fotos u observaciones de una misma persona nunca están a la vez en entrenamiento y evaluación.
Los umbrales de decisión se eligen con predicciones fuera de fold del entrenamiento, nunca con el test.
""")
