"""Pruebas estadísticas para evaluar y comparar modelos y explorar los datos.

Cada función devuelve un diccionario con el estadístico, el p-valor, el
supuesto principal y una interpretación al nivel `alpha`.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score,
                             matthews_corrcoef, roc_auc_score)
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportion_confint

import config

ALPHA = config.ALPHA


def _verdict(p: float, alpha: float = ALPHA) -> str:
    return "Se rechaza H0" if p < alpha else "No se rechaza H0"


# ---------------------------------------------------------------- intervalos

def wilson_ci(successes: int, n: int, alpha: float = ALPHA):
    lo, hi = proportion_confint(successes, n, alpha=alpha, method="wilson")
    return float(lo), float(hi)


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = config.N_BOOT, alpha: float = ALPHA,
                 seed: int = config.SEED, stratify=None):
    """IC percentil por bootstrap no paramétrico sobre las unidades de test."""
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            vals.append(metric(y_true[idx], y_pred[idx]))
        except ValueError:
            continue
    vals = np.asarray(vals)
    return {"estimate": float(metric(y_true, y_pred)),
            "ci_low": float(np.quantile(vals, alpha / 2)),
            "ci_high": float(np.quantile(vals, 1 - alpha / 2)),
            "se": float(vals.std(ddof=1)), "n_boot": int(len(vals))}


def binomial_vs_baseline(y_true, y_pred, baseline_acc: float):
    """Prueba binomial unilateral: ¿la exactitud supera la tasa sin información?"""
    k = int((np.asarray(y_true) == np.asarray(y_pred)).sum())
    n = len(y_true)
    res = stats.binomtest(k, n, baseline_acc, alternative="greater")
    return {"test": "Binomial exacta vs. tasa sin información (estadístico = aciertos)",
            "statistic": float(k), "k": k, "n": n,
            "baseline": float(baseline_acc), "accuracy": k / n, "p_value": float(res.pvalue),
            "decision": _verdict(res.pvalue),
            "h0": "La exactitud del modelo no supera la de predecir siempre la clase mayoritaria"}


# --------------------------------------------------- comparación en un test

def mcnemar_test(y_true, pred_a, pred_b, name_a="A", name_b="B"):
    a_ok = np.asarray(pred_a) == np.asarray(y_true)
    b_ok = np.asarray(pred_b) == np.asarray(y_true)
    table = np.array([[np.sum(a_ok & b_ok), np.sum(a_ok & ~b_ok)],
                      [np.sum(~a_ok & b_ok), np.sum(~a_ok & ~b_ok)]])
    exact = (table[0, 1] + table[1, 0]) < 25
    res = mcnemar(table, exact=exact, correction=not exact)
    return {"test": "McNemar" + (" exacta" if exact else " (chi² con corrección)"),
            "modelo_a": name_a, "modelo_b": name_b,
            "solo_a_acierta": int(table[0, 1]), "solo_b_acierta": int(table[1, 0]),
            "statistic": float(res.statistic), "p_value": float(res.pvalue),
            "decision": _verdict(res.pvalue),
            "h0": f"{name_a} y {name_b} tienen la misma tasa de error en las mismas unidades"}


def cochran_q_test(y_true, preds: dict):
    names = list(preds)
    mat = np.column_stack([(np.asarray(preds[n]) == np.asarray(y_true)).astype(int) for n in names])
    res = cochrans_q(mat)
    return {"test": "Q de Cochran", "modelos": names, "statistic": float(res.statistic),
            "df": len(names) - 1, "p_value": float(res.pvalue), "decision": _verdict(res.pvalue),
            "h0": "Todos los modelos tienen la misma proporción de aciertos"}


def delong_test(y_true, score_a, score_b, name_a="A", name_b="B"):
    """Prueba de DeLong (1988) para dos AUC correlacionados (implementación rápida de Sun & Xu, 2014)."""
    y = np.asarray(y_true).astype(int)
    order = np.argsort(-y, kind="mergesort")
    y = y[order]
    preds = np.vstack([np.asarray(score_a)[order], np.asarray(score_b)[order]])
    m = int(y.sum())
    n = len(y) - m

    def midrank(x):
        j = np.argsort(x)
        z = x[j]
        t = np.zeros(len(x))
        i = 0
        while i < len(x):
            k = i
            while k < len(x) and z[k] == z[i]:
                k += 1
            t[i:k] = 0.5 * (i + k - 1) + 1
            i = k
        out = np.empty(len(x))
        out[j] = t
        return out

    k = preds.shape[0]
    tx = np.vstack([midrank(preds[r, :m]) for r in range(k)])
    ty = np.vstack([midrank(preds[r, m:]) for r in range(k)])
    tz = np.vstack([midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    diff = aucs[0] - aucs[1]
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    z = diff / np.sqrt(var) if var > 0 else 0.0
    p = 2 * stats.norm.sf(abs(z))
    se_a = np.sqrt(cov[0, 0])
    se_b = np.sqrt(cov[1, 1])
    zc = stats.norm.ppf(1 - ALPHA / 2)
    return {"test": "DeLong (AUC correlacionados)", "modelo_a": name_a, "modelo_b": name_b,
            "auc_a": float(aucs[0]), "auc_b": float(aucs[1]),
            "auc_a_ci": (float(aucs[0] - zc * se_a), float(aucs[0] + zc * se_a)),
            "auc_b_ci": (float(aucs[1] - zc * se_b), float(aucs[1] + zc * se_b)),
            "z": float(z), "p_value": float(p), "decision": _verdict(p),
            "h0": f"AUC({name_a}) = AUC({name_b})"}


# ------------------------------------------- comparación con validación cruzada

def friedman_nemenyi(scores: pd.DataFrame):
    """Friedman + post hoc de Nemenyi (Demšar, 2006). Filas = folds, columnas = modelos."""
    k = scores.shape[1]
    n = scores.shape[0]
    stat, p = stats.friedmanchisquare(*[scores[c].values for c in scores.columns])
    ranks = scores.rank(axis=1, ascending=False)
    avg_ranks = ranks.mean().sort_values()
    q_alpha = stats.studentized_range.ppf(1 - ALPHA, k, np.inf) / np.sqrt(2)
    cd = q_alpha * np.sqrt(k * (k + 1) / (6.0 * n))
    pairs = []
    for a, b in combinations(scores.columns, 2):
        diff = abs(avg_ranks[a] - avg_ranks[b])
        z = diff / np.sqrt(k * (k + 1) / (6.0 * n))
        p_pair = float(stats.studentized_range.sf(z * np.sqrt(2), k, np.inf))
        pairs.append({"modelo_a": a, "modelo_b": b, "dif_rango": float(diff),
                      "p_nemenyi": p_pair, "significativo": bool(diff > cd)})
    return {"test": "Friedman", "statistic": float(stat), "p_value": float(p),
            "decision": _verdict(p), "k_modelos": k, "n_folds": n,
            "rangos_promedio": avg_ranks.to_dict(), "cd_nemenyi": float(cd),
            "posthoc": pairs,
            "h0": "Todos los modelos tienen el mismo rendimiento mediano entre folds"}


def corrected_resampled_ttest(a, b, n_train: int, n_test: int):
    """t corregida de Nadeau & Bengio (2003) para diferencias entre folds no independientes."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return {"t": 0.0, "p_value": 1.0}
    t = d.mean() / np.sqrt((1.0 / k + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return {"t": float(t), "p_value": float(p), "mean_diff": float(d.mean())}


def pairwise_cv_tests(scores: pd.DataFrame, n_train: int, n_test: int):
    """Wilcoxon y t corregida para cada par, con ajuste de Holm."""
    rows = []
    for a, b in combinations(scores.columns, 2):
        try:
            w = stats.wilcoxon(scores[a], scores[b], zero_method="zsplit")
            pw = float(w.pvalue)
        except ValueError:
            pw = 1.0
        nb = corrected_resampled_ttest(scores[a], scores[b], n_train, n_test)
        rows.append({"modelo_a": a, "modelo_b": b, "dif_media": nb.get("mean_diff", 0.0),
                     "t_nadeau_bengio": nb["t"], "p_nadeau_bengio": nb["p_value"],
                     "p_wilcoxon": pw})
    df = pd.DataFrame(rows)
    if len(df):
        df["p_nb_holm"] = multipletests(df["p_nadeau_bengio"], method="holm")[1]
        df["p_wilcoxon_holm"] = multipletests(df["p_wilcoxon"], method="holm")[1]
        df["significativo_holm"] = df["p_nb_holm"] < ALPHA
    return df


# ------------------------------------------------------------------ acuerdo

def agreement_stats(y_true, y_pred):
    return {"kappa_cohen": float(cohen_kappa_score(y_true, y_pred)),
            "mcc": float(matthews_corrcoef(y_true, y_pred))}


def calibration_spiegelhalter(y_true, prob):
    """Z de Spiegelhalter: H0 = las probabilidades están bien calibradas."""
    y = np.asarray(y_true).astype(float)
    p = np.clip(np.asarray(prob), 1e-6, 1 - 1e-6)
    num = np.sum((y - p) * (1 - 2 * p))
    den = np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
    z = num / den
    pval = 2 * stats.norm.sf(abs(z))
    return {"test": "Z de Spiegelhalter", "z": float(z), "p_value": float(pval),
            "brier": float(np.mean((y - p) ** 2)), "decision": _verdict(pval),
            "h0": "Las probabilidades predichas están calibradas"}


# ------------------------------------------------------ inferencia sobre datos

def chi2_independence(df: pd.DataFrame, a: str, b: str):
    tab = pd.crosstab(df[a], df[b])
    tab = tab.loc[tab.sum(axis=1) >= 5]
    chi2, p, dof, exp = stats.chi2_contingency(tab)
    n = tab.values.sum()
    v = np.sqrt(chi2 / (n * (min(tab.shape) - 1)))
    return {"test": f"Chi² de independencia ({a} × {b})", "statistic": float(chi2), "df": int(dof),
            "p_value": float(p), "cramers_v": float(v),
            "pct_celdas_esperado_<5": float((exp < 5).mean() * 100),
            "decision": _verdict(p), "h0": f"{a} y {b} son independientes", "tabla": tab}


def kruskal_with_posthoc(df: pd.DataFrame, value: str, group: str):
    groups = {g: d[value].dropna().values for g, d in df.groupby(group) if d[value].notna().sum() > 5}
    h, p = stats.kruskal(*groups.values())
    n = sum(len(v) for v in groups.values())
    eps2 = (h - len(groups) + 1) / (n - len(groups))
    rows = []
    for a, b in combinations(groups, 2):
        u = stats.mannwhitneyu(groups[a], groups[b], alternative="two-sided")
        r_rb = 1 - 2 * u.statistic / (len(groups[a]) * len(groups[b]))
        rows.append({"grupo_a": a, "grupo_b": b, "U": float(u.statistic), "p": float(u.pvalue),
                     "r_biserial": float(r_rb),
                     "mediana_a": float(np.median(groups[a])), "mediana_b": float(np.median(groups[b]))})
    post = pd.DataFrame(rows)
    if len(post):
        post["p_holm"] = multipletests(post["p"], method="holm")[1]
    return {"test": f"Kruskal-Wallis ({value} por {group})", "statistic": float(h),
            "p_value": float(p), "epsilon2": float(eps2), "decision": _verdict(p),
            "h0": f"La distribución de {value} es igual en todos los grupos de {group}",
            "posthoc": post}


def classification_summary(y_true, y_pred, labels=None):
    acc = accuracy_score(y_true, y_pred)
    n = len(y_true)
    lo, hi = wilson_ci(int(round(acc * n)), n)
    return {"accuracy": float(acc), "accuracy_ci": (lo, hi),
            "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
            "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
            **agreement_stats(y_true, y_pred), "n_test": int(n)}


def auc_safe(y, s):
    try:
        return roc_auc_score(y, s)
    except ValueError:
        return np.nan
