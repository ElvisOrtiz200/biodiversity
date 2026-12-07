"""Intervalos de confianza del clasificador de especies con bootstrap por clúster (observador).

Las imágenes de un mismo observador pueden estar correlacionadas, así que se remuestrean
observadores del conjunto de prueba (con reemplazo) y se conservan todas sus imágenes.
Se reajustan las cinco variantes con la misma partición y los mismos embeddings, y se
calculan IC por clúster de las métricas y de las diferencias pareadas, con p-valor
bootstrap bilateral y ajuste de Holm, junto a McNemar exacto (sin y con Holm).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, cohen_kappa_score, f1_score, matthews_corrcoef,
                             top_k_accuracy_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.multitest import multipletests

import config
from core.train_species import _fit_predict, compute_embeddings, head, meta_features, species_level

VARIANTES = ["ResNet50", "EfficientNet-B0", "Ensemble", "Concatenación sin contexto", "Fusión multimodal"]
PARES = [("Fusión multimodal", "Ensemble"), ("Ensemble", "EfficientNet-B0"), ("EfficientNet-B0", "ResNet50"),
         ("Fusión multimodal", "ResNet50"), ("Fusión multimodal", "EfficientNet-B0"),
         ("Concatenación sin contexto", "Ensemble"), ("Fusión multimodal", "Concatenación sin contexto")]


def fit_predict(name, feats, meta, ytr, tr, te):
    if name == "Concatenación sin contexto":
        X = np.hstack([feats["resnet50"], feats["efficientnet_b0"]])
        return head().fit(X[tr], ytr).predict_proba(X[te])
    return _fit_predict(name, feats, meta, ytr, tr, te)[0]


def metrics(y, p, labels):
    pred = p.argmax(1)
    return {"accuracy": accuracy_score(y, pred), "f1_macro": f1_score(y, pred, average="macro"),
            "kappa": cohen_kappa_score(y, pred), "mcc": matthews_corrcoef(y, pred),
            "top3": top_k_accuracy_score(y, p, k=3, labels=labels),
            "top5": top_k_accuracy_score(y, p, k=5, labels=labels)}


def main():
    df = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet").reset_index(drop=True)
    df = df[df["latitude"].notna()].reset_index(drop=True)
    df["taxon_name"] = species_level(df["taxon_name"])
    y = LabelEncoder().fit_transform(df["taxon_name"])
    labels = np.arange(y.max() + 1)
    groups = df["user_id"].astype(int).values
    month = pd.to_datetime(df["observed_on"], errors="coerce").dt.month.fillna(6).values
    meta = meta_features(df["latitude"], df["longitude"], month)
    feats = compute_embeddings(df, log=lambda *_: None)

    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(df, y, groups))
    yte, gte = y[te], groups[te]
    probs = {v: fit_predict(v, feats, meta, y[tr], tr, te) for v in VARIANTES}

    users = np.unique(gte)
    idx_by_user = {u: np.flatnonzero(gte == u) for u in users}
    rng = np.random.default_rng(config.SEED)
    reps, sizes = [], []
    for _ in range(config.N_BOOT):
        sel = rng.choice(users, size=len(users), replace=True)
        idx = np.concatenate([idx_by_user[u] for u in sel])
        reps.append(idx)
        sizes.append(len(idx))

    point = {v: metrics(yte, probs[v], labels) for v in VARIANTES}
    boot = {v: {k: [] for k in point[v]} for v in VARIANTES}
    for idx in reps:
        for v in VARIANTES:
            for k, val in metrics(yte[idx], probs[v][idx], labels).items():
                boot[v][k].append(val)

    def q(a):
        return float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))

    tabla = []
    for v in VARIANTES:
        row = {"modelo": v}
        for k, val in point[v].items():
            lo, hi = q(boot[v][k])
            row.update({k: float(val), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        tabla.append(row)

    comp = []
    for a, b in PARES:
        pa, pb = probs[a].argmax(1), probs[b].argmax(1)
        d = np.array(boot[a]["f1_macro"]) - np.array(boot[b]["f1_macro"])
        d_acc = np.array(boot[a]["accuracy"]) - np.array(boot[b]["accuracy"])
        p_boot = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        ok_a, ok_b = pa == yte, pb == yte
        table = [[int((ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())],
                 [int((~ok_a & ok_b).sum()), int((~ok_a & ~ok_b).sum())]]
        lo, hi = q(d)
        comp.append({"a": a, "b": b, "diff_f1_macro": point[a]["f1_macro"] - point[b]["f1_macro"],
                     "diff_f1_ci_low": lo, "diff_f1_ci_high": hi,
                     "diff_accuracy": point[a]["accuracy"] - point[b]["accuracy"],
                     "diff_acc_ci_low": q(d_acc)[0], "diff_acc_ci_high": q(d_acc)[1],
                     "p_bootstrap_cluster_f1": p_boot,
                     "solo_a_acierta": table[0][1], "solo_b_acierta": table[1][0],
                     "mcnemar_p_exacto": float(mcnemar(table, exact=True).pvalue)})
    for key in ("mcnemar_p_exacto", "p_bootstrap_cluster_f1"):
        adj = multipletests([c[key] for c in comp], method="holm")[1]
        for c, pa in zip(comp, adj):
            c[f"{key}_holm"] = float(pa)

    img_per_user = pd.Series(gte).value_counts()
    out = {"metodo": "Bootstrap por clúster: se remuestrean observadores del conjunto de prueba con reemplazo "
                     "y se conservan todas sus imágenes; IC percentil 95 %.",
           "n_boot": config.N_BOOT, "seed": config.SEED, "n_test_imagenes": int(len(te)),
           "n_test_observadores": int(len(users)),
           "imagenes_por_observador": {"media": float(img_per_user.mean()), "mediana": float(img_per_user.median()),
                                       "max": int(img_per_user.max())},
           "imagenes_por_replica": {"media": float(np.mean(sizes)), "min": int(np.min(sizes)),
                                    "max": int(np.max(sizes))},
           "metricas": tabla, "comparaciones_pareadas": comp}
    (config.ARTIFACTS_DIR / "bootstrap_por_observador.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
