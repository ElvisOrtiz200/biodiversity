"""Aísla el aporte del contexto (mes y coordenadas) en el clasificador de especies.

La diferencia Fusión − Ensemble mezcla dos cambios: concatenar embeddings en lugar de promediar
probabilidades y añadir el contexto. Aquí se ajusta una variante intermedia, «Concatenación sin
contexto» ([e_resnet; e_efficientnet], misma cabeza), con la misma partición, los mismos pliegues de
CV y los mismos embeddings, y se compara en pares con Ensemble y con la Fusión multimodal.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.contingency_tables import mcnemar

import config
from core.train_species import _fit_predict, compute_embeddings, head, meta_features, species_level

VARIANTES = ["Ensemble", "Concatenación sin contexto", "Fusión multimodal"]


def fit_predict(name, feats, meta, ytr, tr, te):
    if name == "Concatenación sin contexto":
        X = np.hstack([feats["resnet50"], feats["efficientnet_b0"]])
        return head().fit(X[tr], ytr).predict_proba(X[te])
    return _fit_predict(name, feats, meta, ytr, tr, te)[0]


def main():
    df = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet").reset_index(drop=True)
    df = df[df["latitude"].notna()].reset_index(drop=True)
    df["taxon_name"] = species_level(df["taxon_name"])
    y = LabelEncoder().fit_transform(df["taxon_name"])
    groups = df["user_id"].astype(int).values
    month = pd.to_datetime(df["observed_on"], errors="coerce").dt.month.fillna(6).values
    meta = meta_features(df["latitude"], df["longitude"], month)
    feats = compute_embeddings(df, log=lambda *_: None)

    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(df, y, groups))
    ytr, yte = y[tr], y[te]

    cv_f1 = {v: [] for v in VARIANTES}
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    for a, b in cv.split(tr, ytr, groups[tr]):
        for v in VARIANTES:
            p = fit_predict(v, feats, meta, ytr[a], tr[a], tr[b])
            cv_f1[v].append(f1_score(ytr[b], p.argmax(1), average="macro"))

    preds, tabla = {}, []
    for v in VARIANTES:
        preds[v] = fit_predict(v, feats, meta, ytr, tr, te).argmax(1)
        tabla.append({"modelo": v, "accuracy": float(accuracy_score(yte, preds[v])),
                      "f1_macro": float(f1_score(yte, preds[v], average="macro")),
                      "cv_f1_media": float(np.mean(cv_f1[v])), "cv_f1_sd": float(np.std(cv_f1[v], ddof=1)),
                      "cv_f1_pliegues": [float(x) for x in cv_f1[v]]})

    rng = np.random.default_rng(config.SEED)
    n = len(yte)
    idx_boot = [rng.integers(0, n, n) for _ in range(config.N_BOOT)]
    comp = []
    for a, b in [("Concatenación sin contexto", "Ensemble"), ("Fusión multimodal", "Concatenación sin contexto")]:
        pa, pb = preds[a], preds[b]
        boots = np.array([f1_score(yte[i], pa[i], average="macro") - f1_score(yte[i], pb[i], average="macro")
                          for i in idx_boot])
        ok_a, ok_b = pa == yte, pb == yte
        table = [[int((ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())],
                 [int((~ok_a & ok_b).sum()), int((~ok_a & ~ok_b).sum())]]
        comp.append({"a": a, "b": b,
                     "diff_accuracy": float(accuracy_score(yte, pa) - accuracy_score(yte, pb)),
                     "diff_f1_macro": float(f1_score(yte, pa, average="macro") - f1_score(yte, pb, average="macro")),
                     "diff_f1_ci_low": float(np.quantile(boots, 0.025)),
                     "diff_f1_ci_high": float(np.quantile(boots, 0.975)),
                     "diff_cv_f1_media": float(np.mean(np.array(cv_f1[a]) - np.array(cv_f1[b]))),
                     "solo_a_acierta": table[0][1], "solo_b_acierta": table[1][0],
                     "mcnemar_p_exacto": float(mcnemar(table, exact=True).pvalue)})

    out = {"n_test": int(n), "n_boot": config.N_BOOT, "seed": config.SEED, "tabla": tabla,
           "comparaciones_pareadas": comp,
           "interpretacion": "Concatenación sin contexto − Ensemble = efecto del mecanismo de fusión de imagen; "
                             "Fusión multimodal − Concatenación sin contexto = efecto del contexto (mes y coordenadas)."}
    (config.ARTIFACTS_DIR / "ablacion_contexto_aislado.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
