"""Modelo de control de calidad: predice si una observación alcanzará el grado
de investigación (Research Grade) a partir de lo que aporta el ciudadano.

Diseño:
- Split de test 20 % agrupado por observador (ningún usuario aparece en train y test).
- Validación cruzada 5x2 estratificada y agrupada por observador en el train.
- Comparación de modelos: Friedman + Nemenyi, Wilcoxon y t de Nadeau-Bengio con Holm.
- Test: DeLong, McNemar, Q de Cochran, IC bootstrap, calibración y prueba binomial.
- Inferencia: regresión logística con errores robustos agrupados por observador.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             f1_score, precision_recall_curve, roc_auc_score, roc_curve)
from sklearn.calibration import calibration_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

import config
from core import stats_tests as st
from core.features import CATEGORICAL, LABELS, NUMERIC, build_features, target


def _pre():
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
    ])


def make_models() -> dict:
    """Sin reponderar clases: el umbral se fija con OOF y así las probabilidades quedan calibradas."""
    return {
        "Regresión logística": Pipeline([("pre", _pre()), ("clf", LogisticRegression(
            max_iter=3000, C=1.0))]),
        "Random Forest": Pipeline([("pre", _pre()), ("clf", RandomForestClassifier(
            n_estimators=400, min_samples_leaf=5, n_jobs=-1, random_state=config.SEED))]),
        "HistGradientBoosting": Pipeline([("pre", _pre()), ("clf", HistGradientBoostingClassifier(
            learning_rate=0.05, max_iter=300, max_leaf_nodes=31, l2_regularization=1.0,
            random_state=config.SEED))]),
        "XGBoost": Pipeline([("pre", _pre()), ("clf", XGBClassifier(
            n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.85,
            colsample_bytree=0.8, min_child_weight=3, reg_lambda=2.0,
            eval_metric="logloss", n_jobs=-1, random_state=config.SEED))]),
    }


def _best_threshold(y, p):
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec * rec / np.clip(prec + rec, 1e-9, None)
    i = int(np.nanargmax(f1[:-1]))
    return float(thr[i])


def train(log=print) -> dict:
    raw = pd.read_parquet(config.RAW_DIR / "observaciones_calidad.parquet")
    raw = raw[raw["user_id"].notna()].reset_index(drop=True)
    X = build_features(raw)
    y = target(raw).values
    groups = raw["user_id"].astype(int).values
    log(f"Dataset de calidad: {len(raw)} obs, {len(np.unique(groups))} observadores, "
        f"tasa Research Grade = {y.mean():.3f}")

    # Split externo agrupado por observador
    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr_idx, te_idx = next(sgkf.split(X, y, groups))
    Xtr, Xte, ytr, yte = X.iloc[tr_idx], X.iloc[te_idx], y[tr_idx], y[te_idx]
    gtr = groups[tr_idx]
    models = make_models()

    # Validación cruzada repetida (5x2) en el train
    cv_auc, cv_f1, oof = {m: [] for m in models}, {m: [] for m in models}, {}
    oof_best = {m: np.zeros(len(ytr)) for m in models}
    n_tr_fold = n_te_fold = 0
    for rep in range(2):
        cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED + rep)
        for k, (a, b) in enumerate(cv.split(Xtr, ytr, gtr)):
            n_tr_fold, n_te_fold = len(a), len(b)
            for name, mdl in models.items():
                mdl.fit(Xtr.iloc[a], ytr[a])
                p = mdl.predict_proba(Xtr.iloc[b])[:, 1]
                cv_auc[name].append(roc_auc_score(ytr[b], p))
                cv_f1[name].append(f1_score(ytr[b], (p >= 0.5).astype(int)))
                if rep == 0:
                    oof_best[name][b] = p
            log(f"  CV rep {rep + 1} fold {k + 1}: " +
                ", ".join(f"{n[:6]} AUC={cv_auc[n][-1]:.3f}" for n in models))
    cv_auc_df = pd.DataFrame(cv_auc)
    cv_f1_df = pd.DataFrame(cv_f1)
    friedman = st.friedman_nemenyi(cv_auc_df)
    pairwise = st.pairwise_cv_tests(cv_auc_df, n_tr_fold, n_te_fold)

    # Umbral por modelo elegido con OOF (sin tocar test)
    thresholds = {m: _best_threshold(ytr, oof_best[m]) for m in models}

    # Ajuste final en train y evaluación en test
    probs, preds, test_rows = {}, {}, []
    for name, mdl in models.items():
        mdl.fit(Xtr, ytr)
        p = mdl.predict_proba(Xte)[:, 1]
        probs[name] = p
        preds[name] = (p >= thresholds[name]).astype(int)
        auc_ci = st.bootstrap_ci(yte, p, roc_auc_score)
        f1_ci = st.bootstrap_ci(yte, preds[name], f1_score)
        summ = st.classification_summary(yte, preds[name])
        test_rows.append({"modelo": name, "auc": auc_ci["estimate"], "auc_ci_low": auc_ci["ci_low"],
                          "auc_ci_high": auc_ci["ci_high"], "pr_auc": average_precision_score(yte, p),
                          "f1": f1_ci["estimate"], "f1_ci_low": f1_ci["ci_low"], "f1_ci_high": f1_ci["ci_high"],
                          "accuracy": summ["accuracy"], "acc_ci_low": summ["accuracy_ci"][0],
                          "acc_ci_high": summ["accuracy_ci"][1], "kappa": summ["kappa_cohen"],
                          "mcc": summ["mcc"], "brier": brier_score_loss(yte, p),
                          "umbral": thresholds[name],
                          "cv_auc_media": float(np.mean(cv_auc[name])),
                          "cv_auc_sd": float(np.std(cv_auc[name], ddof=1))})
    test_df = pd.DataFrame(test_rows).sort_values("auc", ascending=False)
    best = test_df.iloc[0]["modelo"]
    log(test_df[["modelo", "auc", "auc_ci_low", "auc_ci_high", "f1", "accuracy"]].to_string(index=False))

    names = list(models)
    delong = [st.delong_test(yte, probs[a], probs[b], a, b)
              for i, a in enumerate(names) for b in names[i + 1:]]
    mcn = [st.mcnemar_test(yte, preds[a], preds[b], a, b)
           for i, a in enumerate(names) for b in names[i + 1:]]
    for lst, key in ((delong, "p_value"), (mcn, "p_value")):
        adj = st.multipletests([d[key] for d in lst], method="holm")[1]
        for d, pa in zip(lst, adj):
            d["p_holm"] = float(pa)
            d["decision_holm"] = st._verdict(pa)
    cochran = st.cochran_q_test(yte, preds)
    majority = max(yte.mean(), 1 - yte.mean())
    binom = st.binomial_vs_baseline(yte, preds[best], majority)
    calib = st.calibration_spiegelhalter(yte, probs[best])
    frac_pos, mean_pred = calibration_curve(yte, probs[best], n_bins=10, strategy="quantile")

    # Curvas del mejor modelo
    fpr, tpr, _ = roc_curve(yte, probs[best])
    prec, rec, _ = precision_recall_curve(yte, probs[best])
    cm = confusion_matrix(yte, preds[best])
    curves = {m: dict(zip(("fpr", "tpr"), [v.tolist() for v in roc_curve(yte, probs[m])[:2]]))
              for m in names}

    # Importancia por permutación en test (mejor modelo)
    pi = permutation_importance(models[best], Xte, yte, scoring="roc_auc", n_repeats=15,
                                random_state=config.SEED, n_jobs=-1)
    imp = pd.DataFrame({"variable": Xte.columns, "importancia": pi.importances_mean,
                        "sd": pi.importances_std}).sort_values("importancia", ascending=False)
    imp["etiqueta"] = imp["variable"].map(lambda v: LABELS.get(v, v))

    # Logit inferencial con errores robustos por clúster (observador)
    logit = _robust_logit(X, y, groups)

    # Modelo final para la app: mejor modelo reentrenado con todos los datos
    final = make_models()[best]
    final.fit(X, y)
    joblib.dump({"model": final, "name": best, "threshold": thresholds[best],
                 "features": NUMERIC + CATEGORICAL}, config.MODELS_DIR / "calidad.joblib")

    results = {
        "n": int(len(raw)), "n_train": int(len(ytr)), "n_test": int(len(yte)),
        "n_users": int(len(np.unique(groups))), "rg_rate": float(y.mean()),
        "best": best, "test": test_df.to_dict("records"),
        "cv_auc": cv_auc_df.to_dict("list"), "cv_f1": cv_f1_df.to_dict("list"),
        "friedman": friedman, "pairwise_cv": pairwise.to_dict("records"),
        "delong": delong, "mcnemar": mcn, "cochran": cochran, "binomial": binom,
        "calibration": {**calib, "frac_pos": frac_pos.tolist(), "mean_pred": mean_pred.tolist()},
        "roc_best": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
        "pr_best": {"precision": prec.tolist(), "recall": rec.tolist()},
        "roc_all": curves, "confusion": cm.tolist(),
        "importance": imp.to_dict("records"), "logit": logit,
    }
    (config.ARTIFACTS_DIR / "calidad_resultados.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    log(f"Modelo de calidad guardado: {best}")
    return results


def _robust_logit(X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> list[dict]:
    """Logit con variables numéricas estandarizadas y SE robustos agrupados por observador.

    Se ajusta solo con organismos silvestres: "cautivo" determina por regla el grado
    casual y provocaría separación perfecta.
    """
    wild = X["captive"].values == 0
    X, y, groups = X[wild].copy(), y[wild], groups[wild]
    X["owner_species_level"] = ((X["owner_rank_level"] <= 10) & (X["owner_no_id"] == 0)).astype(int)
    cols = ["log_pos_acc", "pos_acc_missing", "obscured", "has_time", "n_photos",
            "n_sounds", "log_desc_len", "log_megapixels", "log_delay_days", "log_user_obs",
            "log_user_age_days", "owner_species_level", "owner_no_id", "owner_id_vision"]
    Z = X[cols].astype(float)
    Z = Z.loc[:, Z.std() > 0]
    Z = (Z - Z.mean()) / Z.std()
    ic = pd.get_dummies(X["owner_iconic"], prefix="taxon", drop_first=False, dtype=float)
    # Referencia: Aves. "Desconocido" ya queda representado por owner_no_id.
    keep = [c for c in ic.columns if c not in ("taxon_Desconocido", "taxon_Aves") and ic[c].sum() >= 30]
    Z = pd.concat([Z, ic[keep]], axis=1)
    Z = sm.add_constant(Z)
    res = sm.Logit(y, Z).fit(disp=0, maxiter=200, cov_type="cluster", cov_kwds={"groups": groups})
    ci = res.conf_int()
    rows = []
    for v in res.params.index:
        rows.append({"variable": v, "etiqueta": LABELS.get(v, v.replace("taxon_", "Taxón propuesto: ")),
                     "coef": float(res.params[v]), "se_robusto": float(res.bse[v]),
                     "odds_ratio": float(np.exp(res.params[v])),
                     "or_ci_low": float(np.exp(ci.loc[v, 0])), "or_ci_high": float(np.exp(ci.loc[v, 1])),
                     "z": float(res.tvalues[v]), "p_value": float(res.pvalues[v])})
    rows.append({"variable": "_pseudo_r2", "etiqueta": "Pseudo R² de McFadden",
                 "coef": float(res.prsquared), "se_robusto": np.nan, "odds_ratio": np.nan,
                 "or_ci_low": np.nan, "or_ci_high": np.nan, "z": np.nan,
                 "p_value": float(res.llr_pvalue)})
    return rows
