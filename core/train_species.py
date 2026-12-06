"""Clasificador de especies a partir de fotos ciudadanas (iNaturalist, Research Grade).

Experimentos (transferencia de aprendizaje con extractor congelado + cabeza logística):
1. ResNet50          2. EfficientNet-B0
3. Ensemble (promedio de probabilidades de 1 y 2)
4. Fusión multimodal (embeddings de ambas redes + mes y coordenadas)

Split de test agrupado por observador; CV 5 folds agrupada en el train.
"""
from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, top_k_accuracy_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KernelDensity
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import config
from core import stats_tests as st
from core.embeddings import BACKBONES, embed_images, load_backbone


def meta_features(lat, lon, month) -> np.ndarray:
    lat, lon, month = (np.asarray(v, dtype=float) for v in (lat, lon, month))
    return np.column_stack([np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12),
                            lat / 10.0, lon / 10.0])


def species_level(names: pd.Series) -> pd.Series:
    return names.str.split().str[:2].str.join(" ")


def head(C: float = 0.5):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def compute_embeddings(df: pd.DataFrame, log=print) -> dict:
    """Embeddings por id de observación, con caché incremental."""
    cache = config.ARTIFACTS_DIR / "embeddings.npz"
    store = {k: {} for k in BACKBONES}
    if cache.exists():
        d = np.load(cache)
        for k in BACKBONES:
            store[k] = dict(zip(d["ids"].tolist(), d[k]))
    missing = df[~df["id"].isin(store["resnet50"].keys())]
    if len(missing):
        imgs = [Image.open(p).convert("RGB") for p in missing["image_path"]]
        for name in BACKBONES:
            log(f"  extrayendo embeddings con {name} ({len(imgs)} imágenes nuevas)...")
            emb = embed_images(load_backbone(name), imgs)
            store[name].update(zip(missing["id"].tolist(), emb))
        ids = np.array(list(store["resnet50"].keys()))
        np.savez_compressed(cache, ids=ids, **{k: np.stack([store[k][i] for i in ids]) for k in BACKBONES})
    else:
        log("  embeddings en caché")
    return {k: np.stack([store[k][i] for i in df["id"]]) for k in BACKBONES}


def _fit_predict(name, feats, meta, ytr, tr, te):
    if name == "ResNet50":
        m = head().fit(feats["resnet50"][tr], ytr)
        return m.predict_proba(feats["resnet50"][te]), m
    if name == "EfficientNet-B0":
        m = head().fit(feats["efficientnet_b0"][tr], ytr)
        return m.predict_proba(feats["efficientnet_b0"][te]), m
    if name == "Ensemble":
        pa, _ = _fit_predict("ResNet50", feats, meta, ytr, tr, te)
        pb, _ = _fit_predict("EfficientNet-B0", feats, meta, ytr, tr, te)
        return (pa + pb) / 2, None
    if name == "Fusión multimodal":
        Xf = np.hstack([feats["resnet50"], feats["efficientnet_b0"], meta * 5])
        m = head().fit(Xf[tr], ytr)
        return m.predict_proba(Xf[te]), m
    raise ValueError(name)


MODELS = ["ResNet50", "EfficientNet-B0", "Ensemble", "Fusión multimodal"]


def train(log=print) -> dict:
    df = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet").reset_index(drop=True)
    df = df[df["latitude"].notna()].reset_index(drop=True)
    df["taxon_name"] = species_level(df["taxon_name"])
    sp = pd.read_csv(config.RAW_DIR / "especies.csv")
    le = LabelEncoder().fit(df["taxon_name"])
    y = le.transform(df["taxon_name"])
    groups = df["user_id"].astype(int).values
    month = pd.to_datetime(df["observed_on"], errors="coerce").dt.month.fillna(6).values
    meta = meta_features(df["latitude"], df["longitude"], month)
    feats = compute_embeddings(df, log)
    log(f"Dataset de imágenes: {len(df)} fotos, {len(le.classes_)} especies, "
        f"{len(np.unique(groups))} observadores")

    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(df, y, groups))
    ytr, yte = y[tr], y[te]

    # CV en train
    cv_acc, cv_f1 = {m: [] for m in MODELS}, {m: [] for m in MODELS}
    oof_conf = np.zeros(len(tr))
    oof_ok = np.zeros(len(tr), dtype=bool)
    cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
    n_tr_fold = n_te_fold = 0
    for k, (a, b) in enumerate(cv.split(tr, ytr, groups[tr])):
        n_tr_fold, n_te_fold = len(a), len(b)
        for name in MODELS:
            p, _ = _fit_predict(name, feats, meta, ytr[a], tr[a], tr[b])
            pred = p.argmax(1)
            cv_acc[name].append(accuracy_score(ytr[b], pred))
            cv_f1[name].append(f1_score(ytr[b], pred, average="macro"))
            if name == "Fusión multimodal":
                oof_conf[b] = p.max(1)
                oof_ok[b] = pred == ytr[b]
        log(f"  CV fold {k + 1}: " + ", ".join(f"{n[:10]}={cv_f1[n][-1]:.3f}" for n in MODELS))
    cv_f1_df, cv_acc_df = pd.DataFrame(cv_f1), pd.DataFrame(cv_acc)
    friedman = st.friedman_nemenyi(cv_f1_df)
    pairwise = st.pairwise_cv_tests(cv_f1_df, n_tr_fold, n_te_fold)

    # Test
    probs, preds, rows = {}, {}, []
    labels_idx = np.arange(len(le.classes_))
    for name in MODELS:
        p, _ = _fit_predict(name, feats, meta, ytr, tr, te)
        probs[name], preds[name] = p, p.argmax(1)
        summ = st.classification_summary(yte, preds[name])
        f1b = st.bootstrap_ci(yte, preds[name], lambda a, b: f1_score(a, b, average="macro"))
        rows.append({"modelo": name, "accuracy": summ["accuracy"], "acc_ci_low": summ["accuracy_ci"][0],
                     "acc_ci_high": summ["accuracy_ci"][1], "f1_macro": f1b["estimate"],
                     "f1_ci_low": f1b["ci_low"], "f1_ci_high": f1b["ci_high"],
                     "top3": top_k_accuracy_score(yte, p, k=3, labels=labels_idx),
                     "top5": top_k_accuracy_score(yte, p, k=5, labels=labels_idx),
                     "kappa": summ["kappa_cohen"], "mcc": summ["mcc"],
                     "cv_f1_media": float(np.mean(cv_f1[name])), "cv_f1_sd": float(np.std(cv_f1[name], ddof=1))})
    # Selección del modelo solo con CV (no con el test), para no sesgar el hold-out.
    test_df = pd.DataFrame(rows).sort_values("cv_f1_media", ascending=False)
    log(test_df[["modelo", "accuracy", "f1_macro", "f1_ci_low", "f1_ci_high", "top3", "cv_f1_media"]].to_string(index=False))
    best = test_df.iloc[0]["modelo"]

    mcn = [st.mcnemar_test(yte, preds[a], preds[b], a, b)
           for i, a in enumerate(MODELS) for b in MODELS[i + 1:]]
    adj = st.multipletests([d["p_value"] for d in mcn], method="holm")[1]
    for d, pa in zip(mcn, adj):
        d["p_holm"], d["decision_holm"] = float(pa), st._verdict(pa)
    cochran = st.cochran_q_test(yte, preds)
    baseline = np.bincount(ytr).max() / len(ytr)
    binom = st.binomial_vs_baseline(yte, preds[best], float(baseline))

    # Control de calidad: umbral de confianza elegido con OOF del modelo desplegado
    deploy = "Fusión multimodal"
    thr_grid = np.linspace(0.05, 0.95, 91)
    rc_oof = [{"umbral": float(t), "cobertura": float((oof_conf >= t).mean()),
               "exactitud": float(oof_ok[oof_conf >= t].mean()) if (oof_conf >= t).any() else np.nan}
              for t in thr_grid]
    target_acc = 0.95
    ok_thr = [r["umbral"] for r in rc_oof if r["exactitud"] >= target_acc and r["cobertura"] > 0.05]
    conf_thr = float(min(ok_thr)) if ok_thr else 0.8
    pt = probs[deploy]
    conf_te = pt.max(1)
    ok_te = pt.argmax(1) == yte
    rc_test = [{"umbral": float(t), "cobertura": float((conf_te >= t).mean()),
                "exactitud": float(ok_te[conf_te >= t].mean()) if (conf_te >= t).any() else np.nan}
               for t in thr_grid]
    auto = conf_te >= conf_thr
    selective = {"umbral": conf_thr, "objetivo_exactitud": target_acc,
                 "cobertura_test": float(auto.mean()),
                 "exactitud_aceptadas": float(ok_te[auto].mean()) if auto.any() else np.nan,
                 "exactitud_ci": st.wilson_ci(int(ok_te[auto].sum()), int(auto.sum())) if auto.any() else None,
                 "exactitud_revision": float(ok_te[~auto].mean()) if (~auto).any() else np.nan,
                 "n_auto": int(auto.sum()), "n_revision": int((~auto).sum())}
    # ¿La confianza separa aciertos de errores? Mann-Whitney
    from scipy.stats import mannwhitneyu
    mw = mannwhitneyu(conf_te[ok_te], conf_te[~ok_te], alternative="greater") if (~ok_te).any() else None
    conf_test = {"test": "Mann-Whitney (confianza aciertos > errores)",
                 "statistic": float(mw.statistic) if mw else np.nan,
                 "p_value": float(mw.pvalue) if mw else np.nan,
                 "mediana_aciertos": float(np.median(conf_te[ok_te])),
                 "mediana_errores": float(np.median(conf_te[~ok_te])) if (~ok_te).any() else np.nan,
                 "auc_confianza": float(st.auc_safe(ok_te.astype(int), conf_te)),
                 "decision": st._verdict(mw.pvalue) if mw else "n/a",
                 "h0": "La confianza del modelo es igual en aciertos y errores"}

    cm = confusion_matrix(yte, preds[deploy], labels=labels_idx)
    report = classification_report(yte, preds[deploy], labels=labels_idx,
                                   target_names=le.classes_, output_dict=True, zero_division=0)

    # Modelo final con todos los datos
    Xf = np.hstack([feats["resnet50"], feats["efficientnet_b0"], meta * 5])
    final = head().fit(Xf, y)
    emb_all = np.hstack([feats["resnet50"], feats["efficientnet_b0"]])
    emb_n = emb_all / np.linalg.norm(emb_all, axis=1, keepdims=True)
    centroids = np.vstack([emb_n[y == c].mean(0) for c in labels_idx])
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    sims = (emb_n * centroids[y]).sum(1)
    ood_thr = float(np.quantile(sims, 0.02))

    # Plausibilidad geográfica por especie (KDE haversine)
    geo = {}
    qual_path = config.RAW_DIR / "observaciones_calidad.parquet"
    extra = pd.read_parquet(qual_path) if qual_path.exists() else pd.DataFrame(columns=df.columns)
    extra = extra[extra["quality_grade"] == "research"].dropna(subset=["taxon_name"]).copy()
    extra["taxon_name"] = species_level(extra["taxon_name"])
    extra = extra[extra["taxon_name"].isin(le.classes_)]
    pts_all = pd.concat([df[["taxon_name", "latitude", "longitude"]],
                         extra[["taxon_name", "latitude", "longitude"]]]).dropna()
    for name, g in pts_all.groupby("taxon_name"):
        rad = np.radians(g[["latitude", "longitude"]].values.astype(float))
        kde = KernelDensity(bandwidth=0.02, metric="haversine").fit(rad)  # ~130 km
        ref = kde.score_samples(rad)
        geo[name] = {"kde": kde, "ref_scores": np.sort(ref), "n": len(g)}

    common = dict(zip(sp["taxon_name"], sp["common_name"]))
    iconic = dict(zip(sp["taxon_name"], sp["iconic_taxon"]))
    joblib.dump({"model": final, "classes": list(le.classes_), "common_names": common,
                 "iconic": iconic, "conf_threshold": conf_thr, "centroids": centroids,
                 "ood_threshold": ood_thr, "geo": geo, "name": deploy}, config.MODELS_DIR / "especies.joblib")

    examples = df.iloc[te][["id", "image_path", "taxon_name", "user_login"]].copy()
    examples["pred"] = le.inverse_transform(preds[deploy])
    examples["conf"] = conf_te
    examples.to_parquet(config.ARTIFACTS_DIR / "especies_test_pred.parquet", index=False)

    results = {
        "n": int(len(df)), "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_species": int(len(le.classes_)), "n_users": int(len(np.unique(groups))),
        "classes": list(le.classes_), "common_names": common, "best": best, "deploy": deploy,
        "test": test_df.to_dict("records"), "cv_f1": cv_f1_df.to_dict("list"),
        "cv_acc": cv_acc_df.to_dict("list"), "friedman": friedman,
        "pairwise_cv": pairwise.to_dict("records"), "mcnemar": mcn, "cochran": cochran,
        "binomial": binom, "selective": selective, "risk_coverage_oof": rc_oof,
        "risk_coverage_test": rc_test, "confidence_test": conf_test,
        "confusion": cm.tolist(), "report": report, "ood_threshold": ood_thr,
        "class_counts": df["taxon_name"].value_counts().to_dict(),
    }
    (config.ARTIFACTS_DIR / "especies_resultados.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    log(f"Modelo de especies guardado ({deploy}); umbral de confianza = {conf_thr:.2f}")
    return results
