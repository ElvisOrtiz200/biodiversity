"""Reajusta las cuatro variantes del clasificador sobre la misma partición y compara en pares.

Usa los embeddings en caché y el mismo código de core/train_species.py. Guarda predicciones y
probabilidades por imagen, verifica que las métricas coinciden con especies_resultados.json,
calcula diferencias pareadas (bootstrap) y McNemar, y la calibración (ECE) de cada variante.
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
from core.train_species import MODELS, _fit_predict, compute_embeddings, meta_features, species_level


def ece(conf: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict]]:
    edges = np.linspace(0, 1, n_bins + 1)
    total, rows = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if not m.any():
            continue
        acc, cf = float(correct[m].mean()), float(conf[m].mean())
        total += m.mean() * abs(acc - cf)
        rows.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": int(m.sum()), "confianza_media": cf, "exactitud": acc})
    return float(total), rows


def main():
    df = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet").reset_index(drop=True)
    df = df[df["latitude"].notna()].reset_index(drop=True)
    df["taxon_name"] = species_level(df["taxon_name"])
    le = LabelEncoder().fit(df["taxon_name"])
    y = le.transform(df["taxon_name"])
    groups = df["user_id"].astype(int).values
    month = pd.to_datetime(df["observed_on"], errors="coerce").dt.month.fillna(6).values
    meta = meta_features(df["latitude"], df["longitude"], month)
    feats = compute_embeddings(df, log=lambda *_: None)

    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(df, y, groups))
    ytr, yte = y[tr], y[te]

    ref = {r["modelo"]: r for r in json.loads(
        (config.ARTIFACTS_DIR / "especies_resultados.json").read_text(encoding="utf-8"))["test"]}

    probs, preds, verif, calib = {}, {}, [], {}
    rows = pd.DataFrame({"id": df.loc[te, "id"].values, "y_true": le.inverse_transform(yte)})
    for name in MODELS:
        p, _ = _fit_predict(name, feats, meta, ytr, tr, te)
        probs[name], preds[name] = p, p.argmax(1)
        acc = accuracy_score(yte, preds[name])
        f1 = f1_score(yte, preds[name], average="macro")
        verif.append({"modelo": name, "accuracy_recalc": acc, "accuracy_json": ref[name]["accuracy"],
                      "f1_recalc": f1, "f1_json": ref[name]["f1_macro"],
                      "coincide": bool(abs(acc - ref[name]["accuracy"]) < 1e-9
                                       and abs(f1 - ref[name]["f1_macro"]) < 1e-9)})
        conf = p.max(1)
        e, bins = ece(conf, preds[name] == yte)
        calib[name] = {"ece_10_bins": e, "bins": bins}
        key = name.replace(" ", "_").replace("-", "")
        rows[f"pred_{key}"] = le.inverse_transform(preds[name])
        rows[f"conf_{key}"] = conf
        top5 = np.argsort(-p, axis=1)[:, :5]
        rows[f"top5_{key}"] = [json.dumps([le.classes_[j] for j in r], ensure_ascii=False) for r in top5]
    rows.to_csv(config.ARTIFACTS_DIR / "predicciones_test_4_variantes.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(config.ARTIFACTS_DIR / "probabilidades_test_4_variantes.npz",
                        ids=df.loc[te, "id"].values, y_true=yte, classes=np.array(le.classes_),
                        **{n.replace(" ", "_").replace("-", ""): probs[n] for n in MODELS})

    rng = np.random.default_rng(config.SEED)
    n = len(yte)
    idx_boot = [rng.integers(0, n, n) for _ in range(config.N_BOOT)]
    pares = [("Fusión multimodal", "Ensemble"), ("Ensemble", "EfficientNet-B0"),
             ("EfficientNet-B0", "ResNet50"), ("Fusión multimodal", "ResNet50"),
             ("Fusión multimodal", "EfficientNet-B0")]
    comp = []
    for a, b in pares:
        pa, pb = preds[a], preds[b]
        d_f1 = f1_score(yte, pa, average="macro") - f1_score(yte, pb, average="macro")
        d_acc = accuracy_score(yte, pa) - accuracy_score(yte, pb)
        boots = np.array([f1_score(yte[i], pa[i], average="macro") - f1_score(yte[i], pb[i], average="macro")
                          for i in idx_boot])
        ok_a, ok_b = pa == yte, pb == yte
        n01, n10 = int((~ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())
        table = [[int((ok_a & ok_b).sum()), n10], [n01, int((~ok_a & ~ok_b).sum())]]
        mc = mcnemar(table, exact=True)
        lo, hi = float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
        comp.append({"a": a, "b": b, "diff_accuracy": float(d_acc), "diff_f1_macro": float(d_f1),
                     "diff_f1_ci_low": lo, "diff_f1_ci_high": hi,
                     "ic_incluye_cero": bool(lo <= 0 <= hi),
                     "solo_a_acierta": n10, "solo_b_acierta": n01, "mcnemar_p_exacto": float(mc.pvalue)})

    out = {"n_test": int(n), "n_boot": config.N_BOOT, "seed": config.SEED,
           "verificacion_contra_json": verif, "comparaciones_pareadas": comp, "calibracion": calib,
           "nota": "Mismas particiones (StratifiedGroupKFold por user_id, semilla 42) y mismos embeddings "
                   "para las cuatro variantes; diferencias descriptivas con IC bootstrap pareado y McNemar exacto."}
    (config.ARTIFACTS_DIR / "comparacion_pareada_modelos.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"verif": verif, "comp": comp,
                      "ece": {k: v["ece_10_bins"] for k, v in calib.items()}}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
