"""Modelo de grado de investigación: sensibilidad temporal de predictores, línea base de reglas y
bootstrap por usuario.

1. Reproduce la partición y la regresión logística de core/train_quality.py y verifica el AUC publicado.
2. Reajusta el modelo retirando predictores cuyo valor no corresponde al instante de registro:
   - B: sin los conteos del perfil del usuario (observaciones, identificaciones, especies), que la API
     devuelve con su valor en la fecha de descarga, no en la fecha de la observación.
   - C: además sin atributos editables después del registro (n.º de fotos y sonidos, descripción,
     etiquetas, licencia), cuyo valor también es el de la descarga.
   El umbral de cada variante se fija con predicciones fuera de pliegue del entrenamiento.
3. Línea base de reglas inspirada en el Data Quality Assessment de iNaturalist: observación verificable
   (fecha, coordenadas, foto o sonido, silvestre) y propuesta del autor a nivel de especie o inferior.
4. IC por bootstrap por clúster (se remuestrean usuarios del conjunto de prueba).
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from statsmodels.stats.contingency_tables import mcnemar

import config
from core.features import CATEGORICAL, NUMERIC, build_features, target
from core.train_quality import _best_threshold

PERFIL_ACTUAL = ["log_user_obs", "log_user_ids", "log_user_species"]
EDITABLES_NUM = ["n_photos", "n_sounds", "log_desc_len", "n_tags"]
EDITABLES_CAT = ["license"]

VARIANTES = {
    "A. Completo (publicado)": (NUMERIC, CATEGORICAL),
    "B. Sin conteos actuales del perfil": ([c for c in NUMERIC if c not in PERFIL_ACTUAL], CATEGORICAL),
    "C. Sin perfil actual ni atributos editables": (
        [c for c in NUMERIC if c not in PERFIL_ACTUAL + EDITABLES_NUM],
        [c for c in CATEGORICAL if c not in EDITABLES_CAT]),
}

INVENTARIO = [
    ("Precisión GPS; ubicación oculta; latitud; longitud", "positional_accuracy, geoprivacy, obscured, geojson",
     "Al registrar; editable", "Valor en la fecha de descarga"),
    ("Cautivo/cultivado", "captive", "Al registrar; puede cambiar por votos de la comunidad",
     "Valor en la fecha de descarga"),
    ("Hora y mes de la observación", "time_observed_at, observed_on", "Al registrar", "Fecha del evento"),
    ("Retraso en subir", "created_at − observed_on", "Al registrar", "Inmutable (created_at)"),
    ("N.º de fotos y sonidos; descripción; etiquetas; megapíxeles", "photos, sounds, description, tags",
     "Al registrar; editable", "Valor en la fecha de descarga"),
    ("Licencia", "license_code", "Al registrar; editable", "Valor en la fecha de descarga"),
    ("Aplicación", "oauth_application_id", "Al registrar", "Inmutable"),
    ("Antigüedad de la cuenta", "created_at − user.created_at", "Al registrar", "Reconstruida a la fecha de registro"),
    ("Experiencia: observaciones, identificaciones y especies", "user.observations_count, "
     "identifications_count, species_count", "No: perfil actual", "Valor en la fecha de descarga (posterior)"),
    ("Identificación del autor (nivel, grupo, uso de visión, sin identificación)",
     "primera identificación propia (own_observation)", "Normalmente al registrar",
     "Primera identificación propia; su fecha no se conservó"),
]


def pipe(num, cat):
    pre = ColumnTransformer([("num", StandardScaler(), num),
                             ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=3000, C=1.0))])


def binary_metrics(y, pred, p=None):
    out = {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
           "recall_sensibilidad": recall_score(y, pred), "especificidad": recall_score(1 - y, 1 - pred),
           "f1": f1_score(y, pred)}
    if p is not None:
        out["auc"] = roc_auc_score(y, p)
    return out


def main():
    raw = pd.read_parquet(config.RAW_DIR / "observaciones_calidad.parquet")
    raw = raw[raw["user_id"].notna()].reset_index(drop=True)
    X = build_features(raw)
    y = target(raw).values
    groups = raw["user_id"].astype(int).values
    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(X, y, groups))
    Xtr, Xte, ytr, yte, gtr, gte = X.iloc[tr], X.iloc[te], y[tr], y[te], groups[tr], groups[te]

    created = pd.to_datetime(raw["created_at"], errors="coerce", utc=True)
    fechas = {"created_at_min": str(created.min()), "created_at_max": str(created.max())}

    probs, preds, thresholds, cv_auc = {}, {}, {}, {}
    for name, (num, cat) in VARIANTES.items():
        oof = np.zeros(len(ytr))
        aucs = []
        cv = StratifiedGroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.SEED)
        for a, b in cv.split(Xtr, ytr, gtr):
            m = pipe(num, cat).fit(Xtr.iloc[a], ytr[a])
            oof[b] = m.predict_proba(Xtr.iloc[b])[:, 1]
            aucs.append(roc_auc_score(ytr[b], oof[b]))
        thresholds[name] = _best_threshold(ytr, oof)
        cv_auc[name] = (float(np.mean(aucs)), float(np.std(aucs, ddof=1)))
        p = pipe(num, cat).fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        probs[name], preds[name] = p, (p >= thresholds[name]).astype(int)

    r = raw.iloc[te]
    verificable = (r["observed_on"].notna() & r["latitude"].notna() & r["longitude"].notna()
                   & ((r["n_photos"].fillna(0) > 0) | (r["n_sounds"].fillna(0) > 0))
                   & ~r["captive"].fillna(False).astype(bool))
    especie = pd.to_numeric(r["owner_id_rank_level"], errors="coerce").fillna(100) <= 10
    regla = (verificable & especie).astype(int).values
    nombre_regla = "D. Reglas DQA (verificable + propuesta a nivel de especie)"
    preds[nombre_regla] = regla

    users = np.unique(gte)
    idx_by_user = {u: np.flatnonzero(gte == u) for u in users}
    rng = np.random.default_rng(config.SEED)
    reps = [np.concatenate([idx_by_user[u] for u in rng.choice(users, size=len(users), replace=True)])
            for _ in range(config.N_BOOT)]

    def q(a):
        return float(np.quantile(a, 0.025)), float(np.quantile(a, 0.975))

    tabla = []
    for name in list(VARIANTES) + [nombre_regla]:
        p = probs.get(name)
        point = binary_metrics(yte, preds[name], p)
        boots = {k: [] for k in point}
        for idx in reps:
            for k, v in binary_metrics(yte[idx], preds[name][idx], None if p is None else p[idx]).items():
                boots[k].append(v)
        row = {"modelo": name, "umbral": thresholds.get(name),
               "cv_auc_media": cv_auc.get(name, (None, None))[0], "cv_auc_sd": cv_auc.get(name, (None, None))[1]}
        for k, v in point.items():
            lo, hi = q(boots[k])
            row.update({k: float(v), f"{k}_ci_low": lo, f"{k}_ci_high": hi})
        tabla.append(row)

    ref = "A. Completo (publicado)"
    comp = []
    for other in [n for n in list(VARIANTES) + [nombre_regla] if n != ref]:
        d_f1 = [f1_score(yte[i], preds[ref][i]) - f1_score(yte[i], preds[other][i]) for i in reps]
        row = {"a": ref, "b": other, "diff_f1": float(f1_score(yte, preds[ref]) - f1_score(yte, preds[other])),
               "diff_f1_ci": q(d_f1)}
        if other in probs:
            d_auc = [roc_auc_score(yte[i], probs[ref][i]) - roc_auc_score(yte[i], probs[other][i]) for i in reps]
            row.update({"diff_auc": float(roc_auc_score(yte, probs[ref]) - roc_auc_score(yte, probs[other])),
                        "diff_auc_ci": q(d_auc)})
        ok_a, ok_b = preds[ref] == yte, preds[other] == yte
        t = [[int((ok_a & ok_b).sum()), int((ok_a & ~ok_b).sum())], [int((~ok_a & ok_b).sum()), int((~ok_a & ~ok_b).sum())]]
        row["mcnemar_p_exacto"] = float(mcnemar(t, exact=True).pvalue)
        comp.append(row)

    publicado = json.loads((config.ARTIFACTS_DIR / "calidad_resultados.json").read_text(encoding="utf-8"))
    pub = {r_["modelo"]: r_ for r_ in publicado["test"]}
    out = {
        "n_train": int(len(tr)), "n_test": int(len(te)), "n_usuarios_test": int(len(users)),
        "descarga": json.loads((config.RAW_DIR / "manifest.json").read_text(encoding="utf-8")),
        "rango_created_at": fechas,
        "verificacion_auc_publicado": {"recalculado": float(roc_auc_score(yte, probs[ref])),
                                       "publicado": pub["Regresión logística"]["auc"]},
        "seleccion_por_cv_auc": {m: {"cv_auc_media": v["cv_auc_media"], "test_auc": v["auc"]}
                                 for m, v in pub.items()},
        "inventario_predictores": [dict(zip(("predictor", "campo_api", "disponible_al_registrar", "valor_usado"), r_))
                                   for r_ in INVENTARIO],
        "metricas": tabla, "comparaciones": comp,
        "metodo_ic": "Bootstrap por clúster: se remuestrean usuarios del conjunto de prueba (2000 réplicas, semilla 42).",
    }
    (config.ARTIFACTS_DIR / "calidad_temporalidad_y_linea_base.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("verificacion_auc_publicado", "seleccion_por_cv_auc", "metricas",
                                          "comparaciones", "rango_created_at")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
