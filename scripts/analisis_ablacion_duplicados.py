"""Ablación por modalidades (desde artefacto) y casi-duplicados train/test por embeddings."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import config


def main():
    sp = json.loads((config.ARTIFACTS_DIR / "especies_resultados.json").read_text(encoding="utf-8"))
    part = pd.read_csv(config.ARTIFACTS_DIR / "particion_especies_train_test.csv")

    # --- Ablación / comparación de modalidades ---
    rows = []
    for r in sp["test"]:
        rows.append({
            "modelo": r["modelo"],
            "modalidades": {
                "ResNet50": "imagen (ResNet50)",
                "EfficientNet-B0": "imagen (EfficientNet-B0)",
                "Ensemble": "imagen (promedio probs ResNet50+EfficientNet)",
                "Fusión multimodal": "imagen (ambos embeddings) + mes + coordenadas",
            }.get(r["modelo"], ""),
            "cv_f1_media": r["cv_f1_media"],
            "cv_f1_sd": r["cv_f1_sd"],
            "test_accuracy": r["accuracy"],
            "test_f1_macro": r["f1_macro"],
            "test_top3": r["top3"],
            "test_top5": r["top5"],
        })
    ab = pd.DataFrame(rows).sort_values("cv_f1_media", ascending=False)
    # aportes relativos vs peor línea base ResNet50 en test F1
    base = float(ab.loc[ab["modelo"] == "ResNet50", "test_f1_macro"].iloc[0])
    ab["delta_f1_vs_resnet50"] = ab["test_f1_macro"] - base
    # selección correcta por CV (no por test)
    elegido_cv = ab.iloc[0]["modelo"]
    fusion = ab.loc[ab["modelo"] == "Fusión multimodal"].iloc[0]
    ens = ab.loc[ab["modelo"] == "Ensemble"].iloc[0]
    # aporte del contexto tabular ≈ fusión - ensemble (misma imagen, + meta)
    aporte_contexto = float(fusion["test_f1_macro"] - ens["test_f1_macro"])

    abl = {
        "criterio_seleccion_cv": "argmax cv_f1_media",
        "modelo_elegido_por_cv": elegido_cv,
        "modelo_desplegado_a_priori": sp.get("deploy"),
        "nota_seleccion": (
            "El despliegue fue prefijado como Fusión multimodal en el código (deploy). "
            "Si la selección se hace solo con CV, el ranking favorece Ensemble "
            f"({ens['cv_f1_media']:.4f}) frente a Fusión ({fusion['cv_f1_media']:.4f}). "
            "El conjunto de prueba no debe usarse para elegir el modelo."
        ),
        "aporte_contexto_tabular_test_f1": aporte_contexto,
        "tabla": ab.to_dict("records"),
    }
    (config.ARTIFACTS_DIR / "ablacion_modalidades.json").write_text(
        json.dumps(abl, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    ab.to_csv(config.ARTIFACTS_DIR / "ablacion_modalidades.csv", index=False, encoding="utf-8-sig")

    # --- Casi-duplicados por similitud de embeddings ---
    emb_path = config.ARTIFACTS_DIR / "embeddings.npz"
    if not emb_path.exists():
        raise SystemExit("falta embeddings.npz")
    d = np.load(emb_path)
    ids = d["ids"]
    # usar concatenación resnet+effnet como en la fusión (sin meta)
    E = np.hstack([d["resnet50"], d["efficientnet_b0"]]).astype(np.float32)
    E = E / np.clip(np.linalg.norm(E, axis=1, keepdims=True), 1e-9, None)
    id_to_idx = {int(i): k for k, i in enumerate(ids.tolist())}

    train_ids = [int(x) for x in part.loc[part["split"] == "train", "id"] if int(x) in id_to_idx]
    test_ids = [int(x) for x in part.loc[part["split"] == "test", "id"] if int(x) in id_to_idx]
    tr = E[[id_to_idx[i] for i in train_ids]]
    te = E[[id_to_idx[i] for i in test_ids]]

    # para cada test, máxima similitud con train
    # bloques para memoria
    max_sim = np.full(len(te), -1.0, dtype=np.float32)
    max_j = np.full(len(te), -1, dtype=np.int32)
    bs = 256
    for a in range(0, len(te), bs):
        b = te[a:a + bs]
        S = b @ tr.T
        max_sim[a:a + bs] = S.max(axis=1)
        max_j[a:a + bs] = S.argmax(axis=1)

    thr_levels = [0.99, 0.98, 0.95, 0.90]
    counts = {str(t): int((max_sim >= t).sum()) for t in thr_levels}
    pairs = []
    order = np.argsort(-max_sim)[:30]
    for k in order:
        j = int(max_j[k])
        pairs.append({
            "test_id": test_ids[int(k)],
            "train_id": train_ids[j],
            "cosine_sim": float(max_sim[k]),
        })

    dup = {
        "n_train_emb": len(train_ids),
        "n_test_emb": len(test_ids),
        "metodo": "cosine sobre concat(ResNet50, EfficientNet-B0) L2-normalizado",
        "max_sim_media": float(max_sim.mean()),
        "max_sim_p50": float(np.percentile(max_sim, 50)),
        "max_sim_p95": float(np.percentile(max_sim, 95)),
        "max_sim_max": float(max_sim.max()),
        "conteo_por_umbral": counts,
        "top_pares": pairs,
        "interpretacion": (
            "Pares con similitud muy alta (≥0.98) son candidatos a casi-duplicados "
            "visuales entre train y test pese a distinta user_id."
        ),
    }
    (config.ARTIFACTS_DIR / "casi_duplicados_train_test.json").write_text(
        json.dumps(dup, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"ablacion": {"elegido_cv": elegido_cv, "aporte_contexto": aporte_contexto},
                      "duplicados": {"counts": counts, "max": dup["max_sim_max"],
                                     "p95": dup["max_sim_p95"]}}, indent=2))


if __name__ == "__main__":
    main()
