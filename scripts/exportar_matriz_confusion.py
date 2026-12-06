"""Exporta matriz de confusión y métricas por especie desde el JSON existente."""
from __future__ import annotations

import json

import pandas as pd

import config

sp = json.loads((config.ARTIFACTS_DIR / "especies_resultados.json").read_text(encoding="utf-8"))
classes = sp["classes"]
cm = pd.DataFrame(sp["confusion"], index=classes, columns=classes)
cm.to_csv(config.ARTIFACTS_DIR / "matriz_confusion_especies.csv", encoding="utf-8-sig")

rows = []
for cls in classes:
    r = sp["report"][cls]
    rows.append({
        "especie": cls,
        "nombre_comun": sp["common_names"].get(cls, ""),
        "precision": r["precision"],
        "recall": r["recall"],
        "f1": r["f1-score"],
        "soporte": int(r["support"]),
    })
pd.DataFrame(rows).to_csv(
    config.ARTIFACTS_DIR / "metricas_por_especie.csv", index=False, encoding="utf-8-sig"
)
print("ok", cm.shape, len(rows))
