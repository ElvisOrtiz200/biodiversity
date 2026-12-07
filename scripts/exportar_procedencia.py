"""Paquete de procedencia de datos: consultas a iNaturalist, identificadores, partición y hashes.

No redistribuye imágenes ni metadatos completos; publica lo necesario para reconstruir y auditar
los conjuntos: identificadores de observación con su partición y grado, parámetros exactos de las
consultas, conteos por etapa y SHA-256 de los archivos de entrada, modelos y artefactos.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

import config
from core.features import build_features, target

OUT = config.DATA_DIR / "procedencia"
OUT.mkdir(exist_ok=True)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    manifest = json.loads((config.RAW_DIR / "manifest.json").read_text(encoding="utf-8"))

    q = pd.read_parquet(config.RAW_DIR / "observaciones_calidad.parquet")
    n_descargadas = len(q)
    q = q[q["user_id"].notna()].reset_index(drop=True)
    y = target(q).values
    groups = q["user_id"].astype(int).values
    sgkf = StratifiedGroupKFold(n_splits=int(1 / config.TEST_SIZE), shuffle=True, random_state=config.SEED)
    tr, te = next(sgkf.split(build_features(q), y, groups))
    split = np.array(["train"] * len(q), dtype=object)
    split[te] = "test"
    q[["id", "user_id", "quality_grade", "observed_on", "created_at", "license_code"]].assign(split=split).to_csv(
        OUT / "ids_calidad_particion.csv", index=False, encoding="utf-8")

    img = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet")
    img[["id", "taxon_id", "taxon_name", "user_id", "observed_on", "photo_license", "photo_url"]].to_csv(
        OUT / "ids_imagenes_licencias.csv", index=False, encoding="utf-8")

    consultas = {
        "api": config.INAT_API,
        "user_agent": config.USER_AGENT,
        "fechas_descarga": {"calidad": manifest["quality_dataset"]["downloaded_at"],
                            "imagenes": manifest["image_dataset"]["downloaded_at"]},
        "conjunto_calidad": {
            "endpoint": "GET /observations",
            "parametros": {"place_id": config.PLACE_ID, "photos": "true", "per_page": 200, "order_by": "random",
                           "d1/d2": "primer y último día de cada mes entre 2023-01 y 2024-12",
                           "quality_grade": ["research", "needs_id", "casual"]},
            "diseno": "Muestreo estratificado: 200 observaciones aleatorias por mes y por grado (24 × 3 × 200). "
                      "La proporción de grado de investigación (1/3) es fijada por el diseño, no la prevalencia real.",
            "conteos": {"descargadas": int(n_descargadas), "tras_quitar_user_id_nulo": int(len(q)),
                        "train": int(len(tr)), "test": int(len(te)),
                        "usuarios": int(len(np.unique(groups))),
                        "por_grado": q["quality_grade"].value_counts().to_dict()},
            "nota_licencias": "Solo se usan metadatos (no imágenes); license_code nulo indica que el autor no "
                              "eligió licencia CC para la observación.",
        },
        "conjunto_imagenes": {
            "endpoint_especies": "GET /observations/species_counts",
            "parametros_especies": {"place_id": config.PLACE_ID, "quality_grade": "research", "photos": "true",
                                    "d1": config.DATE_FROM, "d2": config.DATE_TO, "per_page": config.N_SPECIES},
            "endpoint_observaciones": "GET /observations",
            "parametros_observaciones": {"place_id": config.PLACE_ID, "taxon_id": "cada una de las 20 especies",
                                         "quality_grade": "research", "photos": "true", "d1": config.DATE_FROM,
                                         "d2": config.DATE_TO, "per_page": 200, "order_by": "random"},
            "filtros": [f"foto con licencia CC ({', '.join(sorted(['cc0', 'cc-by', 'cc-by-nc', 'cc-by-sa', 'cc-by-nd', 'cc-by-nc-sa', 'cc-by-nc-nd']))})",
                        f"máximo {config.MAX_PER_USER_SPECIES} observaciones por observador y especie",
                        f"máximo {config.IMGS_PER_SPECIES} observaciones por especie",
                        "descarga de imagen correcta (tamaño medium, lado máximo 384 px)",
                        "subespecies agrupadas en la especie (primeras dos palabras del nombre)",
                        "coordenadas no nulas"],
            "conteos": {"imagenes": int(len(img)), "taxon_id_distintos": int(img["taxon_id"].nunique()),
                        "especies": int(img["taxon_name"].str.split().str[:2].str.join(" ").nunique()),
                        "observadores": int(img["user_id"].nunique()),
                        "licencias_foto": img["photo_license"].value_counts().to_dict()},
            "particion": "artifacts/particion_especies_train_test.csv",
        },
    }
    (OUT / "consultas_inaturalist.json").write_text(json.dumps(consultas, indent=2, ensure_ascii=False, default=int),
                                                   encoding="utf-8")

    files = sorted(list(config.RAW_DIR.glob("*.parquet")) + list(config.RAW_DIR.glob("*.csv"))
                   + list(config.MODELS_DIR.glob("*.joblib")) + list(config.ARTIFACTS_DIR.glob("*"))
                   + [config.DB_PATH, config.ROOT / "requirements.lock"] + list(OUT.glob("*.csv")))
    hashes = {str(p.relative_to(config.ROOT)).replace("\\", "/"): sha256(p) for p in files if p.is_file()}
    (OUT / "sha256.json").write_text(json.dumps(hashes, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(consultas["conjunto_calidad"]["conteos"], ensure_ascii=False))
    print(json.dumps(consultas["conjunto_imagenes"]["conteos"], ensure_ascii=False))
    print(len(hashes), "hashes")


if __name__ == "__main__":
    main()
