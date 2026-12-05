"""Paso 1: descarga del dataset público (iNaturalist, Perú 2023-2024).

Uso:
    python descargar_datos.py            # todo
    python descargar_datos.py --solo calidad
    python descargar_datos.py --solo imagenes
"""
import argparse
import json
from datetime import datetime, timezone

import pandas as pd

import config
from core import inat


def main(solo: str | None):
    meta_path = config.RAW_DIR / "manifest.json"
    manifest = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    manifest.update({
        "source": "iNaturalist API v1 (https://api.inaturalist.org/v1)",
        "place": f"{config.PLACE_NAME} (place_id={config.PLACE_ID})",
        "period": f"{config.DATE_FROM} a {config.DATE_TO}",
        "license": "Observaciones y fotos con licencias Creative Commons elegidas por cada autor",
        "citation": "iNaturalist contributors, iNaturalist (2024). https://www.inaturalist.org",
    })

    if solo in (None, "calidad"):
        print("[1/2] Descargando observaciones para el modelo de control de calidad...")
        df = inat.download_quality_dataset()
        df.to_parquet(config.RAW_DIR / "observaciones_calidad.parquet", index=False)
        print(f"  -> {len(df)} observaciones; grados: {df['quality_grade'].value_counts().to_dict()}")
        manifest["quality_dataset"] = {"n": int(len(df)),
                                       "downloaded_at": datetime.now(timezone.utc).isoformat()}

    if solo in (None, "imagenes"):
        print(f"[2/2] Top {config.N_SPECIES} especies con grado de investigación...")
        sp = inat.top_species(config.N_SPECIES)
        sp.to_csv(config.RAW_DIR / "especies.csv", index=False)
        print(sp[["taxon_name", "common_name", "n_research"]].to_string(index=False))
        rows = []
        for _, s in sp.iterrows():
            obs = inat.species_observations(int(s.taxon_id), 200)
            # Máximo de fotos por observador y especie para evitar pseudo-replicación
            obs = (pd.DataFrame(obs).groupby("user_id", group_keys=False)
                   .head(config.MAX_PER_USER_SPECIES).head(config.IMGS_PER_SPECIES).to_dict("records"))
            for o in obs:  # las subespecies se agrupan en la especie solicitada
                o["taxon_name"], o["common_name"] = s.taxon_name, s.common_name
            rows.extend(obs)
            print(f"  {s.taxon_name}: {len(obs)} observaciones con foto CC")
        df = pd.DataFrame(rows).drop_duplicates("id")
        df = inat.download_images(df)
        df.to_parquet(config.RAW_DIR / "observaciones_imagenes.parquet", index=False)
        print(f"  -> {len(df)} imágenes en {config.IMG_DIR}")
        manifest["image_dataset"] = {"n": int(len(df)), "n_species": int(df["taxon_id"].nunique()),
                                     "downloaded_at": datetime.now(timezone.utc).isoformat()}

    meta_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Listo. Manifiesto en", meta_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["calidad", "imagenes"], default=None)
    main(ap.parse_args().solo)
