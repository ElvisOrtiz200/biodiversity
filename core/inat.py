"""Descarga de datos públicos desde la API v1 de iNaturalist.

Se respetan los límites de uso de la API (~1 petición por segundo) y solo se
conservan observaciones y fotos con licencia Creative Commons.
"""
from __future__ import annotations

import io
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from PIL import Image

import config

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": config.USER_AGENT})
CC_LICENSES = {"cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nd", "cc-by-nc-sa", "cc-by-nc-nd"}


def _get(endpoint: str, params: dict, retries: int = 5) -> dict:
    url = f"{config.INAT_API}/{endpoint}"
    for attempt in range(retries):
        try:
            r = SESSION.get(url, params=params, timeout=60)
            if r.status_code == 429:
                time.sleep(10 * (attempt + 1))
                continue
            r.raise_for_status()
            time.sleep(1.0)
            return r.json()
        except requests.RequestException:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError(f"No se pudo consultar {url} {params}")


def _owner_identification(obs: dict) -> dict | None:
    own = [i for i in obs.get("identifications", []) if i.get("own_observation")]
    if not own:
        return None
    return sorted(own, key=lambda i: i.get("created_at") or "")[0]


def flatten_observation(o: dict) -> dict:
    """Convierte una observación en un registro plano.

    Las columnas `post_*` se generan después del registro (votos de la
    comunidad) y no se usan como predictores.
    """
    user = o.get("user") or {}
    taxon = o.get("taxon") or {}
    own = _owner_identification(o) or {}
    own_taxon = own.get("taxon") or {}
    photos = o.get("photos") or []
    first = photos[0] if photos else {}
    dims = first.get("original_dimensions") or {}
    coords = (o.get("geojson") or {}).get("coordinates") or [None, None]
    return {
        "id": o["id"],
        "quality_grade": o.get("quality_grade"),
        "observed_on": o.get("observed_on"),
        "time_observed_at": o.get("time_observed_at"),
        "created_at": o.get("created_at"),
        "latitude": coords[1],
        "longitude": coords[0],
        "positional_accuracy": o.get("positional_accuracy"),
        "geoprivacy": o.get("geoprivacy"),
        "obscured": o.get("obscured"),
        "captive": o.get("captive"),
        "license_code": o.get("license_code"),
        "oauth_application_id": o.get("oauth_application_id"),
        "n_photos": len(photos),
        "n_sounds": len(o.get("sounds") or []),
        "description_len": len(o.get("description") or ""),
        "n_tags": len(o.get("tags") or []),
        "photo_width": dims.get("width"),
        "photo_height": dims.get("height"),
        "photo_license": first.get("license_code"),
        "photo_url": (first.get("url") or "").replace("square", "medium"),
        "user_id": user.get("id"),
        "user_login": user.get("login"),
        "user_created_at": user.get("created_at"),
        "user_observations_count": user.get("observations_count"),
        "user_identifications_count": user.get("identifications_count"),
        "user_species_count": user.get("species_count"),
        "owner_id_rank": (own_taxon.get("rank") or "ninguno"),
        "owner_id_rank_level": own_taxon.get("rank_level"),
        "owner_id_vision": bool(own.get("vision")) if own else False,
        "owner_id_iconic": own_taxon.get("iconic_taxon_name") or "Desconocido",
        "taxon_id": taxon.get("id"),
        "taxon_name": taxon.get("name"),
        "taxon_rank": taxon.get("rank"),
        "iconic_taxon": taxon.get("iconic_taxon_name") or "Desconocido",
        "common_name": taxon.get("preferred_common_name"),
        "post_identifications_count": o.get("identifications_count"),
        "post_num_agreements": o.get("num_identification_agreements"),
        "post_num_disagreements": o.get("num_identification_disagreements"),
        "post_comments_count": o.get("comments_count"),
        "post_faves_count": o.get("faves_count"),
    }


def download_quality_dataset(log=print) -> pd.DataFrame:
    """Muestra aleatoria por mes y por grado de calidad (Perú, 2023-2024)."""
    months = pd.date_range(config.DATE_FROM, config.DATE_TO, freq="MS")
    rows = []
    for m in months:
        d1 = m.strftime("%Y-%m-%d")
        d2 = (m + pd.offsets.MonthEnd(0)).strftime("%Y-%m-%d")
        for grade in ("research", "needs_id", "casual"):
            data = _get("observations", {
                "place_id": config.PLACE_ID, "d1": d1, "d2": d2, "photos": "true",
                "quality_grade": grade, "per_page": 200, "order_by": "random",
            })
            batch = [flatten_observation(o) for o in data["results"]]
            rows.extend(batch)
            log(f"  {d1} {grade:9s}: {len(batch):3d} obs (total en iNat: {data['total_results']})")
    df = pd.DataFrame(rows).drop_duplicates("id")
    return df


def top_species(n: int) -> pd.DataFrame:
    data = _get("observations/species_counts", {
        "place_id": config.PLACE_ID, "quality_grade": "research", "d1": config.DATE_FROM,
        "d2": config.DATE_TO, "photos": "true", "per_page": n,
    })
    out = []
    for r in data["results"]:
        t = r["taxon"]
        out.append({"taxon_id": t["id"], "taxon_name": t["name"],
                    "common_name": t.get("preferred_common_name") or t["name"],
                    "iconic_taxon": t.get("iconic_taxon_name"), "n_research": r["count"]})
    return pd.DataFrame(out)


def species_observations(taxon_id: int, n: int) -> list[dict]:
    data = _get("observations", {
        "place_id": config.PLACE_ID, "taxon_id": taxon_id, "quality_grade": "research",
        "photos": "true", "d1": config.DATE_FROM, "d2": config.DATE_TO,
        "per_page": min(200, n), "order_by": "random",
    })
    obs = []
    for o in data["results"]:
        flat = flatten_observation(o)
        if flat["photo_license"] in CC_LICENSES and flat["photo_url"]:
            obs.append(flat)
    return obs


def _download_image(url: str, dest, max_side: int = 384) -> bool:
    if dest.exists():
        return True
    for attempt in range(3):
        try:
            r = SESSION.get(url, timeout=60)
            r.raise_for_status()
            img = Image.open(io.BytesIO(r.content)).convert("RGB")
            img.thumbnail((max_side, max_side))
            img.save(dest, "JPEG", quality=90)
            return True
        except Exception:
            time.sleep(2 * (attempt + 1))
    return False


def download_images(df: pd.DataFrame, log=print, workers: int = 8) -> pd.DataFrame:
    df = df.copy()
    df["image_path"] = [str(config.IMG_DIR / f"{i}.jpg") for i in df["id"]]
    ok = {}
    from pathlib import Path
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_image, u, Path(p)): i
                for i, u, p in zip(df["id"], df["photo_url"], df["image_path"])}
        for k, f in enumerate(as_completed(futs), 1):
            ok[futs[f]] = f.result()
            if k % 100 == 0:
                log(f"  imágenes descargadas: {k}/{len(futs)}")
    df["image_ok"] = df["id"].map(ok)
    return df[df["image_ok"]].drop(columns="image_ok")
