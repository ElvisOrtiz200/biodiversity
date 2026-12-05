"""Variables del modelo de control de calidad.

Solo se usan datos disponibles en el momento en que el ciudadano registra la
observación. Los votos de la comunidad (`post_*`) quedan fuera porque son los
que determinan el grado de calidad.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

APPS = {None: "web", 2: "android", 3: "iphone", 333: "seek", 843: "inaturalistnext"}
ICONIC = ["Aves", "Insecta", "Plantae", "Arachnida", "Mammalia", "Reptilia", "Amphibia",
          "Mollusca", "Fungi", "Actinopterygii", "Animalia", "Chromista", "Protozoa", "Desconocido"]
LICENSES = ["cc0", "cc-by", "cc-by-nc", "cc-by-sa", "cc-by-nd", "cc-by-nc-sa", "cc-by-nc-nd", "ninguna"]

NUMERIC = ["log_pos_acc", "pos_acc_missing", "obscured", "captive", "has_time", "hour_sin",
           "hour_cos", "month_sin", "month_cos", "latitude", "longitude", "n_photos", "n_sounds",
           "log_desc_len", "n_tags", "log_megapixels", "log_delay_days", "log_user_obs",
           "log_user_ids", "log_user_species", "log_user_age_days", "owner_rank_level",
           "owner_no_id", "owner_id_vision"]
CATEGORICAL = ["app", "license", "owner_iconic"]

LABELS = {
    "log_pos_acc": "Precisión GPS (log m)", "pos_acc_missing": "Sin precisión GPS",
    "obscured": "Ubicación oculta", "captive": "Cautivo/cultivado", "has_time": "Tiene hora",
    "hour_sin": "Hora (sen)", "hour_cos": "Hora (cos)", "month_sin": "Mes (sen)",
    "month_cos": "Mes (cos)", "latitude": "Latitud", "longitude": "Longitud",
    "n_photos": "N.º de fotos", "n_sounds": "N.º de sonidos", "log_desc_len": "Long. descripción (log)",
    "n_tags": "N.º etiquetas", "log_megapixels": "Megapíxeles foto (log)",
    "log_delay_days": "Retraso en subir (log días)", "log_user_obs": "Experiencia: observaciones (log)",
    "log_user_ids": "Experiencia: identificaciones (log)", "log_user_species": "Experiencia: especies (log)",
    "log_user_age_days": "Antigüedad de la cuenta (log días)", "owner_rank_level": "Nivel taxonómico propuesto",
    "owner_no_id": "Sin identificación propia", "owner_id_vision": "Usó sugerencia de visión",
    "owner_species_level": "Propuso a nivel de especie", "app": "Aplicación usada",
    "license": "Licencia", "owner_iconic": "Grupo taxonómico propuesto",
}


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    pa = pd.to_numeric(df["positional_accuracy"], errors="coerce")
    out["log_pos_acc"] = np.log1p(pa.clip(lower=0)).fillna(np.log1p(pa.median() if pa.notna().any() else 30))
    out["pos_acc_missing"] = pa.isna().astype(int)
    out["obscured"] = (df["obscured"].fillna(False).astype(bool) |
                       df["geoprivacy"].isin(["obscured", "private"])).astype(int)
    out["captive"] = df["captive"].fillna(False).astype(int)

    t_obs = pd.to_datetime(df["time_observed_at"], errors="coerce", utc=True)
    out["has_time"] = t_obs.notna().astype(int)
    hour = t_obs.dt.tz_convert("America/Lima").dt.hour.fillna(12)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24) * out["has_time"]
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24) * out["has_time"]
    d_obs = pd.to_datetime(df["observed_on"], errors="coerce")
    month = d_obs.dt.month.fillna(6)
    out["month_sin"] = np.sin(2 * np.pi * month / 12)
    out["month_cos"] = np.cos(2 * np.pi * month / 12)
    out["latitude"] = pd.to_numeric(df["latitude"], errors="coerce").fillna(-9.19)
    out["longitude"] = pd.to_numeric(df["longitude"], errors="coerce").fillna(-75.0)

    out["n_photos"] = df["n_photos"].fillna(0).clip(upper=20)
    out["n_sounds"] = df["n_sounds"].fillna(0).clip(upper=5)
    out["log_desc_len"] = np.log1p(df["description_len"].fillna(0))
    out["n_tags"] = df["n_tags"].fillna(0).clip(upper=20)
    mp = (pd.to_numeric(df["photo_width"], errors="coerce") *
          pd.to_numeric(df["photo_height"], errors="coerce") / 1e6)
    out["log_megapixels"] = np.log1p(mp.fillna(mp.median() if mp.notna().any() else 2.0))

    created = pd.to_datetime(df["created_at"], errors="coerce", utc=True)
    d_obs_utc = d_obs.dt.tz_localize("UTC")
    delay = (created - d_obs_utc).dt.total_seconds() / 86400
    out["log_delay_days"] = np.log1p(delay.clip(lower=0).fillna(0))
    out["log_user_obs"] = np.log1p(df["user_observations_count"].fillna(0))
    out["log_user_ids"] = np.log1p(df["user_identifications_count"].fillna(0))
    out["log_user_species"] = np.log1p(df["user_species_count"].fillna(0))
    u_created = pd.to_datetime(df["user_created_at"], errors="coerce", utc=True)
    age = (created - u_created).dt.total_seconds() / 86400
    out["log_user_age_days"] = np.log1p(age.clip(lower=0).fillna(0))

    out["owner_rank_level"] = pd.to_numeric(df["owner_id_rank_level"], errors="coerce").fillna(100)
    out["owner_no_id"] = (df["owner_id_rank"] == "ninguno").astype(int)
    out["owner_id_vision"] = df["owner_id_vision"].fillna(False).astype(int)

    out["app"] = df["oauth_application_id"].map(
        lambda x: APPS.get(None if pd.isna(x) else int(x), "otra")).astype("category")
    out["license"] = df["license_code"].fillna("ninguna").where(
        df["license_code"].fillna("ninguna").isin(LICENSES), "ninguna")
    out["license"] = pd.Categorical(out["license"], categories=LICENSES)
    out["owner_iconic"] = pd.Categorical(
        df["owner_id_iconic"].where(df["owner_id_iconic"].isin(ICONIC), "Desconocido"), categories=ICONIC)
    out["app"] = pd.Categorical(out["app"].astype(str), categories=sorted(set(APPS.values()) | {"otra"}))
    return out


def target(df: pd.DataFrame) -> pd.Series:
    return (df["quality_grade"] == "research").astype(int)


def form_to_raw(f: dict) -> pd.DataFrame:
    """Convierte el formulario de la app en una fila con el esquema de iNaturalist."""
    return pd.DataFrame([{
        "positional_accuracy": f.get("positional_accuracy"),
        "obscured": f.get("obscured", False), "geoprivacy": None,
        "captive": f.get("captive", False),
        "time_observed_at": f.get("time_observed_at"), "observed_on": f.get("observed_on"),
        "created_at": f.get("created_at"),
        "latitude": f.get("latitude"), "longitude": f.get("longitude"),
        "n_photos": f.get("n_photos", 1), "n_sounds": f.get("n_sounds", 0),
        "description_len": len(f.get("description") or ""), "n_tags": f.get("n_tags", 0),
        "photo_width": f.get("photo_width"), "photo_height": f.get("photo_height"),
        "user_observations_count": f.get("user_observations_count", 0),
        "user_identifications_count": f.get("user_identifications_count", 0),
        "user_species_count": f.get("user_species_count", 0),
        "user_created_at": f.get("user_created_at"),
        "owner_id_rank_level": f.get("owner_id_rank_level"),
        "owner_id_rank": f.get("owner_id_rank", "ninguno"),
        "owner_id_vision": f.get("owner_id_vision", False),
        "oauth_application_id": None, "license_code": f.get("license_code", "cc-by-nc"),
        "owner_id_iconic": f.get("owner_id_iconic", "Desconocido"),
    }])
