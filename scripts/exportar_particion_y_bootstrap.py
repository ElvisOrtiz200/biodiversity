"""Exporta partición train/test y IC bootstrap de Kappa/MCC (sin reentrenar)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, matthews_corrcoef
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder

import config


def species_level(s: pd.Series) -> pd.Series:
    return s.str.split().str[:2].str.join(" ")


def main():
    df = pd.read_parquet(config.RAW_DIR / "observaciones_imagenes.parquet").reset_index(drop=True)
    df = df[df["latitude"].notna()].reset_index(drop=True)
    df["taxon_name"] = species_level(df["taxon_name"])
    y = LabelEncoder().fit_transform(df["taxon_name"])
    g = df["user_id"].astype(int).values
    tr, te = next(StratifiedGroupKFold(5, shuffle=True, random_state=42).split(df, y, g))

    part = df[["id", "user_id", "user_login", "taxon_name"]].copy()
    split = np.array(["train"] * len(df), dtype=object)
    split[te] = "test"
    part["split"] = split
    out_part = config.ARTIFACTS_DIR / "particion_especies_train_test.csv"
    part.to_csv(out_part, index=False, encoding="utf-8-sig")

    train_u = set(part.loc[part["split"] == "train", "user_id"])
    test_u = set(part.loc[part["split"] == "test", "user_id"])
    overlap = train_u & test_u

    pred = pd.read_parquet(config.ARTIFACTS_DIR / "especies_test_pred.parquet")
    yt = pred["taxon_name"].to_numpy()
    yp = pred["pred"].to_numpy()
    rng = np.random.default_rng(42)
    kappas, mccs = [], []
    n = len(yt)
    for _ in range(config.N_BOOT):
        idx = rng.integers(0, n, n)
        kappas.append(cohen_kappa_score(yt[idx], yp[idx]))
        mccs.append(matthews_corrcoef(yt[idx], yp[idx]))

    boot = {
        "n": int(n),
        "n_boot": int(config.N_BOOT),
        "seed": int(config.SEED),
        "kappa": float(cohen_kappa_score(yt, yp)),
        "kappa_ci_low": float(np.quantile(kappas, 0.025)),
        "kappa_ci_high": float(np.quantile(kappas, 0.975)),
        "mcc": float(matthews_corrcoef(yt, yp)),
        "mcc_ci_low": float(np.quantile(mccs, 0.025)),
        "mcc_ci_high": float(np.quantile(mccs, 0.975)),
        "fuga": {
            "n_train": int((part["split"] == "train").sum()),
            "n_test": int((part["split"] == "test").sum()),
            "n_users_train": len(train_u),
            "n_users_test": len(test_u),
            "usuarios_solapados": len(overlap),
        },
        "particion_csv": str(out_part),
    }
    out_boot = config.ARTIFACTS_DIR / "kappa_mcc_bootstrap.json"
    out_boot.write_text(json.dumps(boot, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(boot, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
