"""Mide latencia real de inferencia del motor (CPU local). No inventa valores."""
from __future__ import annotations

import json
import platform
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

import config
from core.inference import Engine


def pct(xs, p):
    return float(np.percentile(xs, p))


def main(n_warmup: int = 2, n_runs: int = 20):
    pred = pd.read_parquet(config.ARTIFACTS_DIR / "especies_test_pred.parquet")
    paths = pred["image_path"].dropna().tolist()
    if not paths:
        raise SystemExit("sin imágenes de prueba")

    eng = Engine()
    # warmup
    img0 = Image.open(paths[0]).convert("RGB")
    form0 = {
        "observed_on": "2023-07-03",
        "latitude": -12.0,
        "longitude": -77.0,
        "positional_accuracy": 15,
        "n_photos": 1,
        "photo_width": img0.size[0],
        "photo_height": img0.size[1],
        "user_observations_count": 10,
        "user_identifications_count": 5,
        "user_species_count": 3,
        "user_created_at": "2020-01-01T00:00:00Z",
        "created_at": "2023-07-04T00:00:00Z",
        "description": "",
        "license_code": "cc-by-nc",
    }
    for _ in range(n_warmup):
        eng.assess(img0, form0)

    times_ms = []
    for i in range(n_runs):
        path = paths[i % len(paths)]
        img = Image.open(path).convert("RGB")
        form = dict(form0)
        form["photo_width"], form["photo_height"] = img.size
        t0 = time.perf_counter()
        eng.assess(img, form)
        times_ms.append((time.perf_counter() - t0) * 1000)

    out = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "sistema": platform.platform(),
        "procesador": platform.processor(),
        "python": platform.python_version(),
        "dispositivo": "CPU",
        "n_warmup": n_warmup,
        "n_runs": n_runs,
        "operacion": "Engine.assess (clasificación + calidad + geo + alertas)",
        "latencia_ms": {
            "min": float(np.min(times_ms)),
            "p50": pct(times_ms, 50),
            "p90": pct(times_ms, 90),
            "p95": pct(times_ms, 95),
            "max": float(np.max(times_ms)),
            "media": float(np.mean(times_ms)),
        },
        "valores_ms": [round(x, 2) for x in times_ms],
        "nota": (
            "Medición local de una sola máquina, sin concurrencia. "
            "No es una prueba de carga ni de escalabilidad."
        ),
    }
    path_out = config.ARTIFACTS_DIR / "latencia_inferencia.json"
    path_out.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out["latencia_ms"], indent=2))
    print("wrote", path_out)


if __name__ == "__main__":
    main()
