"""Latencia bajo concurrencia local (threads) de Engine.assess. No inventa valores."""
from __future__ import annotations

import json
import platform
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import numpy as np
import pandas as pd
from PIL import Image

import config
from core.inference import Engine


def pct(xs, p):
    return float(np.percentile(xs, p))


def run_batch(engine: Engine, jobs: list[tuple], workers: int) -> list[float]:
    times = []

    def one(item):
        img, form = item
        t0 = time.perf_counter()
        engine.assess(img, form)
        return (time.perf_counter() - t0) * 1000

    t_wall0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(one, j) for j in jobs]
        for f in as_completed(futs):
            times.append(f.result())
    wall = (time.perf_counter() - t_wall0) * 1000
    return times, wall


def main():
    pred = pd.read_parquet(config.ARTIFACTS_DIR / "especies_test_pred.parquet")
    paths = pred["image_path"].dropna().tolist()
    eng = Engine()
    form0 = {
        "observed_on": "2023-07-03", "latitude": -12.0, "longitude": -77.0,
        "positional_accuracy": 15, "n_photos": 1, "photo_width": 800, "photo_height": 600,
        "user_observations_count": 10, "user_identifications_count": 5, "user_species_count": 3,
        "user_created_at": "2020-01-01T00:00:00Z", "created_at": "2023-07-04T00:00:00Z",
        "description": "", "license_code": "cc-by-nc",
    }
    # warmup
    img0 = Image.open(paths[0]).convert("RGB")
    eng.assess(img0, form0)

    n_jobs = 16
    jobs = []
    for i in range(n_jobs):
        img = Image.open(paths[i % len(paths)]).convert("RGB")
        form = dict(form0)
        form["photo_width"], form["photo_height"] = img.size
        jobs.append((img, form))

    results = []
    for workers in (1, 2, 4, 8):
        times, wall = run_batch(eng, jobs, workers)
        thr = n_jobs / (wall / 1000.0)
        results.append({
            "workers": workers,
            "n_jobs": n_jobs,
            "wall_ms": wall,
            "throughput_jobs_per_s": thr,
            "latencia_ms": {
                "p50": pct(times, 50),
                "p90": pct(times, 90),
                "p95": pct(times, 95),
                "media": float(np.mean(times)),
                "max": float(np.max(times)),
            },
        })
        print(workers, results[-1]["latencia_ms"]["p50"], results[-1]["throughput_jobs_per_s"])

    out = {
        "fecha": datetime.now().isoformat(timespec="seconds"),
        "sistema": platform.platform(),
        "python": platform.python_version(),
        "dispositivo": "CPU",
        "operacion": "Engine.assess concurrente (ThreadPoolExecutor)",
        "resultados": results,
        "limites": (
            "Prueba local de concurrencia de inferencia en un proceso. "
            "No mide escrituras SQLite concurrentes ni escalabilidad multi-nodo."
        ),
    }
    path = config.ARTIFACTS_DIR / "latencia_concurrencia.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
