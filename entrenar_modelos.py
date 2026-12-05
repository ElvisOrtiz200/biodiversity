"""Paso 2: entrena y evalúa los modelos con el dataset descargado.

Uso:
    python entrenar_modelos.py                 # ambos
    python entrenar_modelos.py --solo especies
    python entrenar_modelos.py --solo calidad
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")


def main(solo):
    t0 = time.time()
    if solo in (None, "calidad"):
        from core import train_quality
        print("=== Modelo de control de calidad (Research Grade) ===")
        train_quality.train()
    if solo in (None, "especies"):
        from core import train_species
        print("=== Clasificador de especies por imagen ===")
        train_species.train()
    print(f"Terminado en {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--solo", choices=["calidad", "especies"], default=None)
    main(ap.parse_args().solo)
