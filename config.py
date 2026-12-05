"""Configuración central del proyecto."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
IMG_DIR = DATA_DIR / "images"
MODELS_DIR = ROOT / "models"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"
DB_PATH = DATA_DIR / "plataforma.db"
UPLOADS_DIR = DATA_DIR / "uploads"

for _d in (DATA_DIR, RAW_DIR, IMG_DIR, MODELS_DIR, ARTIFACTS_DIR, REPORTS_DIR, UPLOADS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

INAT_API = "https://api.inaturalist.org/v1"
PLACE_ID = 7513  # Perú
PLACE_NAME = "Perú"
DATE_FROM = "2023-01-01"
DATE_TO = "2024-12-31"

N_SPECIES = 20
IMGS_PER_SPECIES = 80
MAX_PER_USER_SPECIES = 5

SEED = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
N_BOOT = 2000
ALPHA = 0.05

USER_AGENT = "BioObserva-UNT-academic/1.0 (proyecto academico de maestria)"
