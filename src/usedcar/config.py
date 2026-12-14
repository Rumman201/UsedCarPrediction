"""Central configuration (paths, constants, hyper-parameters)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
REPORTS_DIR = ROOT / "reports"

RAW_CSV = DATA_DIR / "used_cars_data.csv"
MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
MODELS_DIR = ARTIFACTS_DIR / "models"
REGISTRY_PATH = ARTIFACTS_DIR / "registry.jsonl"
METRICS_PATH = REPORTS_DIR / "metrics.json"

# Dataset was collected ~2019-2020; car_age is measured against this year.
# Override with USED_CAR_REF_YEAR for newer data.
REFERENCE_YEAR = int(os.environ.get("USED_CAR_REF_YEAR", "2020"))

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

TARGET = "price"  # INR Lakhs

REGION_MAPPING = {
    "Chennai": "South",
    "Jaipur": "North",
    "Pune": "West",
    "Mumbai": "West",
    "Kolkata": "East",
    "Delhi": "North",
    "Ahmedabad": "West",
    "Hyderabad": "South",
    "Coimbatore": "South",
    "Bangalore": "South",
    "Kochi": "South",
}

OWNER_ORDER = {
    "First": 1,
    "Second": 2,
    "Third": 3,
    "Fourth": 4,
    "Fourth & Above": 5,
}


@dataclass
class TrainConfig:
    """Training run configuration."""

    n_splits: int = CV_FOLDS
    test_size: float = TEST_SIZE
    tune: bool = True
    tune_iter: int = 20
    models: list[str] = field(default_factory=list)  # empty = all available
    random_state: int = RANDOM_STATE


def ensure_dirs() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
