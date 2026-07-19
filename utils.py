from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
IMAGE_DIR = PROJECT_ROOT / "images"

TRAIN_FILE = DATA_DIR / "fraudTrain.csv"
TEST_FILE = DATA_DIR / "fraudTest.csv"
MODEL_FILE = MODEL_DIR / "fraud_model.pkl"
PIPELINE_FILE = MODEL_DIR / "fraud_pipeline.pkl"
METRICS_FILE = MODEL_DIR / "model_metrics.json"
FEATURES_FILE = MODEL_DIR / "feature_names.json"


def ensure_directories() -> None:
    for path in (DATA_DIR, MODEL_DIR, REPORT_DIR, IMAGE_DIR):
        path.mkdir(parents=True, exist_ok=True)


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


def load_json(path: Path, default: Any | None = None) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(data: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def risk_level(probability: float) -> str:
    if probability >= 0.75:
        return "Critical"
    if probability >= 0.5:
        return "High"
    if probability >= 0.25:
        return "Medium"
    return "Low"


def confidence_score(probability: float) -> float:
    return round(max(probability, 1 - probability) * 100, 2)
