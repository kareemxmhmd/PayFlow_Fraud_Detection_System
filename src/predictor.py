import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

from src.config import ARTIFACTS_DIR, FEATURE_COLS
from src.inference import format_transaction


@dataclass
class Prediction:
    fraud_probability: float
    is_fraud: bool
    threshold: float
    model_version: str


class FraudPredictor:
    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR):
        self.artifacts_dir = Path(artifacts_dir)
        self.pipeline = joblib.load(self.artifacts_dir / "model.joblib")
        metrics_path = self.artifacts_dir / "metrics.json"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else {}
        self.threshold = float(metrics.get("best_threshold", 0.5))
        self.model_version = str(metrics.get("model", "unknown"))
        self.feature_cols = list(metrics.get("feature_cols", FEATURE_COLS))

    def predict(self, payload: dict[str, Any]) -> Prediction:
        features = format_transaction(payload)
        X = pd.DataFrame([features], columns=self.feature_cols)
        prob = float(self.pipeline.predict_proba(X)[:, 1][0])
        return Prediction(
            fraud_probability=prob,
            is_fraud=prob >= self.threshold,
            threshold=self.threshold,
            model_version=self.model_version,
        )
