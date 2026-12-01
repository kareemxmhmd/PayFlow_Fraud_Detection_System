import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from src.config import ARTIFACTS_DIR, FEATURE_COLS, RANDOM_STATE, RAW_DATA_PATH
from src.features import build_and_split_data
from src.preprocess import build_preprocessor


def build_model(random_state: int = RANDOM_STATE) -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=500,
        learning_rate=0.03,
        max_depth=3,
        num_leaves=7,
        min_child_samples=80,
        subsample=0.7,
        subsample_freq=1,
        colsample_bytree=0.6,
        reg_alpha=2.0,
        reg_lambda=15.0,
        scale_pos_weight=1,
        random_state=random_state,
        n_jobs=1,
        verbose=-1,
    )


def find_best_threshold(y_true: pd.Series, probs: np.ndarray) -> float:

    prec, rec, thresholds = precision_recall_curve(y_true, probs)
    f1_scores = 2 * prec[:-1] * rec[:-1] / (prec[:-1] + rec[:-1] + 1e-12)
    best_idx = int(np.argmax(f1_scores))
    return float(thresholds[best_idx])


def evaluate_predictions(y_true: pd.Series, probs: np.ndarray, threshold: float) -> dict:
    
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    return {
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train(data_path: Path = RAW_DATA_PATH, artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    df = pd.read_csv(data_path)
    X_train, y_train, X_val, y_val, X_test, y_test = build_and_split_data(df)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", build_model()),
        ]
    )
    pipeline.fit(X_train, y_train)

    train_probs = pipeline.predict_proba(X_train)[:, 1]
    val_probs = pipeline.predict_proba(X_val)[:, 1]
    test_probs = pipeline.predict_proba(X_test)[:, 1]

    best_threshold = find_best_threshold(y_val, val_probs)

    metrics = {
        "model": "lightgbm",
        "best_threshold": round(best_threshold, 4),
        "feature_cols": FEATURE_COLS,
        "train": evaluate_predictions(y_train, train_probs, best_threshold),
        "val": evaluate_predictions(y_val, val_probs, best_threshold),
        "test": evaluate_predictions(y_test, test_probs, best_threshold),
    }

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifacts_dir / "model.joblib")
    (artifacts_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"Best threshold (val max F1): {best_threshold:.4f}")
    for split in ("train", "val", "test"):
        m = metrics[split]
        print(
            f"{split:>5} | PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} "
            f"| P: {m['precision']:.4f} | R: {m['recall']:.4f} | F1: {m['f1']:.4f}"
        )
    print(f"Saved artifacts to: {artifacts_dir}")
    return metrics


if __name__ == "__main__":
    train()
