import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import ARTIFACTS_DIR, ENGINEERED_COLS, FEATURE_COLS, RAW_PIPELINE_COLS
from src.features import add_base_features, add_user_features


def load_metadata(artifacts_dir: Path = ARTIFACTS_DIR) -> dict:
    metrics_path = Path(artifacts_dir) / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Metadata file not found at {metrics_path}. Run `python -m src.train` first."
        )
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def load_artifacts(artifacts_dir: Path = ARTIFACTS_DIR) -> tuple[Pipeline, dict]:
    artifacts_path = Path(artifacts_dir)
    model_path = artifacts_path / "model.joblib"
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Model artifact not found at {model_path}. Run `python -m src.train` first."
        )
    model = joblib.load(model_path)
    metadata = load_metadata(artifacts_path)
    return model, metadata


def _required_raw_columns(feature_cols: list[str]) -> list[str]:
    model_raw_cols = [col for col in feature_cols if col not in ENGINEERED_COLS]
    return list(dict.fromkeys(RAW_PIPELINE_COLS + model_raw_cols))


def prepare_features(
    df: pd.DataFrame,
    feature_cols: list[str] = FEATURE_COLS,
) -> pd.DataFrame:
    
    if all(col in df.columns for col in feature_cols):
        return df[feature_cols].copy()

    missing_cols = [col for col in _required_raw_columns(feature_cols) if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required columns for feature preparation: {', '.join(missing_cols)}"
        )

    if df.empty:
        return pd.DataFrame(columns=list(feature_cols))

    work = df.copy()
    work["_orig_order"] = range(len(work))
    work = add_base_features(work)
    work = add_user_features(work)
    work = work.sort_values("_orig_order").reset_index(drop=True)
    return work[feature_cols].copy()


def predict_transactions(
    df: pd.DataFrame,
    model: Pipeline | None = None,
    threshold: float | None = None,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> pd.DataFrame:
    
    if df.empty:
        result = pd.DataFrame(
            {
                "fraud_probability": pd.Series(dtype="float64"),
                "is_fraud_pred": pd.Series(dtype="int64"),
                "threshold": pd.Series(dtype="float64"),
            }
        )
        if "transaction_id" in df.columns:
            result.insert(0, "transaction_id", pd.Series(dtype=df["transaction_id"].dtype))
        return result

    feature_cols = FEATURE_COLS
    metadata: dict | None = None
    if model is None:
        model, metadata = load_artifacts(artifacts_dir)
    elif threshold is None:
        metadata = load_metadata(artifacts_dir)

    if metadata is not None:
        if threshold is None:
            threshold = float(metadata["best_threshold"])
        feature_cols = metadata.get("feature_cols", FEATURE_COLS)

    X = prepare_features(df, feature_cols=feature_cols)
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)

    result = pd.DataFrame(
        {
            "fraud_probability": probs.round(6),
            "is_fraud_pred": preds,
            "threshold": threshold,
        }
    )
    if "transaction_id" in df.columns:
        result.insert(0, "transaction_id", df["transaction_id"].to_numpy())
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Score transactions with the trained PayFlow model.")
    parser.add_argument("--input", type=Path, required=True, help="Path to input CSV file.")
    parser.add_argument("--output", type=Path, default=None, help="Optional output CSV path.")
    parser.add_argument(
        "--artifacts-dir",
        type=Path,
        default=ARTIFACTS_DIR,
        help="Directory containing model.joblib and metrics.json.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    results = predict_transactions(df, artifacts_dir=args.artifacts_dir)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(args.output, index=False)
        print(f"Saved {len(results)} predictions to {args.output}")
    else:
        print(results.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
