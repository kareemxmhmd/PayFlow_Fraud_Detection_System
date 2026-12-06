import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.config import (
    BINARY_COLS,
    CATEGORICAL_COLS,
    LOG_NUMERIC_COLS,
    NUMERIC_COLS,
)

def safe_log1p(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.clip(x, a_min=0, a_max=None))


def build_preprocessor() -> ColumnTransformer:
    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    log_num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("log", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )

    cat_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, NUMERIC_COLS),
            ("log_num", log_num_pipeline, LOG_NUMERIC_COLS),
            ("cat", cat_pipeline, CATEGORICAL_COLS),
            ("bin", SimpleImputer(strategy="constant", fill_value=0), BINARY_COLS),
        ],
        remainder="drop",
    )

    preprocessor.set_output(transform="pandas")
    return preprocessor