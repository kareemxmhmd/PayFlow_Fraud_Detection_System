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


def _build_num_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )


def _build_log_num_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("log", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
            ("scaler", StandardScaler()),
        ]
    )


def _build_cat_pipeline() -> Pipeline:
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("num", _build_num_pipeline(), NUMERIC_COLS),
            ("log_num", _build_log_num_pipeline(), LOG_NUMERIC_COLS),
            ("cat", _build_cat_pipeline(), CATEGORICAL_COLS),
            ("bin", SimpleImputer(strategy="constant", fill_value=0), BINARY_COLS),
        ],
        remainder="drop",
    )
