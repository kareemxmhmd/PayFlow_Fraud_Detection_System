import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import FEATURE_COLS
from src.features import (
    add_base_features,
    add_user_features,
    build_and_split_data,
    get_split_boundaries,
)
from src.preprocess import build_preprocessor, safe_log1p


def _make_raw_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "transaction_id": "TX_1",
                "timestamp": "2026-05-01 02:00:00",
                "user_id": "USR_1",
                "merchant_id": "MER_1",
                "amount": 375.0,
                "currency": "SAR",
                "merchant_category": "electronics",
                "payment_method": "credit_card",
                "entry_mode": "online_no_3ds",
                "account_age_days": 100.0,
                "user_home_country": "SA",
                "kyc_verified": 1,
                "device_type": "ios",
                "is_new_device": 0,
                "ip_country": "US",
                "is_vpn_or_proxy": 0,
                "distance_from_home_km": 10.0,
                "failed_attempts_1h": 0,
                "is_international": 1,
                "is_fraud": 0,
            },
            {
                "transaction_id": "TX_2",
                "timestamp": "2026-05-01 02:30:00",
                "user_id": "USR_1",
                "merchant_id": "MER_1",
                "amount": 200.0,
                "currency": "USD",
                "merchant_category": "electronics",
                "payment_method": "credit_card",
                "entry_mode": "chip",
                "account_age_days": 100.0,
                "user_home_country": "SA",
                "kyc_verified": 1,
                "device_type": "pos",
                "is_new_device": 0,
                "ip_country": np.nan,
                "is_vpn_or_proxy": 0,
                "distance_from_home_km": np.nan,
                "failed_attempts_1h": 1,
                "is_international": 0,
                "is_fraud": 1,
            },
            {
                "transaction_id": "TX_3",
                "timestamp": "2026-05-01 05:00:00",
                "user_id": "USR_1",
                "merchant_id": "MER_2",
                "amount": 50.0,
                "currency": "USD",
                "merchant_category": "groceries",
                "payment_method": "debit_card",
                "entry_mode": "contactless",
                "account_age_days": 100.0,
                "user_home_country": "SA",
                "kyc_verified": 1,
                "device_type": "pos",
                "is_new_device": 0,
                "ip_country": np.nan,
                "is_vpn_or_proxy": 0,
                "distance_from_home_km": 5.0,
                "failed_attempts_1h": 0,
                "is_international": 0,
                "is_fraud": 0,
            },
        ]
    )


def test_add_base_features() -> None:
    df = add_base_features(_make_raw_transactions())
    assert df.loc[0, "amount_usd"] == 100.0
    assert df.loc[0, "hour_of_day"] == 2
    assert df.loc[0, "is_night"] == 1
    assert df.loc[0, "ip_country_mismatch"] == 1
    assert df.loc[1, "ip_country_mismatch"] == 0


def test_add_user_features_no_leakage() -> None:
    df = add_user_features(add_base_features(_make_raw_transactions()))

    assert df.loc[0, "user_tx_count_1h"] == 0
    assert df.loc[0, "user_tx_count_24h"] == 0
    assert pd.isna(df.loc[0, "time_since_last_tx_sec"])
    assert pd.isna(df.loc[0, "amount_to_user_avg_ratio"])

    assert df.loc[1, "user_tx_count_1h"] == 1
    assert df.loc[1, "user_tx_count_24h"] == 1
    assert df.loc[1, "time_since_last_tx_sec"] == 1800.0
    assert np.isclose(df.loc[1, "amount_to_user_avg_ratio"], 2.0)

    assert df.loc[2, "user_tx_count_1h"] == 0
    assert df.loc[2, "user_tx_count_24h"] == 2
    assert np.isclose(df.loc[2, "amount_to_user_avg_ratio"], 50.0 / 150.0)


def test_add_user_features_returns_chronological_order() -> None:
    shuffled = _make_raw_transactions().iloc[[2, 0, 1]].copy()
    out = add_user_features(add_base_features(shuffled))
    assert out["transaction_id"].tolist() == ["TX_1", "TX_2", "TX_3"]


def test_add_user_features_zero_prior_amount_no_inf() -> None:
    df = _make_raw_transactions().iloc[:2].copy()
    df.loc[0, "amount"] = 0.0
    out = add_user_features(add_base_features(df))
    assert pd.isna(out.loc[1, "amount_to_user_avg_ratio"])
    assert not np.isinf(out["amount_to_user_avg_ratio"].dropna()).any()


def test_get_split_boundaries() -> None:
    df = add_base_features(_make_raw_transactions())
    train_end, val_end, test_end = get_split_boundaries(df, train_days=10, val_days=5, test_days=5)
    assert train_end == pd.Timestamp("2026-05-11")
    assert val_end == pd.Timestamp("2026-05-16")
    assert test_end == pd.Timestamp("2026-05-21")


def test_build_and_split_data_boundaries() -> None:
    base = _make_raw_transactions()
    train_row = base.iloc[[0]].copy()
    val_row = base.iloc[[1]].copy()
    val_row["timestamp"] = "2026-05-03 10:00:00"
    test_row = base.iloc[[2]].copy()
    test_row["timestamp"] = "2026-05-05 10:00:00"

    df = pd.concat([test_row, train_row, val_row], ignore_index=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te = build_and_split_data(
        df, train_days=2, val_days=2, test_days=2
    )
    assert len(X_tr) == 1 and len(X_va) == 1 and len(X_te) == 1
    assert list(X_tr.columns) == FEATURE_COLS
    assert y_tr.tolist() == [0]
    assert y_va.tolist() == [1]
    assert y_te.tolist() == [0]


def test_safe_log1p_clips_negatives() -> None:
    arr = np.array([-5.0, 0.0, np.e - 1.0])
    out = safe_log1p(arr)
    assert np.allclose(out, [0.0, 0.0, 1.0])


def test_preprocessor_handles_missing_and_binary_nulls() -> None:
    df = add_user_features(add_base_features(_make_raw_transactions()))
    X = df[FEATURE_COLS].copy()
    X.loc[0, "kyc_verified"] = np.nan
    X.loc[2, "account_age_days"] = np.nan

    prep = build_preprocessor()
    Xt = prep.fit_transform(X)
    names = prep.get_feature_names_out()

    assert Xt.shape[0] == len(X)
    assert not np.isnan(Xt).any()
    assert any("missingindicator" in col for col in names)


def test_preprocessor_ignores_unseen_categories() -> None:
    df = add_user_features(add_base_features(_make_raw_transactions()))
    X_train = df[FEATURE_COLS].copy()
    X_test = X_train.iloc[[0]].copy()
    X_test["merchant_category"] = "unseen_category"

    prep = build_preprocessor()
    prep.fit(X_train)
    Xt_test = prep.transform(X_test)

    assert Xt_test.shape[0] == 1
    assert not np.isnan(Xt_test).any()
