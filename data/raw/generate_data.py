from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


COUNTRIES = np.array(["EG", "SA", "AE", "US", "GB", "DE"])
COUNTRY_PROBS = np.array([0.40, 0.25, 0.15, 0.08, 0.07, 0.05])

HOME_CURRENCY = {
    "EG": "EGP",
    "SA": "SAR",
    "AE": "USD",
    "US": "USD",
    "GB": "GBP",
    "DE": "EUR",
}
CURRENCIES = np.array(["EGP", "SAR", "USD", "EUR", "GBP"])
FX_RATES = {"USD": 1.0, "EUR": 0.92, "GBP": 0.79, "SAR": 3.75, "EGP": 48.5}

CATEGORIES = np.array(["groceries", "fashion", "gaming", "electronics", "travel", "crypto"])
CATEGORY_PROBS = np.array([0.30, 0.24, 0.15, 0.14, 0.11, 0.06])
CATEGORY_LOG_MEAN_USD = {
    "groceries": 3.1,
    "gaming": 3.3,
    "fashion": 4.0,
    "crypto": 4.9,
    "electronics": 5.1,
    "travel": 5.4,
}
CATEGORY_RISK = {
    "groceries": -0.5,
    "fashion": 0.0,
    "gaming": 0.6,
    "travel": 0.5,
    "electronics": 1.1,
    "crypto": 1.5,
}

# Diurnal hourly traffic distribution (low traffic from 01:00 to 05:00)
HOUR_WEIGHTS = np.array([
    0.018, 0.012, 0.009, 0.008, 0.009, 0.014,
    0.025, 0.038, 0.048, 0.055, 0.060, 0.064,
    0.066, 0.065, 0.063, 0.061, 0.062, 0.065,
    0.068, 0.065, 0.054, 0.042, 0.029, 0.020,
])
HOUR_WEIGHTS /= HOUR_WEIGHTS.sum()


def calibrate_intercept(scores: np.ndarray, target_rate: float) -> float:
    """Find logit intercept via bisection to hit target average fraud probability."""
    low, high = -20.0, 10.0
    for _ in range(45):
        mid = (low + high) / 2.0
        logits = np.clip(scores + mid, -50.0, 50.0)
        probs = 1.0 / (1.0 + np.exp(-logits))
        if probs.mean() > target_rate:
            high = mid
        else:
            low = mid
    return (low + high) / 2.0


def build_entities(rng: np.random.Generator, n_users: int, n_merchants: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    home_countries = rng.choice(COUNTRIES, size=n_users, p=COUNTRY_PROBS)
    users = pd.DataFrame({
        "user_id": [f"USR_{i:05d}" for i in range(1, n_users + 1)],
        "user_home_country": home_countries,
        "home_currency": [HOME_CURRENCY[c] for c in home_countries],
        "kyc_verified": rng.binomial(1, 0.82, size=n_users),
        "initial_age_days": rng.integers(1, 1200, size=n_users),
        "spend_z": rng.normal(0.0, 1.0, size=n_users),
        "user_risk": rng.normal(0.0, 0.7, size=n_users),
    })

    # Heavy-tailed user activity weights
    weights = rng.lognormal(0.0, 0.85, size=n_users)
    users["activity_weight"] = weights / weights.sum()

    categories = rng.choice(CATEGORIES, size=n_merchants, p=CATEGORY_PROBS)
    # 5% of merchants have elevated fraud risk (compromised/high-risk merchants)
    rogue_mask = rng.random(n_merchants) < 0.05
    merchant_risk = rng.normal(0.0, 0.4, size=n_merchants) + np.where(rogue_mask, 1.6, 0.0)

    merchants = pd.DataFrame({
        "merchant_id": [f"MER_{i:03d}" for i in range(1, n_merchants + 1)],
        "merchant_category": categories,
        "merchant_risk": merchant_risk,
    })
    return users, merchants


def generate_card_testing_bursts(
    rng: np.random.Generator,
    users: pd.DataFrame,
    merchants: pd.DataFrame,
    start_ts: pd.Timestamp,
    n_days: int,
    n_bursts: int = 260,
) -> pd.DataFrame:
    """Inject rapid small-amount bursts to create realistic velocity signals."""
    rows: list[dict] = []
    online_devices = ["web", "android", "ios"]
    burst_users = rng.integers(0, len(users), size=n_bursts)

    for u_idx in burst_users:
        u = users.iloc[u_idx]
        is_fraud_burst = rng.random() < 0.75  # 25% are legit micro-tx bursts (e.g. gaming/tolls)
        burst_len = int(rng.integers(4, 8))
        day_offset = int(rng.integers(0, n_days))
        hour = int(rng.choice(24, p=HOUR_WEIGHTS)) if not is_fraud_burst else int(rng.integers(0, 6))
        base_time = start_ts + pd.Timedelta(days=day_offset, hours=hour, minutes=int(rng.integers(0, 60)))

        m_idx = int(rng.integers(0, len(merchants)))
        m = merchants.iloc[m_idx]
        device = str(rng.choice(online_devices, p=[0.55, 0.25, 0.20]))
        use_vpn = int(is_fraud_burst and rng.random() < 0.65)
        is_intl = int(is_fraud_burst and rng.random() < 0.70)
        currency = str(rng.choice(CURRENCIES)) if is_intl else str(u["home_currency"])
        ip_country = str(rng.choice(COUNTRIES[COUNTRIES != u["user_home_country"]])) if (is_intl or use_vpn) else str(u["user_home_country"])

        elapsed_sec = 0
        for step in range(burst_len):
            elapsed_sec += int(rng.integers(25, 210))
            tx_time = base_time + pd.Timedelta(seconds=elapsed_sec)
            amount_usd = float(rng.uniform(1.0, 6.5))
            amount = round(amount_usd * FX_RATES[currency], 2)

            rows.append({
                "timestamp": tx_time,
                "user_id": u["user_id"],
                "merchant_id": m["merchant_id"],
                "amount": amount,
                "currency": currency,
                "merchant_category": m["merchant_category"],
                "payment_method": "credit_card" if rng.random() < 0.75 else "debit_card",
                "entry_mode": "online_no_3ds" if (is_fraud_burst and rng.random() < 0.85) else "online_3ds",
                "account_age_days": int(u["initial_age_days"] + day_offset),
                "user_home_country": u["user_home_country"],
                "kyc_verified": int(u["kyc_verified"]),
                "device_type": device,
                "is_new_device": int(is_fraud_burst and rng.random() < 0.80),
                "ip_country": ip_country,
                "is_vpn_or_proxy": use_vpn,
                "distance_from_home_km": round(float(rng.lognormal(7.0, 0.7) if is_intl else rng.exponential(12.0)), 2),
                "failed_attempts_1h": int(min(step + rng.poisson(1.0 if is_fraud_burst else 0.1), 12)),
                "is_international": is_intl,
                "is_fraud": int(is_fraud_burst and (rng.random() < 0.92)),
            })

    return pd.DataFrame(rows)


def generate_payflow_dataset(
    n_rows: int = 150_000,
    n_users: int = 10_000,
    n_merchants: int = 500,
    n_days: int = 180,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    start_ts = pd.Timestamp("2026-05-01 00:00:00")

    users, merchants = build_entities(rng, n_users=n_users, n_merchants=n_merchants)
    burst_df = generate_card_testing_bursts(rng, users, merchants, start_ts=start_ts, n_days=n_days)
    n_base = n_rows - len(burst_df)

    # Sample users & merchants
    u_idx = rng.choice(n_users, size=n_base, p=users["activity_weight"].to_numpy())
    m_idx = rng.integers(0, n_merchants, size=n_base)

    # Sample realistic timestamps over 180 days
    day_offsets = rng.integers(0, n_days, size=n_base)
    hours = rng.choice(24, size=n_base, p=HOUR_WEIGHTS)
    minutes_secs = rng.integers(0, 3600, size=n_base)
    timestamps = start_ts + pd.to_timedelta(day_offsets * 86400 + hours * 3600 + minutes_secs, unit="s")

    # Channel & payment mechanics (structurally consistent)
    device_type = rng.choice(["ios", "android", "web", "pos"], size=n_base, p=[0.35, 0.35, 0.20, 0.10])
    is_pos = device_type == "pos"

    entry_mode = np.where(
        is_pos,
        rng.choice(["chip", "contactless"], size=n_base, p=[0.45, 0.55]),
        rng.choice(["online_3ds", "online_no_3ds"], size=n_base, p=[0.74, 0.26]),
    )
    payment_method = np.where(
        is_pos,
        rng.choice(["credit_card", "debit_card", "wallet"], size=n_base, p=[0.45, 0.45, 0.10]),
        rng.choice(["credit_card", "debit_card", "wallet", "bnpl"], size=n_base, p=[0.42, 0.30, 0.18, 0.10]),
    )

    user_home_country = users["user_home_country"].to_numpy()[u_idx]
    home_currency = users["home_currency"].to_numpy()[u_idx]
    kyc_verified = users["kyc_verified"].to_numpy()[u_idx]
    account_age_days = users["initial_age_days"].to_numpy()[u_idx] + day_offsets
    user_spend_z = users["spend_z"].to_numpy()[u_idx]
    user_risk = users["user_risk"].to_numpy()[u_idx]

    merchant_category = merchants["merchant_category"].to_numpy()[m_idx]
    merchant_risk = merchants["merchant_risk"].to_numpy()[m_idx]

    # International flag, currency, and FX-converted amounts
    is_international = (rng.random(n_base) < 0.14).astype(int)
    foreign_currency = rng.choice(CURRENCIES, size=n_base)
    currency = np.where(is_international == 1, foreign_currency, home_currency)

    cat_log_mean = np.vectorize(CATEGORY_LOG_MEAN_USD.get)(merchant_category)
    amount_usd = np.clip(
        np.exp(cat_log_mean + rng.normal(0.0, 0.78, size=n_base) + 0.30 * user_spend_z),
        1.0,
        15_000.0,
    )
    fx_mult = np.vectorize(FX_RATES.get)(currency)
    amount = np.round(amount_usd * fx_mult, 2)

    # Device, network, and geo signals
    is_new_device = np.where(is_pos, 0, rng.binomial(1, 0.08, size=n_base))
    is_vpn_or_proxy = np.where(is_pos, 0, rng.binomial(1, 0.04, size=n_base))

    random_foreign_country = rng.choice(COUNTRIES, size=n_base)
    mismatch_mask = (is_international == 1) | (is_vpn_or_proxy == 1)
    ip_country = np.where(mismatch_mask, random_foreign_country, user_home_country).astype(object)
    ip_country[is_pos] = np.nan

    distance_from_home_km = np.round(
        np.where(
            is_international == 1,
            rng.lognormal(7.0, 0.8, size=n_base),
            rng.exponential(15.0, size=n_base),
        ),
        2,
    )

    fail_lambda = 0.12 + 0.55 * is_new_device + 0.75 * is_vpn_or_proxy
    failed_attempts_1h = np.minimum(rng.poisson(fail_lambda), 12)

    # Underlying fraud score (base + ATO interaction + Month-6 concept drift)
    cat_risk_val = np.vectorize(CATEGORY_RISK.get)(merchant_category)
    is_night = ((hours >= 1) & (hours <= 5)).astype(float)
    ato_interaction = (
        (is_new_device == 1)
        & (is_vpn_or_proxy == 1)
        & (amount_usd > 250.0)
    ).astype(float)

    base_score = (
        0.55 * np.log1p(amount_usd)
        - 0.0014 * account_age_days
        + 0.70 * failed_attempts_1h
        + 1.35 * is_new_device
        + 1.55 * is_vpn_or_proxy
        + 1.10 * (entry_mode == "online_no_3ds")
        + 0.90 * is_international
        + 0.65 * (kyc_verified == 0)
        + 0.55 * is_night
        + 0.25 * np.log1p(distance_from_home_km)
        + cat_risk_val
        + 0.70 * user_risk
        + 0.80 * merchant_risk
        + 1.80 * ato_interaction
        + rng.normal(0.0, 0.85, size=n_base)
    )

    # Month 6 (days 150-179): fraudsters shift toward mobile wallets & reduce web attacks
    month6_mask = day_offsets >= 150
    drift_shift = np.where(
        month6_mask,
        1.45 * (payment_method == "wallet")
        + 0.85 * np.isin(device_type, ["ios", "android"])
        - 0.55 * (device_type == "web"),
        0.0,
    )
    total_score = base_score + drift_shift

    # Calibrate intercepts so Months 1-5 (~1.3% base) and Month 6 (~1.6% base) stay realistic
    intercept_m1_5 = calibrate_intercept(total_score[~month6_mask], target_rate=0.013)
    intercept_m6 = calibrate_intercept(total_score[month6_mask], target_rate=0.016)
    intercepts = np.where(month6_mask, intercept_m6, intercept_m1_5)

    fraud_prob = 1.0 / (1.0 + np.exp(-np.clip(total_score + intercepts, -50.0, 50.0)))
    is_fraud = (rng.random(n_base) < fraud_prob).astype(int)

    base_df = pd.DataFrame({
        "timestamp": timestamps,
        "user_id": users["user_id"].to_numpy()[u_idx],
        "merchant_id": merchants["merchant_id"].to_numpy()[m_idx],
        "amount": amount,
        "currency": currency,
        "merchant_category": merchant_category,
        "payment_method": payment_method,
        "entry_mode": entry_mode,
        "account_age_days": account_age_days,
        "user_home_country": user_home_country,
        "kyc_verified": kyc_verified,
        "device_type": device_type,
        "is_new_device": is_new_device,
        "ip_country": ip_country,
        "is_vpn_or_proxy": is_vpn_or_proxy,
        "distance_from_home_km": distance_from_home_km,
        "failed_attempts_1h": failed_attempts_1h,
        "is_international": is_international,
        "is_fraud": is_fraud,
    })

    # Combine, sort chronologically, and assign sequential transaction IDs
    df = pd.concat([base_df, burst_df], ignore_index=True)
    df = df.sort_values("timestamp").reset_index(drop=True)
    df.insert(0, "transaction_id", [f"TX_{i:06d}" for i in range(1, len(df) + 1)])

    # Inject realistic production missingness
    df.loc[rng.random(len(df)) < 0.06, "distance_from_home_km"] = np.nan
    df.loc[(df["device_type"] != "pos") & (rng.random(len(df)) < 0.02), "ip_country"] = np.nan
    df.loc[rng.random(len(df)) < 0.015, "device_type"] = np.nan
    df.loc[rng.random(len(df)) < 0.01, "account_age_days"] = np.nan

    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate PayFlow synthetic fraud detection dataset.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw/payflow_transactions.csv"),
        help="Output path (.csv or .parquet).",
    )
    parser.add_argument("--rows", type=int, default=150_000, help="Total number of transactions.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    args = parser.parse_args()

    df = generate_payflow_dataset(n_rows=args.rows, seed=args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    if args.output.suffix == ".parquet":
        df.to_parquet(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)

    # Verification summary
    m6_cutoff = df["timestamp"].min() + pd.Timedelta(days=150)
    print(f"Saved {len(df):,} rows x {df.shape[1]} cols -> {args.output}")
    print(f"Date range        : {df['timestamp'].min()} -> {df['timestamp'].max()}")
    print(f"Overall fraud rate: {df['is_fraud'].mean():.2%} ({df['is_fraud'].sum():,} cases)")
    print(f"Months 1-5 fraud  : {df.loc[df['timestamp'] < m6_cutoff, 'is_fraud'].mean():.2%}")
    print(f"Month 6 fraud     : {df.loc[df['timestamp'] >= m6_cutoff, 'is_fraud'].mean():.2%}")
    print("\nMissing values:")
    print(df.isna().sum()[lambda s: s > 0])


if __name__ == "__main__":
    main()