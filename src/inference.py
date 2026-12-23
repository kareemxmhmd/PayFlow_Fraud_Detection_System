from datetime import datetime, timezone
from typing import Any

from src.config import FEATURE_COLS, FX_TO_USD, REQUIRED_RAW_FIELDS


def _parse_timestamp(value: Any) -> datetime:
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    else:
        raise ValueError("timestamp must be an ISO datetime string")
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc).replace(tzinfo=None)
    return dt


def format_transaction(payload: dict[str, Any]) -> dict[str, Any]:
    missing = REQUIRED_RAW_FIELDS - set(payload.keys())
    if missing:
        raise ValueError(f"Missing required fields: {sorted(missing)}")

    ts = _parse_timestamp(payload["timestamp"])
    currency = str(payload["currency"])
    if currency not in FX_TO_USD:
        raise ValueError(f"Unsupported currency: {currency}")

    amount = float(payload["amount"])
    amount_usd = round(amount / FX_TO_USD[currency], 2)
    hour_of_day = int(ts.hour)
    is_night = int(1 <= hour_of_day <= 5)

    features: dict[str, Any] = {
        "account_age_days": payload.get("account_age_days"),
        "failed_attempts_1h": payload.get("failed_attempts_1h"),
        "hour_of_day": hour_of_day,
        "amount_usd": amount_usd,
        "distance_from_home_km": payload.get("distance_from_home_km"),
        "time_since_last_tx_sec": payload.get("time_since_last_tx_sec"),
        "amount_to_user_avg_ratio": payload.get("amount_to_user_avg_ratio"),
        "kyc_verified": payload.get("kyc_verified"),
        "is_new_device": payload.get("is_new_device"),
        "is_vpn_or_proxy": payload.get("is_vpn_or_proxy"),
        "is_international": payload.get("is_international"),
        "is_night": is_night,
        "currency": currency,
        "merchant_category": payload.get("merchant_category"),
        "payment_method": payload.get("payment_method"),
        "entry_mode": payload.get("entry_mode"),
        "user_home_country": payload.get("user_home_country"),
        "device_type": payload.get("device_type"),
        "ip_country": payload.get("ip_country"),
    }

    return {col: features.get(col) for col in FEATURE_COLS}
