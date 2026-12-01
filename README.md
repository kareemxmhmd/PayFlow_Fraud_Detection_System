# PayFlow Fraud Detection System

## 1. The Why (Business Problem)
Detect fraudulent payment transactions in real time across heavily imbalanced transaction data (`~2.01%` fraud across `150,000` transactions), minimizing chargeback losses without blocking legitimate customers or overwhelming fraud operations with false alerts.

---

## 2. High-Level Architecture
The project is structured as a modular, leak-free ML pipeline under `src/`:

```text
data/raw/payflow_transactions.csv (150,000 rows)
   │
   ▼  src/features.py  (Chronological 120 / 30 / 30-day split + leak-free features)
   ├── Base features: amount_usd, hour_of_day, is_night, ip_country_mismatch
   └── User history:  user_tx_count_1h/24h (closed="left"), time_since_last_tx_sec,
                      amount_to_user_avg_ratio (shift(1).expanding().mean())
   │
   ▼  src/preprocess.py  (ColumnTransformer)
   └── Median Imputer + MissingIndicator | safe_log1p + StandardScaler | OneHotEncoder | Binary Imputer(0)
   │
   ▼  src/train.py  (LGBMClassifier + Val Max-F1 Threshold)
   └── artifacts/model.joblib + artifacts/metrics.json
   │
   ▼  src/predict.py  (Batch / CLI Scoring + Schema & Row-Order Guards)
   └── transaction_id, fraud_probability, is_fraud_pred, threshold
```

### Project Layout
- `src/config.py` — Project paths, temporal split settings, FX table, and feature schemas (`FEATURE_COLS`, `ENGINEERED_COLS`, `RAW_PIPELINE_COLS`).
- `src/features.py` — Stateless base features, past-only user behavioral features, and chronological splitting.
- `src/preprocess.py` — Unified scikit-learn `ColumnTransformer` with `safe_log1p`, missingness indicators, and null-safe binary imputation.
- `src/train.py` — Pipeline training, validation max-F1 threshold selection, evaluation, and artifact persistence.
- `src/predict.py` — Batch/CLI inference supporting pre-engineered or raw CSV inputs while preserving row order.
- `notebooks/payflow_baseline.ipynb` — Exploratory analysis, model comparison (`LogisticRegression`, `XGBoost`, `LightGBM`), PR-curve thresholding, and error analysis.
- `tests/test_pipeline.py` — Unit tests covering leakage prevention, split boundaries, preprocessing, and edge cases (`9` tests).

---

## 3. Key Trade-offs & Engineering Decisions
1. **Temporal Split vs. Random CV:**
   Used a strict chronological split (`120` days train / `30` days val / `30` days test) paired with strictly past-only rolling (`closed="left"`) and expanding (`shift(1)`) user features. This prevents future data leakage and reflects production drift, even though validation fraud prevalence is naturally lower (`1.58%` vs. `2.05%` train and `2.26%` test).
2. **`PR-AUC` & `scale_pos_weight=1` over Accuracy / `47.8`:**
   Accuracy is misleading at a `2%` fraud rate, so models are evaluated on `PR-AUC` and `ROC-AUC`. Removing the extreme `scale_pos_weight` (`~47.8`), capping trees at `500`, and tightening regularization (`max_depth=3`, `num_leaves=7`, `min_child_samples=80`, `reg_alpha=2.0`, `reg_lambda=15.0`) eliminated severe overfitting (`3,000` trees originally dropped `LightGBM` Val PR-AUC to `0.3941`, below `LogisticRegression`) while keeping predicted probabilities well-behaved.
3. **Unified `ColumnTransformer` + `add_indicator=True`:**
   Kept a single scikit-learn `Pipeline` with median imputation + `MissingIndicator` + `OneHotEncoder` instead of maintaining separate linear and tree preprocessors. Adding `add_indicator=True` preserves critical missingness signals (such as a user's first transaction) while keeping training and serving artifacts simple.
4. **Decision Threshold (`0.2550`, Val Max-F1):**
   Prioritizes high **Precision** (`77.32%` on test — minimizing customer friction and manual review load) at the expense of moderate **Recall** (`39.68%`). Thresholds can be retuned on validation probabilities without retraining.

---

## 4. Impact & Limitations

### Observed Results (`artifacts/metrics.json`)
| Split | Rows | Fraud Rate | PR-AUC | ROC-AUC | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Train** | 100,177 | 2.05% | 0.5594 | 0.9339 | 0.7224 | 0.4503 | 0.5548 |
| **Validation** | 24,720 | 1.58% | 0.4252 | 0.9123 | 0.6915 | 0.3333 | 0.4498 |
| **Test** | 25,103 | 2.26% | **0.5341** | **0.9258** | **0.7732** | 0.3968 | 0.5245 |

- On the held-out **Test** set (`567` frauds), the model flags `225` frauds (`TP`) with only `66` false alarms (`FP`) out of `24,536` legitimate transactions (`TN = 24,470`, `FN = 342`).
- Stable `ROC-AUC` across time (`0.9339` → `0.9123` → `0.9258`) confirms strong generalization without overfitting.

### Current Limitations
1. **Missed Frauds (`FN = 342` on Test):** Error analysis shows missed frauds often appear normal on user-level signals alone because **merchant-level risk features** (e.g., chargeback-lagged merchant fraud rate) and rolling spend sums (`user_tx_amount_sum_1h/24h`) are not yet included.
2. **Single-Row Real-Time Cold Start:** In `src/predict.py`, scoring a single raw transaction row without recent user history treats it as the user's first transaction. Real-time serving requires passing pre-engineered `FEATURE_COLS` from a feature store or appending the user's recent history window.
3. **Static FX Rates & Unweighted Threshold:** `FX_TO_USD` rates are static in `src/config.py`, and the `0.2550` threshold optimizes `F1` rather than an explicit dollar-weighted cost matrix (fraud loss vs. manual review cost).

---