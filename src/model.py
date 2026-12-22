from lightgbm import LGBMClassifier


def build_model() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=545,
        learning_rate=0.0128,
        max_depth=4,
        subsample=0.72,
        subsample_freq=1,
        colsample_bytree=0.63,
        min_child_samples=61,
        num_leaves=28,
        reg_alpha=0.123,
        reg_lambda=0.323,
        scale_pos_weight=1,
        random_seed=42,
        n_jobs=-1,
        verbose=-1,
    )
