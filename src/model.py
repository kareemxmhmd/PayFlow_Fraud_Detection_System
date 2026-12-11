from lightgbm import LGBMClassifier


def build_model() -> LGBMClassifier:
    return LGBMClassifier(
        n_estimators=970,
        learning_rate=0.0153,
        max_depth=7,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.73,
        min_child_samples=72,
        num_leaves=49,
        reg_alpha=0.007,
        reg_lambda=0.005,
        scale_pos_weight=1,
        random_seed=42,
        n_jobs=-1,
        verbose=-1,
    )
