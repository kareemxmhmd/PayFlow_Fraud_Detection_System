from lightgbm import LGBMClassifier

def build_model() -> LGBMClassifier:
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
        random_state=42,
        n_jobs=1,
        verbose=-1,
    )