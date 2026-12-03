from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def build_random_forest(**kw) -> RandomForestClassifier:
    """Tạo RandomForestClassifier xử lý mất cân bằng bằng class_weight='balanced'."""
    params = {
        "n_estimators": 200,
        "max_depth": None,
        "min_samples_leaf": 1,
        "class_weight": "balanced",
        "n_jobs": -1,
        "random_state": 42,
    }
    params.update(kw)
    return RandomForestClassifier(**params)


def build_xgboost(**kw) -> XGBClassifier:
    """Tạo XGBClassifier cho phân loại đa lớp (truyền sample_weight khi fit)."""
    params = {
        "n_estimators": 200,
        "max_depth": 5,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "objective": "multi:softprob",
        "eval_metric": "mlogloss",
        "tree_method": "hist",
        "n_jobs": -1,
        "random_state": 42,
    }
    params.update(kw)
    return XGBClassifier(**params)
