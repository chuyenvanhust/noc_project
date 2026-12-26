"""Baseline quy tắc và học máy cổ điển trên biểu diễn A.

Mỗi mục trong CLASSICAL gồm hàm tạo, danh sách cột (None = tất cả) và lưới siêu tham số.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

N_JOBS = 4
UNIFORM = np.full(5, 0.2)


class RuleClassifier(BaseEstimator, ClassifierMixin):
    """Đọc thẳng dự đoán từ một cột (MAC), hoặc luôn trả về một lớp khi constant khác None."""

    def __init__(self, n_classes: int = 5, constant: int | None = None):
        self.n_classes = n_classes
        self.constant = constant

    def fit(self, X, y, sample_weight=None):
        self.classes_ = np.arange(self.n_classes)
        return self

    def predict_proba(self, X):
        x = np.asarray(X)[:, 0]
        k = np.full(len(x), self.constant) if self.constant is not None else np.clip(x, 1, self.n_classes) - 1
        return np.eye(self.n_classes)[k.astype(int)]

    def predict(self, X):
        return self.predict_proba(X).argmax(1)


def _rf(seed, **kw):
    return RandomForestClassifier(300, class_weight="balanced", n_jobs=N_JOBS, random_state=seed, **kw)


def _xgb(seed, **kw):
    return XGBClassifier(
        n_estimators=250, learning_rate=0.05, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
        objective="multi:softprob", tree_method="hist", n_jobs=N_JOBS, random_state=seed, **kw,
    )


RF_GRID = [{"min_samples_leaf": m, "max_features": f} for m in (2, 8) for f in ("sqrt", 0.4)]


def count_columns(columns) -> list[str]:
    """Đặc trưng chỉ dựa trên số allele, không dùng chiều cao đỉnh."""
    keep = ("n_alleles_", "n_loci_", "mac", "tac", "max_alleles", "std_alleles")
    return [c for c in columns if c.startswith(keep) and not c.endswith("_raw")]


# Ablation của Random Forest: "A_nofilter" là biểu diễn A tính khi không lọc stutter.
ABLATIONS = {"rf_counts": ("A", count_columns), "rf_nofilter": ("A_nofilter", None)}

CLASSICAL = {
    "majority": (lambda seed: RuleClassifier(constant=0), ["mac"], [{}]),
    "mac_raw": (lambda seed: RuleClassifier(), ["mac_raw"], [{}]),
    "mac": (lambda seed: RuleClassifier(), ["mac"], [{}]),
    "tac": (lambda seed: GaussianNB(priors=UNIFORM), ["tac"], [{}]),
    "tree": (
        lambda seed, **kw: DecisionTreeClassifier(class_weight="balanced", random_state=seed, **kw), None,
        [{"max_depth": d, "min_samples_leaf": 20} for d in (3, 5, 8)],
    ),
    "logreg": (
        lambda seed, **kw: make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, **kw)),
        None, [{"C": c} for c in (0.003, 0.03, 0.3)],
    ),
    "lda": (
        lambda seed, **kw: make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", priors=UNIFORM, **kw)),
        None, [{"shrinkage": s} for s in (0.01, 0.1, 0.4)],
    ),
    "rf": (_rf, None, RF_GRID),
    "xgboost": (_xgb, None, [{"max_depth": d, "min_child_weight": w} for d in (2, 4) for w in (1, 10)]),
}
