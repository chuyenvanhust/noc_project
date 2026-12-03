import numpy as np
import pandas as pd


def error_by_factor(meta: pd.DataFrame, y_true, y_pred, factor: str) -> pd.DataFrame:
    """Tính accuracy và error_rate theo từng nhóm của 'factor'.

    Tự động gộp bin cho 'template_ng' (nồng độ DNA ng).
    """
    if factor not in meta.columns:
        raise KeyError(f"Không tìm thấy cột '{factor}' trong meta")

    df = pd.DataFrame(
        {
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
            "raw_factor": meta[factor].values,
        }
    )
    df["correct"] = (df["y_true"] == df["y_pred"]).astype(float)

    if factor == "template_ng" and pd.api.types.is_numeric_dtype(df["raw_factor"]):
        bins = [-np.inf, 0.05, 0.125, 0.25, 0.5, np.inf]
        labels = ["<=0.05", "0.05-0.125", "0.125-0.25", "0.25-0.5", ">0.5"]
        df["group"] = pd.cut(df["raw_factor"], bins=bins, labels=labels).astype(str)
    else:
        df["group"] = df["raw_factor"].astype(str)

    out = (
        df.groupby("group", sort=True, observed=True)
        .agg(n_samples=("correct", "size"), accuracy=("correct", "mean"))
        .reset_index()
    )
    out["error_rate"] = 1.0 - out["accuracy"]
    return out[["group", "n_samples", "accuracy", "error_rate"]]


def confusion_focus(y_true, y_pred, a: int = 3, b: int = 4) -> dict:
    """Thống kê nhầm lẫn riêng giữa NoC=a và NoC=b."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    a_as_a = int(((yt == a) & (yp == a)).sum())
    a_as_b = int(((yt == a) & (yp == b)).sum())
    b_as_a = int(((yt == b) & (yp == a)).sum())
    b_as_b = int(((yt == b) & (yp == b)).sum())
    a_total = int((yt == a).sum())
    b_total = int((yt == b).sum())
    pair_total = a_as_a + a_as_b + b_as_a + b_as_b
    return {
        "class_a": int(a),
        "class_b": int(b),
        "a_total": a_total,
        "b_total": b_total,
        "a_as_a": a_as_a,
        "a_as_b": a_as_b,
        "b_as_a": b_as_a,
        "b_as_b": b_as_b,
        "pair_accuracy": float((a_as_a + b_as_b) / pair_total) if pair_total > 0 else float("nan"),
        "confusion_rate": float((a_as_b + b_as_a) / pair_total) if pair_total > 0 else float("nan"),
    }
