"""Danh mục mô hình học sâu: hàm tạo và biểu diễn đầu vào."""
from .cnn1d import CNN1D
from .deepnoc import DeepNoC
from .mlp import MLP
from .peakset_net import DeepSetsNet
from .rnn import SeqRNN
from .tawseem import Tawseem

DL_MODELS = {
    "mlp": MLP, "cnn1d": CNN1D, "rnn": SeqRNN,
    "deepsets": DeepSetsNet, "tawseem": Tawseem, "deepnoc": DeepNoC,
}
REP_OF_MODEL = {
    "mlp": "A", "cnn1d": "B", "rnn": "B",
    "deepsets": "C", "tawseem": "C_ident", "deepnoc": "C_ident",
}
# Phép thử bỏ hoặc thêm một thành phần: (biểu diễn đầu vào, tham số thêm cho mô hình)
DL_VARIANTS = {
    "deepsets_allele": ("C_allele", {}),              # thêm nhãn allele
    "deepsets_noheight": ("C_noheight", {}),          # chỉ còn số đỉnh và cờ stutter
    "deepsets_mean": ("C", {"counting": False}),      # gộp trung bình, không đếm đỉnh
    "deepnoc_noaux": ("C_ident", {"aux": False}),     # deepNoC bỏ các đầu ra phụ
}


def representation(name: str) -> str:
    return DL_VARIANTS[name][0] if name in DL_VARIANTS else REP_OF_MODEL[name]


def build_model(name: str, **kwargs):
    return DL_MODELS[name](**kwargs)


def build_for_inputs(name: str, inputs: tuple, n_classes: int, cfg: dict):
    """Suy ra kích thước đầu vào từ dữ liệu rồi dựng mô hình theo cấu hình."""
    extra = {}
    if name in DL_VARIANTS:
        name, extra = name.split("_")[0], DL_VARIANTS[name][1]
    kw = dict(cfg.get("models", {}).get(name) or {}, **extra)
    x = inputs[0]
    if name in ("mlp",):
        return build_model(name, in_dim=x.shape[1], n_classes=n_classes, **kw)
    if name == "cnn1d":
        ch = x.shape[1] if kw.get("scan_axis", "allele") == "allele" else x.shape[2]
        return build_model(name, in_channels=ch, n_classes=n_classes, **kw)
    if name == "rnn":
        return build_model(name, in_dim=x.shape[2], n_classes=n_classes, **kw)
    return build_model(name, n_feat=x.shape[3], n_loci=x.shape[1], n_classes=n_classes, **kw)
