"""Đọc các bảng kết quả và định dạng số kiểu Việt Nam, dùng chung cho báo cáo và slide."""
import pandas as pd

from noc.labels_vi import MAIN
from noc.utils import io


def vn(x, d: int = 3) -> str:
    return f"{x:.{d}f}".replace(".", ",").replace("-", "−")


class Results:
    MAIN_PROTOCOL = "donor"

    def __init__(self):
        cfg = io.load_config()
        tables, bench = io.resolve(cfg, "outputs") / "tables", io.ROOT / "benchmark" / "results"
        self.bench = {p: pd.read_csv(bench / f"benchmark_{p}.csv").set_index("model") for p in ("donor", "group", "random", "sets2", "sets4")}
        self.selection = pd.read_csv(tables / "selection.csv", index_col=0)["value"]
        self.factor = pd.read_csv(tables / "by_factor.csv", dtype={"level": str}).set_index(["factor", "scope", "level"])
        self.calibration = pd.read_csv(tables / "calibration.csv").set_index(["model", "stage"])
        self.selective = pd.read_csv(tables / "selective.csv").set_index("threshold")
        self.selective.index = self.selective.index.round(2)
        self.by_set = pd.read_csv(tables / "by_genotype_set.csv")

    def v(self, model: str, col: str = "balanced_acc", protocol: str = MAIN_PROTOCOL) -> float:
        return float(self.bench[protocol].loc[model, col])

    def b(self, model: str, col: str = "balanced_acc", protocol: str = MAIN_PROTOCOL, d: int = 3) -> str:
        return vn(self.v(model, col, protocol), d)

    def ci(self, model: str, protocol: str = MAIN_PROTOCOL) -> str:
        return f"{self.b(model, 'ci_low', protocol)}–{self.b(model, 'ci_high', protocol)}"

    def diff_ci(self, model: str, ref: str = "mac", protocol: str = MAIN_PROTOCOL) -> str:
        return f"{self.b(model, f'diff_{ref}_low', protocol)} đến {self.b(model, f'diff_{ref}_high', protocol)}"

    def claims(self) -> dict[str, bool]:
        """Những nhận định bằng lời trong báo cáo và slide; sai một điều là phải viết lại chữ trước khi sinh file."""
        v, g, r = self.v, "group", "random"
        learned = MAIN[1:]
        p = lambda m, proto="donor": v(m, "p_mac_holm", proto)
        return {
            "DeepSets cao nhất, CNN1D cuối, deepNoC áp chót (donor)": self.ranking()[0] == "deepsets" and self.ranking()[-2:] == ["deepnoc", "cnn1d"],
            "không mô hình nào hơn MAC (donor)": not any(v(m, "diff_mac_low") > 0 for m in learned),
            "chỉ CNN1D và deepNoC khác MAC (donor)": [m for m in learned if p(m) < 0.05] == ["cnn1d", "deepnoc"],
            "LDA, RF, TAWSEEM không khác DeepSets (donor)": all(v(m, "p_deepsets_holm") >= 0.05 for m in ("lda", "rf", "tawseem")),
            "DeepSets hơn MAC ở NoC 1 và 5, kém ở 2-4": [v("deepsets", f"recall_{k}") > v("mac", f"recall_{k}") for k in range(1, 6)] == [True, False, False, False, True],
            "chia ngẫu nhiên: CNN1D nhất, deepNoC nhì": self.ranking(r)[:2] == ["cnn1d", "deepnoc"],
            "mọi mô hình học đều giảm khi gặp người mới": all(v(m, protocol=r) > v(m) for m in learned),
            "theo bộ người: hơn MAC nhưng p Holm >= 0,05": v("deepsets", "diff_mac_low", g) > 0 and p("deepsets", g) >= 0.05,
            "không biến thể nào khác DeepSets": all(v(m, "diff_deepsets_low", g) < 0 < v(m, "diff_deepsets_high", g) for m in ("deepsets_allele", "deepsets_noheight", "deepsets_mean")),
            "DeepSets tăng theo số bộ người": v("deepsets", protocol="sets2") < v("deepsets", protocol="sets4") < v("deepsets", protocol=g),
        }

    def require_claims(self):
        wrong = [k for k, ok in self.claims().items() if not ok]
        if wrong:
            raise SystemExit("Kết quả đã đổi, phần chữ cần viết lại:\n- " + "\n- ".join(wrong))

    def ranking(self, protocol: str = MAIN_PROTOCOL) -> list[str]:
        return self.bench[protocol].loc[MAIN, "balanced_acc"].sort_values(ascending=False).index.tolist()

    def oracle(self, col: str = "oracle_mac_balanced_acc") -> str:
        return vn(float(self.selection[col]))
