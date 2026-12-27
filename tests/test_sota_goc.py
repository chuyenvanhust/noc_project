"""Hai SOTA dựng lại theo bài: mô phỏng, đặc trưng 89 cột, huấn luyện xếp chồng."""
import numpy as np
import pandas as pd
import torch

from noc.data.gf_grid import LOCI, shift_of, tables, to_bp
from noc.data.simulate import MAX_NOC, MAX_PEAKS, sample_profiles
from noc.features.tawseem_rows import encode
from noc.models.deepnoc_full import N_FEAT, DeepNoCFull, six_losses
from noc.models.stacked import StackedDeepNoC, StackedLinear, StackedTawseem
from noc.utils import io


def _pack(model, s):
    """Mọi ô có đỉnh, đệm bằng ô thừa."""
    on = (s["height"] > 0).flatten(1)
    q = int(on.sum(1).max())
    idx = on.float().sub(torch.arange(on.shape[1]) * 1e-5).topk(q, 1)[1]
    f = model.feat(s["bp"], s["height"]).flatten(1, 2)
    return f.gather(1, idx.unsqueeze(-1).expand(-1, -1, N_FEAT)), torch.where(on.gather(1, idx), idx, on.shape[1])


def test_bp_grid_handles_microvariants():
    th01, d22 = LOCI.index("TH01"), LOCI.index("D22S1045")
    assert to_bp([9.3, 10, 9], th01).tolist() == [39, 40, 36]
    assert to_bp([15], d22).tolist() == [45]
    t = tables()
    assert np.allclose(t["freq"].sum(1), 1)
    assert t["allele"][th01, 39] == 9.3
    assert (t["minus_2bp"].max(1) > 0).sum() == 2  # chỉ SE33 và D1S1656
    assert shift_of("back")[th01] == -4 and shift_of("back")[d22] == -3


def test_simulated_profiles_are_consistent():
    torch.manual_seed(0)
    s = sample_profiles(300, "cpu")
    on = s["height"] > 0
    assert int(s["n_dropped"].sum()) <= 3
    assert (s["height"][on] >= 50).all()
    assert (s["copies"][~on] == 0).all()
    assert (s["copies"].sum(2).sum(1) <= 2 * len(LOCI) * s["noc"]).all()
    assert torch.allclose(s["prop"].float().sum(1), torch.ones(300), atol=0.02)
    assert ((s["prop"] > 0).sum(1) <= s["noc"]).all() and int(s["noc"].max()) <= MAX_NOC


def test_features_have_the_paper_layout():
    torch.manual_seed(1)
    s = sample_profiles(20, "cpu", noc=torch.full((20,), 2))
    model = DeepNoCFull(MAX_PEAKS)
    x = model.feat(s["bp"], s["height"])
    on = s["height"] > 0
    assert x.shape == (20, len(LOCI), MAX_PEAKS, 89) and torch.isfinite(x).all()
    assert (x[~on] == 0).all() and torch.allclose(x[on][:, 26], s["height"][on].float() / 33000)
    # đỉnh có cha stutter lùi: chiều cao cha ghi ở cột 31 phải là đỉnh cách đúng một đơn vị lặp
    n, l, p = [int(v) for v in ((x[..., 30] > 0) & on).nonzero()[0]]
    parent = (s["bp"][n, l].long() == int(s["bp"][n, l, p]) - int(shift_of("back")[l])) & on[n, l]
    assert torch.isclose(x[n, l, p, 30], s["height"][n, l][parent].float().max() / 33000)


def test_stacked_deepnoc_equals_single_network_and_trains_independently():
    torch.manual_seed(2)
    s = sample_profiles(12, "cpu")
    base = DeepNoCFull(MAX_PEAKS)
    net = StackedDeepNoC(2, base, MAX_PEAKS)
    x, slot = _pack(base, s)
    out, ref = net.outputs(x.expand(2, -1, -1, -1), slot.expand(2, -1, -1)), base.outputs(s["bp"], s["height"])
    for a, b in zip(out, ref):
        assert torch.allclose(a[0], b, atol=1e-5) and torch.allclose(a[1], b, atol=1e-5)
    two = {k: s[k].float().expand(2, *s[k].shape) if s[k].is_floating_point() else s[k].long().expand(2, *s[k].shape) for k in ("allelic", "copies", "locus_prop", "prop", "noc")}
    loss = net.losses(out, two)
    assert torch.isclose(loss, 2 * six_losses(ref, s), rtol=1e-4)
    loss.backward()
    six_losses(ref, s).backward()
    assert torch.allclose(net.profile_noc[0].weight.grad[0].t(), base.profile_noc[0].weight.grad, atol=1e-6)
    net.zero_grad()
    net.outputs(x.expand(2, -1, -1, -1), slot.expand(2, -1, -1))[-1][0].sum().backward()
    assert (net.locus[0].weight.grad[1] == 0).all() and (net.locus[0].weight.grad[0] != 0).any()


def test_tawseem_matches_published_configuration():
    net = StackedTawseem(1, 72)
    layers = [m for m in net.net if isinstance(m, StackedLinear)]
    assert len(layers) == 16 and all(m.weight.shape[2] == 64 for m in layers[:-1])
    assert sum(isinstance(m, torch.nn.Dropout) for m in net.net) == 7


def test_tawseem_encoding_uses_only_training_profiles():
    rng = np.random.default_rng(0)
    v = lambda: np.where(rng.random((6, 22, 10)) < 0.3, np.nan, rng.random((6, 22, 10)) * 100)
    rows = {"allele": v(), "size": v(), "height": v(), "ol": np.zeros((6, 22, 10), bool), "dye": np.arange(22) % 5}
    a = encode(rows, np.arange(4))
    rows["height"][5] *= 1000
    b = encode(rows, np.arange(4))
    assert a.shape == (6, 22, 72) and np.allclose(a[:5], b[:5]) and a[:4].min() >= 0 and a[:4].max() <= 1


def test_published_deepnoc_split_is_disjoint_by_profile():
    d = pd.read_csv(io.ROOT / "configs" / "deepnoc_split.csv")
    assert not d["sample_id"].duplicated().any()
    assert d["role"].value_counts().to_dict() == {"test": 372, "train": 371}  # bài: tinh chỉnh trên 371 hồ sơ
