import numpy as np
import pytest
import torch

from noc.models.classical import CLASSICAL, RuleClassifier, count_columns
from noc.models.registry import DL_VARIANTS, REP_OF_MODEL, build_for_inputs, representation
from noc.train import fit_balanced, predict_logits_tensors

TCFG = {"batch_size": 32, "samples_per_epoch": 320, "epochs": 40, "lr": 3e-3, "weight_decay": 1e-4, "early_stopping_patience": 40}


def _inputs(rep, n=12):
    A, B = torch.randn(n, 20), torch.rand(n, 21, 98)
    C, mask = torch.randn(n, 21, 16, 7), torch.rand(n, 21, 16) > 0.5
    return {"A": (A,), "B": (B,), "C": (C, mask), "C_allele": (torch.cat([C, C[..., :1]], -1), mask), "C_ident": (torch.cat([C, C[..., :2].abs()], -1), mask)}[rep]


@pytest.mark.parametrize("name", list(REP_OF_MODEL))
def test_forward_shape_and_gradients(name):
    x = _inputs(REP_OF_MODEL[name])
    model = build_for_inputs(name, x, 5, {"models": {}})
    out = model(*x)
    assert out.shape == (12, 5)
    out.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("name", ["deepsets", "deepsets_allele", "deepsets_mean"])
def test_peakset_models_ignore_peak_order_and_padding(name):
    x = _inputs(representation(name))
    model = build_for_inputs(name, x, 5, {"models": {}}).eval()
    perm = torch.randperm(16)
    C = torch.where(x[1][..., None], x[0], torch.full_like(x[0], 9.0))  # giá trị rác ở ô đệm
    assert torch.allclose(model(*x), model(C[:, :, perm], x[1][:, :, perm], *x[2:]), atol=1e-4)
    empty = model(x[0], torch.zeros_like(x[1]), *x[2:])
    assert torch.isfinite(empty).all()


def test_fit_balanced_learns_peak_counting():
    torch.manual_seed(0)
    y = torch.arange(400) % 5
    mask = torch.arange(16)[None, None] < (2 * (y + 1))[:, None, None]
    mask = mask.expand(400, 21, 16)
    x = (torch.randn(400, 21, 16, 7) * mask[..., None], mask)
    model = build_for_inputs("deepsets", x, 5, {"models": {}})
    fit_balanced(model, tuple(t[:300] for t in x), y[:300], tuple(t[300:] for t in x), y[300:], TCFG)
    pred = predict_logits_tensors(model, tuple(t[300:] for t in x)).argmax(1)
    assert (pred == y[300:].numpy()).mean() > 0.9


def test_variant_without_counting_cannot_see_peak_number():
    x, mask = torch.ones(2, 21, 16, 7), torch.zeros(2, 21, 16, dtype=torch.bool)
    mask[0, :, :2] = mask[1, :, :6] = True  # các đỉnh giống hệt nhau, chỉ khác số lượng
    for name, differs in (("deepsets", True), ("deepsets_mean", False)):
        out = build_for_inputs(name, (x, mask), 5, {"models": {}}).eval()(x, mask)
        assert (not torch.allclose(out[0], out[1], atol=1e-6)) == differs
    assert set(DL_VARIANTS) == {"deepsets_allele", "deepsets_noheight", "deepsets_mean", "deepnoc_noaux"}


def test_rule_classifier_and_classical_registry():
    assert RuleClassifier().fit(None, None).predict(np.array([[0], [1], [3], [9]])).tolist() == [0, 0, 2, 4]
    assert RuleClassifier(constant=0).predict(np.array([[5]])).tolist() == [0]
    rng = np.random.default_rng(0)
    y = np.repeat(np.arange(5), 30)
    X = rng.normal(size=(150, 6)) + y[:, None]
    for name, (make, cols, grid) in CLASSICAL.items():
        p = make(0, **grid[0]).fit(X[:, :1] if cols else X, y).predict_proba(X[:, :1] if cols else X)
        assert p.shape == (150, 5) and np.allclose(p.sum(1), 1, atol=1e-5), name


def test_count_columns_exclude_heights():
    cols = ["n_alleles_TH01", "mac", "mac_raw", "tac", "phr_mean", "log_total_rfu", "n_loci_ge3", "n_stutter"]
    assert count_columns(cols) == ["n_alleles_TH01", "mac", "tac", "n_loci_ge3"]


def test_deepnoc_learns_from_auxiliary_labels_and_tawseem_averages_loci():
    x, mask, y = torch.randn(6, 21, 16, 9), torch.rand(6, 21, 16) > 0.5, torch.tensor([0, 1, 2, 3, 4, 0])
    aux = (torch.randint(0, 5, (6, 21, 16)), torch.full((6, 5), 0.2))
    net = build_for_inputs("deepnoc", (x, mask), 5, {"models": {}})
    net.training_loss((x, mask), y, aux).backward()
    assert net.peak_copies.weight.grad.abs().sum() > 0 and net.locus_prop.weight.grad.abs().sum() > 0
    taw = build_for_inputs("tawseem", (x, mask), 5, {"models": {}}).eval()
    rows = torch.log_softmax(taw.locus_logits(x, mask), -1)
    assert rows.shape == (6, 21, 5) and torch.allclose(taw(x, mask), rows.mean(1))
    assert sum(isinstance(m, torch.nn.Dropout) for m in taw.net) == 7 and sum(isinstance(m, torch.nn.Linear) for m in taw.net) == 16
