from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import torch

from noc.data.labels import parse_filename
from noc.data.parse_provedit import PEAK_COLUMNS, META_COLUMNS, read_one_file, parse_all
from noc.data import preprocess as P
from noc.data.dataset import NoCDataset, class_weights


def test_parse_filename_single_source():
    info = parse_filename("A02_RD14-0003-15d2U60-0.25GF-Q4.5_01.5sec.hid")
    assert info["noc"] == 1
    assert info["kit"] == "GlobalFiler"
    assert info["cycles"] == 29
    assert info["template_ng"] == pytest.approx(0.25)
    assert info["degradation"] == "UV_60"
    assert info["inhibitor"] == "none"
    assert info["mix_ratio"] == "1"
    assert info["genotype_set"] == "15"


def test_parse_filename_mixture_dnase_and_inhibitor():
    info = parse_filename("RD14-0003-31_32_35-1;2;1-M2c-I15-0.5GF-Q1.2_01.15sec.hid")
    assert info["noc"] == 3
    assert info["genotype_set"] == "31_32_35"
    assert info["mix_ratio"] == "1;2;1"
    assert info["degradation"] == "DNase_c"
    assert info["inhibitor"] == "Humic_15"
    assert info["template_ng"] == pytest.approx(0.5)
    assert info["kit"] == "GlobalFiler"


def test_parse_filename_canonical_genotype_set():
    a = parse_filename("RD14-0003-32_31-2;1-M1a-0.5IP-Q0.8_002.20sec")
    b = parse_filename("RD14-0003-31_32-1;2-M1a-0.5IP-Q0.8_002.20sec")
    assert a["genotype_set"] == b["genotype_set"] == "31_32"
    assert a["noc"] == 2
    assert a["kit"] == "IdentifilerPlus"
    assert a["degradation"] == "none"


def test_parse_filename_ggf_typo():
    info = parse_filename("F08_RD14-0003-12d3d-0.09GGF-Q1.1_06.15sec.hid")
    assert info["noc"] == 1
    assert info["kit"] == "GlobalFiler"
    assert info["template_ng"] == pytest.approx(0.09)
    assert info["degradation"] == "DNase_d"
    assert info["genotype_set"] == "12"


def test_read_one_file_wide_drops_ol_and_empty(tmp_path: Path):
    csv_path = tmp_path / "sample.csv"
    df = pd.DataFrame(
        [
            {
                "Sample File": "RD14-0003-31_32-1;1-M1a-0.5GF-Q0.8_01.5sec.hid",
                "Marker": "D3S1358",
                "Dye": "B",
                "Allele 1": "15",
                "Size 1": 115.2,
                "Height 1": 1200,
                "Allele 2": "OL",
                "Size 2": 118.0,
                "Height 2": 90,
                "Allele 3": "16",
                "Size 3": 119.4,
                "Height 3": 850,
            },
            {
                "Sample File": "RD14-0003-31_32-1;1-M1a-0.5GF-Q0.8_01.5sec.hid",
                "Marker": "vWA",
                "Dye": "B",
                "Allele 1": "17",
                "Size 1": 168.1,
                "Height 1": 600,
                "Allele 2": "",
                "Size 2": np.nan,
                "Height 2": np.nan,
                "Allele 3": np.nan,
                "Size 3": np.nan,
                "Height 3": np.nan,
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    out = read_one_file(csv_path)
    assert list(out.columns) == PEAK_COLUMNS
    assert len(out) == 3
    assert "OL" not in set(out["allele"])
    assert pd.api.types.is_numeric_dtype(out["height"])
    assert pd.api.types.is_numeric_dtype(out["size_bp"])


def test_parse_all_filters_by_kit(tmp_path: Path):
    gf_csv = tmp_path / "gf.csv"
    ip_csv = tmp_path / "ip.csv"
    pd.DataFrame(
        [
            {
                "Sample File": "RD14-0003-11_12-1;1-M1a-0.5GF-Q0.8_01.5sec.hid",
                "Marker": "D3S1358",
                "Dye": "B",
                "Allele 1": "15",
                "Size 1": 115.0,
                "Height 1": 500,
            }
        ]
    ).to_csv(gf_csv, index=False)
    pd.DataFrame(
        [
            {
                "Sample File": "RD14-0003-21_22-1;1-M1a-0.5IP-Q0.8_01.5sec.hid",
                "Marker": "D3S1358",
                "Dye": "B",
                "Allele 1": "16",
                "Size 1": 119.0,
                "Height 1": 400,
            }
        ]
    ).to_csv(ip_csv, index=False)

    peaks, meta = parse_all(tmp_path, "GlobalFiler")
    assert list(peaks.columns) == PEAK_COLUMNS
    assert list(meta.columns) == META_COLUMNS
    assert len(meta) == 1
    assert meta.iloc[0]["kit"] == "GlobalFiler"
    assert meta.iloc[0]["noc"] == 2
    assert len(peaks) == 1


def test_preprocess_functions():
    peaks = pd.DataFrame(
        {
            "sample_id": ["s1", "s1", "s1", "s2"],
            "locus": ["AMEL", "D3S1358", "D3S1358", "D3S1358"],
            "allele": ["X", "15", "16", "14"],
            "height": [500.0, 30.0, 200.0, 100.0],
            "size_bp": [100.0, 115.0, 119.0, 111.0],
            "dye": ["Y", "B", "B", "B"],
        }
    )
    p1 = P.apply_threshold(peaks, 50.0)
    assert (p1["height"] >= 50.0).all()
    assert len(p1) == 3

    p2 = P.drop_loci(p1, ["AMEL"])
    assert "AMEL" not in set(p2["locus"])
    assert len(p2) == 2

    p_log = P.normalize_height(p2, "log1p")
    assert "height" in p_log.columns and "height_norm" in p_log.columns
    assert np.allclose(p_log["height_norm"], np.log1p(p_log["height"]))
    assert np.allclose(p_log["height"], p2["height"])

    p_tot = P.normalize_height(p2, "total")
    assert np.allclose(p_tot.groupby("sample_id")["height_norm"].sum(), 1.0)

    meta = pd.DataFrame({"sample_id": ["a", "b", "c"], "noc": [1, 4, 5]})
    m_keep = P.filter_samples(meta, [1, 2, 3, 4], merge_5_into_4=False)
    assert list(m_keep["noc"]) == [1, 4]
    m_merge = P.filter_samples(meta, [1, 2, 3, 4], merge_5_into_4=True)
    assert list(m_merge["noc"]) == [1, 4, 4]


def test_dataset_and_class_weights():
    X_a = np.ones((6, 4), dtype=np.float32)
    X_b = np.zeros((6, 3, 5), dtype=np.float32)
    y = np.array([0, 0, 0, 0, 1, 2], dtype=np.int64)

    ds_a = NoCDataset(X_a, y)
    x0, y0 = ds_a[0]
    assert x0.dtype == torch.float32 and x0.shape == (4,)
    assert y0.dtype == torch.long and int(y0) == 0

    ds_ab = NoCDataset(X_b, y, X_aux=X_a)
    (xb0, xa0), y0 = ds_ab[0]
    assert xb0.shape == (3, 5) and xa0.shape == (4,)

    w = class_weights(y, n_classes=3)
    assert w.shape == (3,)
    assert w[1] > w[0] and w[2] > w[0]
