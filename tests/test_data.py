from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from noc.data.labels import parse_filename
from noc.data.parse_provedit import PEAK_COLUMNS, META_COLUMNS, read_one_file, parse_all
from noc.data import preprocess as P
from noc.data.provenance import ProvenanceError, build_manifest, verify_raw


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


def _peaks(rows):
    return pd.DataFrame(rows, columns=["sample_id", "locus", "allele", "height", "size_bp", "dye"])


def test_threshold_and_drop_loci():
    peaks = _peaks([("s1", "AMEL", "X", 500.0, 100.0, "Y"), ("s1", "TH01", "6", 30.0, 180.0, "Y"), ("s1", "TH01", "7", 200.0, 184.0, "Y")])
    out = P.drop_loci(P.apply_threshold(peaks, 50.0), ["AMEL"])
    assert out["allele"].tolist() == ["7"]


def test_flag_stutter_uses_the_right_parent():
    peaks = _peaks([
        ("s1", "TH01", "9.3", 1000.0, 0, "Y"),
        ("s1", "TH01", "8.3", 80.0, 0, "Y"),    # 8% của 9.3: stutter lùi một bậc
        ("s1", "TH01", "8", 80.0, 0, "Y"),      # không có đỉnh 9: allele thật
        ("s1", "FGA", "20", 1000.0, 0, "Y"),
        ("s1", "FGA", "19", 400.0, 0, "Y"),     # 40%: quá cao để là stutter
        ("s1", "FGA", "21", 30.0, 0, "Y"),      # 3%: stutter tiến
        ("s2", "TH01", "8.3", 80.0, 0, "Y"),    # hồ sơ khác, không có đỉnh cha
    ])
    out = P.flag_stutter(peaks, back1=0.15, forward1=0.05, back2=0.05)
    assert out["is_stutter"].tolist() == [False, True, False, False, False, True, False]


def test_provenance_accepts_original_and_rejects_anything_else(tmp_path: Path):
    (tmp_path / "a.csv").write_text("x\n1\n")
    manifest = build_manifest(tmp_path)
    verify_raw(tmp_path, manifest)

    (tmp_path / "synthetic.csv").write_text("x\n9\n")
    with pytest.raises(ProvenanceError, match="synthetic.csv"):
        verify_raw(tmp_path, manifest)
    (tmp_path / "synthetic.csv").unlink()

    (tmp_path / "a.csv").write_text("x\n2\n")
    with pytest.raises(ProvenanceError):
        verify_raw(tmp_path, manifest)
    with pytest.raises(ProvenanceError):
        verify_raw(tmp_path, {})


def test_synthetic_fixture_refuses_to_write_into_the_repo():
    from synthetic_fixture import REPO, generate_dataset

    with pytest.raises(ValueError):
        generate_dataset(REPO / "data" / "raw" / "fake")
    assert not (REPO / "data" / "raw" / "fake").exists()


def test_config_loads_under_a_legacy_windows_locale():
    import os
    import subprocess
    import sys

    root = Path(__file__).resolve().parents[1]
    code = "import sys; sys.path.insert(0, 'src'); from noc.utils import io; print(io.load_config()['data']['kit'], 'tiếng Việt')"
    env = {**os.environ, "PYTHONUTF8": "0", "PYTHONIOENCODING": "cp1258"}
    out = subprocess.run([sys.executable, "-c", code], cwd=root, env=env, capture_output=True)
    assert out.returncode == 0, out.stderr
    assert b"GlobalFiler" in out.stdout
