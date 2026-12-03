"""Tạo bộ dữ liệu PROVEDIt GlobalFiler giả lập đúng chuẩn GeneMapper HID CSV để kiểm thử pipeline."""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
from noc.utils import io

# 21 autosomal STR loci của GlobalFiler + AMEL (5 kênh màu B, G, Y, R, P)
GLOBALFILER_LOCI = [
    # (locus, dye, base_size_bp, min_allele, max_allele)
    ("D3S1358", "B", 112.0, 12, 19),
    ("vWA", "B", 168.0, 13, 21),
    ("D16S539", "B", 232.0, 8, 15),
    ("CSF1PO", "B", 295.0, 8, 15),
    ("TPOX", "B", 348.0, 6, 13),
    ("D8S1179", "G", 125.0, 10, 17),
    ("D21S11", "G", 198.0, 27, 34),
    ("D18S51", "G", 285.0, 11, 20),
    ("D2S441", "Y", 92.0, 10, 16),
    ("D19S433", "Y", 142.0, 11, 17),
    ("TH01", "Y", 188.0, 5, 10),
    ("FGA", "Y", 242.0, 18, 27),
    ("D22S1045", "R", 104.0, 11, 18),
    ("D5S818", "R", 152.0, 8, 15),
    ("D13S317", "R", 215.0, 8, 15),
    ("D7S820", "R", 272.0, 7, 14),
    ("SE33", "R", 338.0, 14, 31),
    ("D10S1248", "P", 108.0, 11, 18),
    ("D1S1656", "P", 174.0, 11, 19),
    ("D12S391", "P", 228.0, 16, 25),
    ("D2S1338", "P", 312.0, 16, 26),
    ("AMEL", "Y", 98.0, 0, 1),
]

MIX_RATIOS = {
    1: ["1"],
    2: ["1;1", "1;2", "1;4", "2;1"],
    3: ["1;1;1", "1;2;1", "1;1;3", "2;1;1"],
    4: ["1;1;1;1", "1;2;1;1", "1;1;2;3"],
    5: ["1;1;1;1;1", "1;2;1;1;1", "1;1;2;1;2"],
}

DEGRADATION_TAGS = [
    ("M1a", 0.0),
    ("M2b", 0.0025),
    ("M2c", 0.0045),
    ("M3d", 0.0065),
    ("U30", 0.0035),
    ("U60", 0.0060),
]

INHIBITOR_TAGS = [
    ("", 1.0),
    ("I15", 0.72),
    ("I25", 0.50),
]


def _make_donor_pool(rng: np.random.Generator, n_donors: int = 80) -> dict[int, dict[str, tuple[str, str]]]:
    pool: dict[int, dict[str, tuple[str, str]]] = {}
    for d in range(1, n_donors + 1):
        geno = {}
        is_male = bool(rng.random() < 0.5)
        for loc, _, _, lo, hi in GLOBALFILER_LOCI:
            if loc == "AMEL":
                geno[loc] = ("X", "Y") if is_male else ("X", "X")
            else:
                a1 = int(rng.integers(lo, hi + 1))
                a2 = int(rng.integers(lo, hi + 1))
                geno[loc] = (str(a1), str(a2))
        pool[d] = geno
    return pool


def generate_dataset(
    raw_dir: pathlib.Path,
    n_groups_per_noc: int = 14,
    replicates_per_group: int = 3,
    seed: int = 42,
) -> list[pathlib.Path]:
    """Sinh các file CSV định dạng GeneMapper HID (GlobalFiler, NoC 1..5) vào raw_dir."""
    raw_dir = pathlib.Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    donor_pool = _make_donor_pool(rng, n_donors=90)
    all_donor_ids = list(donor_pool.keys())
    templates = [0.03, 0.06, 0.125, 0.25, 0.5, 1.0]
    well_rows = "ABCDEFGH"

    written_files: list[pathlib.Path] = []
    sample_counter = 0

    for noc in [1, 2, 3, 4, 5]:
        rows_for_noc = []
        used_sets: set[tuple[int, ...]] = set()
        groups: list[tuple[int, ...]] = []
        while len(groups) < n_groups_per_noc:
            chosen = tuple(sorted(int(x) for x in rng.choice(all_donor_ids, size=noc, replace=False)))
            if chosen not in used_sets:
                used_sets.add(chosen)
                groups.append(chosen)

        for grp in groups:
            for rep_i in range(replicates_per_group):
                sample_counter += 1
                well = f"{well_rows[(sample_counter - 1) % 8]}{(sample_counter % 12) + 1:02d}"
                tpl = float(rng.choice(templates))
                ratio_str = str(rng.choice(MIX_RATIOS[noc]))
                ratio_vals = np.array([float(x) for x in ratio_str.split(";")], dtype=float)
                ratio_weights = ratio_vals / ratio_vals.sum()

                deg_tag, deg_rate = DEGRADATION_TAGS[int(rng.integers(0, len(DEGRADATION_TAGS)))]
                inh_tag, inh_scale = INHIBITOR_TAGS[int(rng.integers(0, len(INHIBITOR_TAGS)))]

                if noc == 1:
                    deg_short = deg_tag.replace("M", "d")
                    inh_part = f"-{inh_tag}" if inh_tag else ""
                    sample_file = (
                        f"{well}_RD14-0003-{grp[0]}{deg_short}{inh_part}-{tpl:g}GF-Q1.{rep_i}_01.15sec.hid"
                    )
                else:
                    donor_part = "_".join(str(d) for d in grp)
                    inh_part = f"-{inh_tag}" if inh_tag else ""
                    sample_file = (
                        f"{well}_RD14-0003-{donor_part}-{ratio_str}-{deg_tag}{inh_part}-{tpl:g}GF-Q1.{rep_i}_01.15sec.hid"
                    )

                for loc, dye, base_sz, lo, _ in GLOBALFILER_LOCI:
                    allele_rfu: dict[str, float] = {}
                    allele_sz: dict[str, float] = {}

                    for d_id, w in zip(grp, ratio_weights):
                        for al in donor_pool[d_id][loc]:
                            sz = base_sz if loc == "AMEL" else base_sz + (float(al) - lo) * 4.0
                            expected = 2400.0 * tpl * w * inh_scale * np.exp(-deg_rate * max(sz - 90.0, 0.0))
                            # Stochastic dropout & PCR variance
                            rfu = float(expected * rng.lognormal(mean=0.0, sigma=0.28))
                            if rng.random() < np.exp(-expected / 45.0):
                                rfu *= 0.1
                            allele_rfu[al] = allele_rfu.get(al, 0.0) + rfu
                            allele_sz[al] = sz

                    # Add realistic stutter peak (-1 repeat) for prominent autosomal alleles
                    if loc != "AMEL":
                        for al, h in list(allele_rfu.items()):
                            if h > 250.0 and rng.random() < 0.35:
                                st_al = str(int(float(al)) - 1)
                                st_h = h * float(rng.uniform(0.05, 0.12))
                                if st_al not in allele_rfu:
                                    allele_rfu[st_al] = st_h
                                    allele_sz[st_al] = base_sz + (float(st_al) - lo) * 4.0

                    # Occasional OL artifact (must be filtered by parser)
                    if rng.random() < 0.03:
                        allele_rfu["OL"] = float(rng.uniform(60.0, 150.0))
                        allele_sz["OL"] = base_sz + 2.5

                    # Occasional sub-AT noise peak (must be filtered by AT=50)
                    if loc != "AMEL" and rng.random() < 0.05:
                        noise_al = str(lo - 1)
                        if noise_al not in allele_rfu:
                            allele_rfu[noise_al] = float(rng.uniform(15.0, 45.0))
                            allele_sz[noise_al] = base_sz - 4.0

                    rec = {"Sample File": sample_file, "Marker": loc, "Dye": dye}
                    sorted_peaks = sorted(
                        [(al, allele_sz[al], h) for al, h in allele_rfu.items() if h >= 10.0],
                        key=lambda t: t[1],
                    )
                    for slot, (al, sz, h) in enumerate(sorted_peaks, start=1):
                        rec[f"Allele {slot}"] = al
                        rec[f"Size {slot}"] = round(sz, 2)
                        rec[f"Height {slot}"] = round(h, 1)
                    rows_for_noc.append(rec)

        out_path = raw_dir / f"PROVEDIt_GlobalFiler_NoC{noc}.csv"
        pd.DataFrame(rows_for_noc).to_csv(out_path, index=False)
        written_files.append(out_path)

    return written_files


def main():
    ap = argparse.ArgumentParser(description="Sinh dữ liệu PROVEDIt giả lập cho kiểm thử pipeline.")
    ap.add_argument("--groups", type=int, default=14, help="Số nhóm genotype_set mỗi lớp NoC")
    ap.add_argument("--replicates", type=int, default=3, help="Số mẫu lặp mỗi nhóm")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    cfg = io.load_config()
    raw_dir = io.resolve(cfg, "raw")
    files = generate_dataset(
        raw_dir,
        n_groups_per_noc=args.groups,
        replicates_per_group=args.replicates,
        seed=args.seed if args.seed is not None else cfg["seed"],
    )
    print(f"Đã tạo {len(files)} file PROVEDIt giả lập tại {raw_dir}")


if __name__ == "__main__":
    main()
