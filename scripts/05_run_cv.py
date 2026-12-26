"""Chạy cross-validation: python scripts/05_run_cv.py --protocol group --models rf mlp deepsets"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.cv import PROTOCOLS, load_dataset, run_cv
from noc.models.classical import ABLATIONS, CLASSICAL
from noc.models.registry import DL_VARIANTS, REP_OF_MODEL
from noc.labels_vi import MAIN
from noc.utils import io


def main():
    everything = list(CLASSICAL) + list(REP_OF_MODEL) + list(ABLATIONS) + list(DL_VARIANTS)
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", nargs="+", default=["group"], choices=list(PROTOCOLS))
    ap.add_argument("--models", nargs="+", default=MAIN, choices=everything)
    args = ap.parse_args()
    cfg = io.load_config()
    data = load_dataset(cfg)
    for protocol in args.protocol:
        for m in args.models:
            run_cv(m, protocol, cfg, data)


if __name__ == "__main__":
    main()
