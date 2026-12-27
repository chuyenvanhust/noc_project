"""TAWSEEM dựng lại đúng công thức của bài (Electronics 2022, 11, 548), khác bản `tawseem` trong pipeline chung.

Theo bài: chỉ học trên hồ sơ 25 giây, 156 hồ sơ mỗi lớp; mỗi locus một dòng; 100 epoch, batch 30, Adam 1e-3; không early stopping.
Khác/không rõ: bỏ cột "profile loci" (bài không định nghĩa, có thể làm lộ nhãn); lớp có ít hơn 156 hồ sơ thì lấy mẫu lặp lại;
bài chỉ báo cáo theo từng dòng, ở đây gộp dòng thành hồ sơ bằng trung bình log-xác suất.

--protocol paper: chia ngẫu nhiên 70/30 như bài (theo dòng và theo hồ sơ), 5 lần, có và không có
số thứ tự hồ sơ. --protocol donor: 30 fold không trùng người.
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.cv import balanced_accuracy, load_dataset, make_folds, train_test_indices
from noc.features.tawseem_rows import encode, read_rows
from noc.models.stacked import StackedTawseem
from noc.utils import io

EPOCHS, BATCH, PER_CLASS = 100, 30, 156


def balanced(pool, y, rng):
    out = []
    for c in range(5):
        i = pool[y[pool] == c]
        out.append(rng.choice(i, PER_CLASS, replace=len(i) < PER_CLASS))
    return np.concatenate(out)


def fit(xs, ys, dev, seed):
    """xs [K, R, F], ys [K, R] -> K mạng, mỗi mạng xáo dòng riêng."""
    torch.manual_seed(seed)
    K, R, D = xs.shape
    net = StackedTawseem(K, D).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-3, eps=1e-7, fused=dev == "cuda")
    k = torch.arange(K, device=dev)[:, None]
    for _ in range(EPOCHS):
        order = torch.rand(K, R, device=dev).argsort(1)
        for i in range(0, R - BATCH + 1, BATCH):
            b = order[:, i:i + BATCH]
            loss = K * F.cross_entropy(net(xs[k, b]).flatten(0, 1), ys[k, b].flatten())
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


@torch.no_grad()
def logp(net, x):
    return net(x).log_softmax(-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("paper", "donor"), required=True)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cfg = io.load_config()
    data = load_dataset(cfg)
    meta, y = data["meta"], data["y"]
    ids = meta["sample_id"].to_numpy(str)
    cache = io.resolve(cfg, "interim") / "tawseem_rows.npz"
    if not cache.exists():
        np.savez_compressed(cache, **read_rows(io.resolve(cfg, "raw"), ids))
    rows = dict(np.load(cache))
    assert rows["seen"].mean() > 0.999, rows["seen"].mean()
    L = len(rows["loci"])
    q = np.where(meta["injection_s"].to_numpy() == 25)[0]
    T = lambda a: torch.as_tensor(a, device=dev)
    t0 = time.time()
    if args.protocol == "paper":
        out = {}
        for by, index in (("row", False), ("profile", False), ("row", True), ("profile", True)):
            xs, ys, tests = [], [], []
            for r in range(5):
                rng = np.random.default_rng(r)
                pick = balanced(q, y, rng)
                assert len(np.unique(pick)) == 5 * PER_CLASS
                train = np.zeros((len(pick), L), bool)
                if by == "row":
                    train.flat[rng.permutation(train.size)[:round(0.7 * train.size)]] = True
                else:
                    train[rng.permutation(len(pick))[:round(0.7 * len(pick))]] = True
                x = encode(rows, pick[train.any(1)])[pick]
                if index:  # số thứ tự hồ sơ trong bảng xếp theo NoC, cách hiểu khả dĩ của cột "profile loci"
                    x = np.concatenate([x, np.repeat(np.arange(len(pick)), L).reshape(-1, L, 1).astype(np.float32) / len(pick)], -1)
                yy = np.repeat(y[pick][:, None], L, 1)
                xs.append(x[train]); ys.append(yy[train]); tests.append((x, yy, train))
            net = fit(T(np.stack(xs)), T(np.stack(ys)), dev, 0)
            lp = logp(net, T(np.stack([t[0].reshape(-1, t[0].shape[-1]) for t in tests]))).cpu().numpy()
            acc, seen, prof = [], [], []
            for p, (x, yy, train) in zip(lp, tests):
                p = p.reshape(*yy.shape, 5)
                acc.append((p.argmax(-1) == yy)[~train].mean())
                seen.append((p.argmax(-1) == yy)[train].mean())
                if by == "profile":
                    te = ~train[:, 0]
                    prof.append(balanced_accuracy(yy[te, 0], p[te].mean(1).argmax(1)))
            out[by, index] = {"split": by, "profile_index": index, "row_acc_train": np.mean(seen), "row_acc_test": np.mean(acc),
                              "row_acc_sd": np.std(acc), "profile_ba": np.mean(prof) if prof else np.nan}
            print(f"chia theo {by}, {'có' if index else 'không'} số thứ tự hồ sơ: đúng từng dòng {np.mean(acc):.3f} (sd {np.std(acc):.3f}), trên tập học {np.mean(seen):.3f}"
                  + (f", balanced accuracy theo hồ sơ {np.mean(prof):.3f} (sd {np.std(prof):.3f})" if prof else "") + f" t={time.time() - t0:.0f}s", flush=True)
        pd.DataFrame(out.values()).to_csv(io.ROOT / "benchmark" / "results" / "tawseem_paper_protocol.csv", index=False, float_format="%.5f")
        return
    folds = make_folds(cfg, data, "donor")
    reps = [c for c in folds.columns if c.startswith("rep")]
    g = meta[cfg["cv"]["group_by"]].to_numpy()
    probs = np.zeros((len(reps), len(y), 5), np.float32)
    secs = []
    for r, col in enumerate(reps):
        f = folds[col].to_numpy()
        ks, xs, ys, xt = np.unique(f), [], [], []
        for k in ks:
            tr, te = train_test_indices(f, k, g, y, "donor")
            pick = balanced(tr[np.isin(tr, q)], y, np.random.default_rng(1000 * r + int(k)))
            x = encode(rows, pick)
            xs.append(x[pick].reshape(-1, x.shape[-1])); ys.append(np.repeat(y[pick], L)); xt.append((te, x[te]))
        t1 = time.time()
        net = fit(T(np.stack(xs)), T(np.stack(ys)), dev, r)
        secs.append(time.time() - t1)
        m = max(len(te) for te, _ in xt)
        pad = np.zeros((len(ks), m * L, xs[0].shape[-1]), np.float32)
        for a, (te, x) in zip(pad, xt):
            a[: len(te) * L] = x.reshape(-1, x.shape[-1])
        lp = logp(net, T(pad)).cpu().numpy()
        for p, (te, _) in zip(lp, xt):
            probs[r, te] = torch.softmax(T(p[: len(te) * L].reshape(len(te), L, 5).mean(1)), -1).cpu().numpy()
        pred = probs[r].argmax(1)
        print(f"donor/tawseem_goc rep{r}: tất cả {balanced_accuracy(y, pred):.3f}, chỉ 25 s {balanced_accuracy(y[q], pred[q]):.3f} t={secs[-1]:.0f}s", flush=True)
    out = io.resolve(cfg, "outputs") / "oof" / "donor" / "tawseem_goc.npz"
    np.savez_compressed(out, probs=probs, probs_raw=probs, y=y, sample_ids=ids, folds=folds[reps].to_numpy(),
                        inner_score=np.full(folds[reps].nunique().sum(), np.nan), temperature=np.ones(folds[reps].nunique().sum()), seconds=secs)


if __name__ == "__main__":
    main()
