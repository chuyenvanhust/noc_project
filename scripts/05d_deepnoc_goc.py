"""deepNoC bản đầy đủ: lấy mạng đã học trước (05b_pretrain_deepnoc.py) rồi tinh chỉnh trên hồ sơ PROVEDIt 25 giây như bài gốc:
2.000 epoch, batch 100, Adam lr 1e-5, beta1 0,5, sáu loss, không early stopping. Lấy kết quả ở epoch cuối.

--protocol paper: đúng danh sách train/test tác giả công bố (configs/deepnoc_split.csv, từ phụ lục 2 của bài), 4 lần.
--protocol donor: 30 fold không trùng người x 3 lần chia. Bài học trên tập gần cân bằng (khoảng 80 hồ sơ mỗi lớp); ở đây mỗi epoch
rút 80 hồ sơ mỗi lớp (4 batch, tổng 8.000 lần cập nhật như bài), và số hồ sơ 1 người được giới hạn bằng lớp hỗn hợp đông nhất.
--protocol pretrained: mốc đối chứng, mạng chỉ học trên mô phỏng và chưa thấy hồ sơ thật nào.
"""
import argparse
import pathlib
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.cv import balanced_accuracy, load_dataset, make_folds, train_test_indices
from noc.data.genotypes import load_known_genotypes
from noc.data.gf_grid import GRID, LOCI, to_bp
from noc.data.simulate import MAX_PEAKS
from noc.features.peakset import mixture_proportions
from noc.models.deepnoc_full import MAX_NOC, DeepNoCFull
from noc.models.stacked import StackedDeepNoC
from noc.utils import io

CKPT = pathlib.Path(__file__).resolve().parents[1] / "outputs" / "checkpoints" / "deepnoc_full_pretrained.pt"
EPOCHS, BATCH, PER_CLASS, MARKS = 2000, 100, 80, (200, 500, 1000, 2000)


def real_arrays(peaks, meta, geno) -> dict:
    """Đỉnh thật trên cùng lưới bp với hồ sơ mô phỏng, cùng nhãn phụ lấy từ kiểu gen và tỷ lệ trộn đã biết."""
    p = peaks[peaks["locus"].isin(LOCI)].copy()
    p["i"] = p["sample_id"].map({s: k for k, s in enumerate(meta["sample_id"])})
    p["l"] = p["locus"].map({l: k for k, l in enumerate(LOCI)})
    p["bp"] = to_bp(p["allele"].astype(float), p["l"].to_numpy())
    assert p["bp"].between(0, GRID - 1).all()
    p = p.groupby(["i", "l", "bp"], as_index=False)["height"].max()
    p["r"] = p.groupby(["i", "l"])["height"].rank(ascending=False, method="first")
    p = p[p["r"] <= MAX_PEAKS].sort_values(["i", "l", "bp"])
    slot = p.groupby(["i", "l"]).cumcount().to_numpy()
    shape = (len(meta), len(LOCI), MAX_PEAKS)
    bp, height, copies = (np.zeros(shape, np.int64) for _ in range(3))
    at = (p["i"].to_numpy(), p["l"].to_numpy(), slot)
    bp[at], height[at] = p["bp"], p["height"].round().clip(upper=33000)
    donors = sorted(geno, key=int)
    table = np.zeros((len(donors), len(LOCI), GRID), np.int64)
    for d, g in enumerate(donors):
        for l, locus in enumerate(LOCI):
            al = [float(a) for a in geno[g][locus]]
            for a in al:
                table[d, l, to_bp(a, l)] += 3 - len(al)  # đồng hợp tử: hai bản sao
    who = {int(g): d for d, g in enumerate(donors)}
    for i, gset in enumerate(meta["genotype_set"]):
        grid = table[[who[int(g)] for g in gset.split("_")]].sum(0)
        copies[i] = np.take_along_axis(grid, bp[i], 1) * (height[i] > 0)
    prop = mixture_proportions(meta["mix_ratio"], MAX_NOC)
    return {"bp": bp, "height": height, "copies": copies, "prop": prop, "locus_prop": np.repeat(prop[:, None], len(LOCI), 1), "noc": meta["noc"].to_numpy()}


@torch.no_grad()
def pack(model, a, dev, bs=200):
    """Nén 672 ô thành danh sách các đỉnh có thật, để K mạng dùng chung đặc trưng đã tính sẵn."""
    q = int((a["height"] > 0).sum((1, 2)).max())
    xs, slots, frac = [], [], []
    for i in range(0, len(a["noc"]), bs):
        bp, h = (torch.as_tensor(a[k][i:i + bs], device=dev) for k in ("bp", "height"))
        f = model.feat(bp, h).flatten(1, 2)
        on = (h > 0).flatten(1)
        idx = on.float().sub(torch.arange(on.shape[1], device=dev) * 1e-5).topk(q, 1)[1]
        real = on.gather(1, idx)
        xs.append(f.gather(1, idx.unsqueeze(-1).expand(-1, -1, f.shape[-1])))
        slots.append(torch.where(real, idx, torch.full_like(idx, on.shape[1])))
        frac.append(model.outputs(bp, h)[0])
    out = {"x": torch.cat(xs).half(), "slot": torch.cat(slots), "allelic": torch.cat(frac)}  # bài: nhãn này lấy từ dự đoán của mạng học trước
    out.update({k: torch.as_tensor(a[k], device=dev) for k in ("copies", "prop", "locus_prop", "noc")})
    return out


def finetune(base, d, plans, dev, seed, report=None):
    """plans(epoch) -> chỉ số [K, R] cho epoch đó."""
    torch.manual_seed(seed)
    first = plans(0)
    K, R = first.shape
    net = StackedDeepNoC(K, base, MAX_PEAKS).to(dev)
    opt = torch.optim.Adam(net.parameters(), 1e-5, betas=(0.5, 0.999), fused=dev == "cuda")
    count = (d["slot"] < net.slots).sum(1)
    for ep in range(1, EPOCHS + 1):
        order = plans(ep)
        for i in range(0, R, BATCH):
            b = order[:, i:i + BATCH]
            q = int(count[b].max())
            t = {k: d[k][b] for k in ("allelic", "copies", "prop", "locus_prop", "noc")}
            loss = net.losses(net.outputs(d["x"][b, :q].float(), d["slot"][b, :q]), t)
            opt.zero_grad(); loss.backward(); opt.step()
        if report and ep in MARKS:
            report(ep, net)
    return net


@torch.no_grad()
def predict(net, d, idx, bs=100):
    """idx [K, M], ô thừa = -1 -> softmax [K, M, 10]."""
    z = [net.outputs(d["x"][b].float(), d["slot"][b])[-1] for b in idx.clamp(min=0).split(bs, 1)]
    return torch.cat(z, 1).float().softmax(-1).cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protocol", choices=("paper", "donor", "pretrained"), required=True)
    ap.add_argument("--stack", type=int, default=10)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.backends.cuda.matmul.allow_tf32 = True
    cfg = io.load_config()
    data = load_dataset(cfg)
    meta, y = data["meta"], data["y"]
    ids = meta["sample_id"].to_numpy(str)
    geno = load_known_genotypes(next(io.resolve(cfg, "raw").rglob("*Known Genotypes.xlsx")))
    peaks = pd.read_parquet(io.resolve(cfg, "processed") / "peaks.parquet", columns=["sample_id", "locus", "allele", "height"])
    s = torch.load(CKPT, map_location=dev, weights_only=True)
    base = DeepNoCFull(MAX_PEAKS).to(dev).eval()
    base.load_state_dict(s["model"])
    print(f"mạng học trước: {s['profiles']} hồ sơ mô phỏng, {s['epochs']} epoch, đúng {s['val_acc_10']:.3f} (1-10 người), {s['val_acc_5']:.3f} (1-5 người)", flush=True)
    d = pack(base, real_arrays(peaks, meta, geno), dev)
    T = lambda a: torch.as_tensor(a, device=dev)
    q = meta["injection_s"].to_numpy() == 25
    t0 = time.time()
    if args.protocol == "paper":
        split = pd.read_csv(CKPT.parents[2] / "configs" / "deepnoc_split.csv").set_index("sample_id")["role"].reindex(ids)
        tr, te = (T(np.where(split == r)[0]) for r in ("train", "test"))
        K = 4
        truth = y[te.cpu().numpy()]

        def report(ep, net):
            p = predict(net, d, te.expand(K, -1))
            ba = [balanced_accuracy(truth, v[:, :5].argmax(1)) for v in p]
            print(f"epoch {ep}: balanced accuracy {np.mean(ba):.3f} (sd {np.std(ba):.3f}), accuracy {np.mean(p.argmax(-1) == truth):.3f}, "
                  f"dự đoán >5 người {np.mean(p.argmax(-1) > 4):.3f} t={time.time() - t0:.0f}s", flush=True)

        print("chưa tinh chỉnh:", end=" ")
        report(0, StackedDeepNoC(K, base, MAX_PEAKS).to(dev))
        net = finetune(base, d, lambda ep: tr[torch.rand(K, len(tr), device=dev).argsort(1)], dev, 0, report)
        p = predict(net, d, te.expand(K, -1))[..., :5]
        out = io.resolve(cfg, "outputs") / "oof" / "deepnoc_paper" / "deepnoc_goc.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out, probs=p / p.sum(-1, keepdims=True), y=truth, sample_ids=ids[te.cpu().numpy()])
        return
    if args.protocol == "pretrained":
        p = predict(StackedDeepNoC(1, base, MAX_PEAKS).to(dev), d, T(np.arange(len(y)))[None])[..., :5]
        p /= p.sum(-1, keepdims=True)
        role = pd.read_csv(CKPT.parents[2] / "configs" / "deepnoc_split.csv").set_index("sample_id")["role"].reindex(ids).to_numpy()
        for name, sel in (("donor", np.ones(len(y), bool)), ("deepnoc_paper", role == "test")):
            np.savez_compressed(io.resolve(cfg, "outputs") / "oof" / name / "deepnoc_sim.npz", probs=p[:, sel], y=y[sel], sample_ids=ids[sel])
            print(f"{name}: {balanced_accuracy(y[sel], p[0, sel].argmax(1)):.3f}, chỉ 25 s {balanced_accuracy(y[sel & q], p[0, sel & q].argmax(1)):.3f}")
        return
    folds = make_folds(cfg, data, "donor")
    reps = [c for c in folds.columns if c.startswith("rep")]
    g = meta[cfg["cv"]["group_by"]].to_numpy()
    out = io.resolve(cfg, "outputs") / "oof" / "donor" / "deepnoc_goc.npz"
    part = out.with_name("deepnoc_goc.part.npz")
    probs = np.load(part)["probs"] if part.exists() else np.zeros((len(reps), len(y), 5), np.float32)
    secs = []
    for r, col in enumerate(reps):
        f = folds[col].to_numpy()
        for ks in np.array_split(np.unique(f), int(np.ceil(len(np.unique(f)) / args.stack))):
            tests = [np.where(f == k)[0] for k in ks]
            if all(probs[r, t].sum() > 0 for t in tests):
                continue
            pools = []
            for k in ks:
                tr = train_test_indices(f, k, g, y, "donor")[0]
                tr = tr[q[tr]]
                by = [tr[y[tr] == c] for c in range(5)]
                by[0] = np.random.default_rng(1000 * r + int(k)).permutation(by[0])[: max(map(len, by[1:]))]
                pools.append([T(b) for b in by])

            def plan(ep):
                rows = []
                for by in pools:
                    i = torch.cat([b[torch.randperm(len(b), device=dev)[:PER_CLASS]] if len(b) >= PER_CLASS else
                                   b[torch.cat([torch.randperm(len(b), device=dev) for _ in range(PER_CLASS // len(b) + 1)])[:PER_CLASS]] for b in by])
                    rows.append(i[torch.randperm(len(i), device=dev)])
                return torch.stack(rows)

            t1 = time.time()
            net = finetune(base, d, plan, dev, 100 * r + int(ks[0]))
            pad = np.full((len(ks), max(map(len, tests))), -1)
            for a, t in zip(pad, tests):
                a[: len(t)] = t
            p = predict(net, d, T(pad), 50)[..., :5]
            for v, t in zip(p, tests):
                probs[r, t] = v[: len(t)] / v[: len(t)].sum(1, keepdims=True).clip(1e-9)
            secs.append(time.time() - t1)
            np.savez(part, probs=probs)
            print(f"rep{r} fold {ks[0]}-{ks[-1]} t={secs[-1]:.0f}s", flush=True)
        pred = probs[r].argmax(1)
        print(f"donor/deepnoc_goc rep{r}: tất cả {balanced_accuracy(y, pred):.3f}, chỉ 25 s {balanced_accuracy(y[q], pred[q]):.3f}", flush=True)
    n = folds[reps].nunique().sum()
    np.savez_compressed(out, probs=probs, probs_raw=probs, y=y, sample_ids=ids, folds=folds[reps].to_numpy(),
                        inner_score=np.full(n, np.nan), temperature=np.ones(n), seconds=secs)
    part.unlink()


if __name__ == "__main__":
    main()
