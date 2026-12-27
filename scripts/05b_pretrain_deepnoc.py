"""Học trước deepNoC bản đầy đủ trên hồ sơ mô phỏng, theo mục 2.6 của bài: 90.000 hồ sơ học, 10.000 kiểm tra, 1-10 người,
200 epoch, batch 100, Adam lr 1e-5, beta1 0,5. Không dùng hồ sơ hay kiểu gen nào của PROVEDIt.

python scripts/05b_pretrain_deepnoc.py            # khoảng 75 phút trên RTX 2050; chạy lại thì học tiếp từ lần lưu cuối
"""
import argparse
import pathlib
import sys
import time

import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from noc.data.simulate import MAX_PEAKS, sample_profiles
from noc.models.deepnoc_full import DeepNoCFull, six_losses

OUT = pathlib.Path(__file__).resolve().parents[1] / "outputs" / "checkpoints" / "deepnoc_full_pretrained.pt"
LABELS = ("bp", "height", "copies", "allelic", "locus_prop", "prop", "noc")


@torch.no_grad()
def accuracy(model, d, bs=500):
    model.eval()
    z = torch.cat([model(d["bp"][i:i + bs], d["height"][i:i + bs]) for i in range(0, len(d["noc"]), bs)])
    ok = z.argmax(1) + 1 == d["noc"]
    small = d["noc"] <= 5
    return ok.float().mean().item(), (z[small, :5].argmax(1) + 1 == d["noc"][small]).float().mean().item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--profiles", type=int, default=90_000)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    parts = [sample_profiles(2000, dev) for _ in range((args.profiles + 10_000) // 2000)]
    data = {k: torch.cat([p[k] for p in parts]) for k in LABELS}
    del parts
    val = {k: v[args.profiles:] for k, v in data.items()}
    model = DeepNoCFull(MAX_PEAKS).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-5, betas=(0.5, 0.999), fused=dev == "cuda")
    start, t0 = 0, time.time()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    part = OUT.with_suffix(".part")
    if part.exists():
        s = torch.load(part, map_location=dev, weights_only=True)
        model.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); start = s["epoch"]
    for ep in range(start, args.epochs):
        model.train()
        total = torch.zeros((), device=dev)
        order = torch.randperm(args.profiles, device=dev)
        for i in range(0, args.profiles, 100):
            b = {k: v[order[i:i + 100]] for k, v in data.items()}
            loss = six_losses(model.outputs(b["bp"], b["height"]), b)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.detach()
        if ep % 5 == 4 or ep == start or ep == args.epochs - 1:
            a10, a5 = accuracy(model, val)
            print(f"epoch {ep + 1} loss={total.item() / (args.profiles / 100):.3f} val_acc_1-10={a10:.3f} val_acc_1-5={a5:.3f} t={time.time() - t0:.0f}s", flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1}, part)
    torch.save({"model": model.state_dict(), "val_acc_10": a10, "val_acc_5": a5, "epochs": args.epochs, "profiles": args.profiles}, OUT)
    part.unlink()


if __name__ == "__main__":
    main()
