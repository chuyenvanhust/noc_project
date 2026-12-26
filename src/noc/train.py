"""Vòng huấn luyện dùng chung cho các mô hình DL."""
import copy

import numpy as np
import torch
import torch.nn as nn


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def predict_logits_tensors(model: nn.Module, inputs: tuple, batch: int = 2048) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return torch.cat([model(*(t[i : i + batch] for t in inputs)) for i in range(0, len(inputs[0]), batch)]).cpu().numpy()


def fit_balanced(model: nn.Module, xf: tuple, yf, xv: tuple, yv, tcfg: dict, aux: tuple = (), on_epoch=None) -> dict:
    """Huấn luyện với mini-batch lấy mẫu cân bằng lớp; early stopping theo NLL cân bằng lớp trên val.

    Mô hình có training_loss thì dùng hàm mất mát riêng của nó; aux là nhãn phụ của tập huấn luyện.
    on_epoch(epoch, model) được gọi sau mỗi epoch, để ghi đường cong huấn luyện.
    Toàn bộ dữ liệu nằm sẵn trên thiết bị nên không cần DataLoader.
    """
    device = xf[0].device
    yt = torch.as_tensor(np.asarray(yf), device=device)
    yvt = torch.as_tensor(np.asarray(yv), device=device)
    p = 1.0 / torch.bincount(yt, minlength=5).clamp(min=1).float()[yt]
    n_val = torch.bincount(yvt, minlength=5).float()
    wv = (1.0 / n_val.clamp(min=1))[yvt] / (n_val > 0).sum()
    bs = int(tcfg["batch_size"])
    steps = max(1, int(tcfg["samples_per_epoch"]) // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=float(tcfg["lr"]), weight_decay=float(tcfg["weight_decay"]))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, float(tcfg["lr"]) * 2, total_steps=steps * int(tcfg["epochs"]))
    best, best_state, bad, best_epoch = float("inf"), copy.deepcopy(model.state_dict()), 0, 0
    for epoch in range(int(tcfg["epochs"])):
        model.train()
        order = torch.multinomial(p, steps * bs, replacement=True)
        for i in range(steps):
            b = order[i * bs : (i + 1) * bs]
            opt.zero_grad(set_to_none=True)
            xb = tuple(t[b] for t in xf)
            if hasattr(model, "training_loss"):
                loss = model.training_loss(xb, yt[b], tuple(t[b] for t in aux))
            else:
                loss = nn.functional.cross_entropy(model(*xb), yt[b])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
        if on_epoch:
            on_epoch(epoch + 1, model)
        z = torch.as_tensor(predict_logits_tensors(model, xv), device=device)
        val = float((nn.functional.cross_entropy(z, yvt, reduction="none") * wv).sum())
        if val < best - 1e-4:
            best, best_state, bad, best_epoch = val, copy.deepcopy(model.state_dict()), 0, epoch + 1
        else:
            bad += 1
            if bad >= int(tcfg["early_stopping_patience"]):
                break
    model.load_state_dict(best_state)
    return {"best_val_nll": best, "best_epoch": best_epoch}
