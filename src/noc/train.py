"""Vòng huấn luyện dùng chung cho các mô hình DL."""
import copy
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score
import torch
import torch.nn as nn


def resolve_device(device_cfg: str = "auto") -> torch.device:
    if device_cfg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_cfg)


def _forward_batch(model: nn.Module, batch_x, device: torch.device) -> torch.Tensor:
    if isinstance(batch_x, (tuple, list)):
        inputs = [t.to(device) for t in batch_x]
        return model(*inputs)
    return model(batch_x.to(device))


def train_model(
    model: nn.Module,
    train_loader,
    val_loader,
    cfg: dict,
    class_weights=None,
    ckpt_path=None,
) -> dict:
    """Huấn luyện mô hình PyTorch với CrossEntropy, Adam, ReduceLROnPlateau và Early Stopping."""
    tcfg = cfg.get("train", cfg)
    device = resolve_device(tcfg.get("device", "auto"))
    epochs = int(tcfg.get("epochs", 50))
    lr = float(tcfg.get("lr", 1e-3))
    weight_decay = float(tcfg.get("weight_decay", 1e-4))
    patience = int(tcfg.get("early_stopping_patience", 10))

    model = model.to(device)
    if class_weights is not None:
        w = torch.as_tensor(np.asarray(class_weights), dtype=torch.float32, device=device)
        criterion = nn.CrossEntropyLoss(weight=w)
    else:
        criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, patience // 2)
    )

    history = {"train_loss": [], "val_loss": [], "val_macro_f1": [], "best_epoch": 0}
    best_f1 = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        for bx, by in train_loader:
            by = by.to(device)
            if by.size(0) < 2 and any(isinstance(m, nn.BatchNorm1d) for m in model.modules()):
                continue
            optimizer.zero_grad(set_to_none=True)
            logits = _forward_batch(model, bx, device)
            loss = criterion(logits, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()
            tr_loss_sum += float(loss.item()) * by.size(0)
            tr_n += int(by.size(0))

        train_loss = tr_loss_sum / max(tr_n, 1)

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_n = 0
        preds, targets = [], []
        with torch.no_grad():
            for bx, by in val_loader:
                by = by.to(device)
                logits = _forward_batch(model, bx, device)
                loss = criterion(logits, by)
                val_loss_sum += float(loss.item()) * by.size(0)
                val_n += int(by.size(0))
                preds.append(logits.argmax(dim=1).cpu().numpy())
                targets.append(by.cpu().numpy())

        val_loss = val_loss_sum / max(val_n, 1)
        y_pred = np.concatenate(preds) if preds else np.array([], dtype=int)
        y_true = np.concatenate(targets) if targets else np.array([], dtype=int)
        val_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0)) if len(y_true) else 0.0

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_f1)
        scheduler.step(val_f1)

        improved = (val_f1 > best_f1 + 1e-6) or (
            abs(val_f1 - best_f1) <= 1e-6 and val_loss < best_val_loss - 1e-6
        )
        if improved:
            best_f1 = val_f1
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())
            history["best_epoch"] = epoch
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= patience:
                break

    model.load_state_dict(best_state)
    if ckpt_path is not None:
        ckpt_path = Path(ckpt_path)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, ckpt_path)
    return history


def predict_logits(model: nn.Module, loader, device: str | torch.device = "cpu") -> np.ndarray:
    """Trả về logits thô shape (N, n_classes)."""
    dev = resolve_device(device) if isinstance(device, str) else device
    model = model.to(dev)
    model.eval()
    chunks = []
    with torch.no_grad():
        for batch in loader:
            bx = batch[0] if isinstance(batch, (tuple, list)) and len(batch) == 2 else batch
            logits = _forward_batch(model, bx, dev)
            chunks.append(logits.cpu().numpy())
    return np.concatenate(chunks, axis=0).astype(np.float32) if chunks else np.empty((0, 0), dtype=np.float32)


@np.errstate(all="ignore")
def predict_proba(model: nn.Module, loader, device: str | torch.device = "cpu") -> np.ndarray:
    """Trả về xác suất softmax shape (N, n_classes)."""
    logits = predict_logits(model, loader, device=device)
    if logits.size == 0:
        return logits
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return (exp / exp.sum(axis=1, keepdims=True)).astype(np.float32)
