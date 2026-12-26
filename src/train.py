import math
import random
import time

import numpy as np
import torch

from src.checkpoint import (
    CheckpointMeta,
    load_checkpoint,
    meta_from_checkpoint,
    save_checkpoint,
)
from src.config import Config
from src.eval import compute_metrics

LOG_EVERY_N_BATCHES = 16

SELECT_MODES = {"val_loss": "min", "val_acc": "max", "val_f1": "max"}


def seed_everything(seed: int) -> None:
    """Make random things (weight init, shuffling) repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model, cfg: Config):
    """Build the AdamW optimizer."""
    trainable = (p for p in model.parameters() if p.requires_grad)

    return torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _validate(*, model, val_loader, criterion, device, n_classes):
    """Loss, accuracy and macro-F1 on the validation set (no learning)."""
    model.eval()

    total_loss = 0.0
    total_n = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)

            logits = model(X)

            total_loss += criterion(logits, y).item() * y.size(0)
            total_n += y.size(0)
            y_true.append(y.cpu().numpy())
            y_pred.append(logits.argmax(dim=1).cpu().numpy())

    metrics = compute_metrics(
        np.concatenate(y_true), np.concatenate(y_pred), n_classes)

    return {
        "val_loss": total_loss / total_n,
        "val_acc": metrics["accuracy"],
        "val_f1": metrics["f1"],
    }


def _train_one_epoch(*, model, train_loader, optimizer, criterion, device):
    """One pass over the training data. Returns the average training loss."""
    model.train()

    total_loss = 0.0
    total_n = 0
    t_start = time.perf_counter()

    for i, (X, y) in enumerate(train_loader):
        X, y = X.to(device), y.to(device)

        optimizer.zero_grad()

        z = model(X)
        loss = criterion(z, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * y.size(0)
        total_n += y.size(0)

        if i % LOG_EVERY_N_BATCHES == 0:
            print(f"  [{i:4d}/{len(train_loader)}] "
                  f"{time.perf_counter() - t_start:6.1f}s  loss={loss.item():.4f}")

    print(f"  epoch done in {time.perf_counter() - t_start:.1f}s")
    return total_loss / total_n


def train_model(*, model, train_loader, val_loader, optimizer, criterion, cfg: Config, n_classes: int, checkpoint_dir=None, meta: CheckpointMeta | None=None, resume_from=None):
    """Train for cfg.epochs and return the history."""
    if cfg.select_by not in SELECT_MODES:
            raise ValueError(
                f"select_by must be one of {sorted(SELECT_MODES)}, got {cfg.select_by!r}"
            )

    if checkpoint_dir is not None and meta is None:
        raise ValueError("meta is required when checkpoint_dir is set")

    if resume_from is not None and checkpoint_dir is None:
        raise ValueError("resume needs checkpoint_dir to save the new run")

    device = cfg.device
    mode = SELECT_MODES[cfg.select_by]

    history = {
        "train_loss_per_epoch": [],
        "val_loss_per_epoch": [],
        "val_acc_per_epoch": [],
        "val_f1_per_epoch": [],
    }

    best_score = math.inf if mode == "min" else -math.inf
    start_epoch = 0

    if resume_from is not None:
        ckpt = load_checkpoint(
            path=resume_from, model=model, optimizer=optimizer
        )
        meta: CheckpointMeta = meta_from_checkpoint(ckpt)

        if ckpt["select_by"] != cfg.select_by:
            raise ValueError(
                f"checkpoint selects by {ckpt['select_by']!r}, "
                f"this run by {cfg.select_by!r}"
            )

        history = ckpt["history"]
        best_score = ckpt["best_score"]
        torch.set_rng_state(ckpt["rng_state"])
        start_epoch = ckpt["epoch"] + 1

    for epoch in range(start_epoch, cfg.epochs):
        print(f"Epoch {epoch + 1}/{cfg.epochs}")

        train_loss = _train_one_epoch(
            model=model, train_loader=train_loader, optimizer=optimizer,
            criterion=criterion, device=device,
        )
        val = _validate(
            model=model, val_loader=val_loader, criterion=criterion,
            device=device, n_classes=n_classes,
        )

        history["train_loss_per_epoch"].append(train_loss)
        history["val_loss_per_epoch"].append(val["val_loss"])
        history["val_acc_per_epoch"].append(val["val_acc"])
        history["val_f1_per_epoch"].append(val["val_f1"])

        score = val[cfg.select_by]
        is_best = score < best_score if mode == "min" else score > best_score

        if is_best:
            best_score = score

        print(f"  train_loss={train_loss:.4f} val_loss={val['val_loss']:.4f} "
              f"val_acc={val['val_acc']:.4f} val_f1={val['val_f1']:.4f}"
              f"{'  <- best' if is_best else ''}")

        if checkpoint_dir is not None:
            names = ["last_run.pt"] + (["best_run.pt"] if is_best else [])
            for name in names:
                save_checkpoint(
                    path=checkpoint_dir, name=name, epoch=epoch, model=model,
                    optimizer=optimizer, history=history,
                    best_score=best_score, select_by=cfg.select_by, meta=meta,
                )

    if not math.isfinite(best_score):
        raise RuntimeError(
            f"no epoch gave a usable {cfg.select_by}; training probably diverged")

    return history
