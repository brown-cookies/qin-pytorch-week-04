import random
import time

import numpy as np
import torch

from src.checkpoint import load_checkpoint
from src.config import Config


LOG_EVERY_N_BATCHES = 16


def seed_everything(seed: int) -> None:
    """Make random things (weight init, shuffling, augmentation) repeatable."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_optimizer(model, cfg: Config):
    """Build the optimizer."""
    trainable = (p for p in model.parameters() if p.requires_grad)

    return torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)


def _validate(*, model, val_loader, criterion, device):
    """Average loss and accuracy on the validation set (no learning)."""
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    with torch.no_grad():
        for X, y in val_loader:
            X, y = X.to(device), y.to(device)

            logits = model(X)
            loss = criterion(logits, y)

            total_loss += loss.item() * X.size(0)
            total_correct += (logits.argmax(dim=1) == y).sum().item()
            total_n += X.size(0)

    return total_loss / total_n, total_correct / total_n


def _train_one_epoch(*, model, train_loader, optimizer, criterion, device):
    """One pass over the training data. Returns the average training loss."""
    model.train()

    total_loss = 0.0
    total_n = 0
    t_start = time.perf_counter()

    for i, (X, y) in enumerate(train_loader):
        X = X.to(device)
        Y = y.to(device)

        optimizer.zero_grad()

        z = model(X)
        loss = criterion(z, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)
        total_n += X.size(0)

        if i % LOG_EVERY_N_BATCHES == 0:
            elapsed = time.perf_counter() - t_start
            print(
                "  [%4d/%d] %6.1fs  loss=%.4f",
                i, len(train_loader), elapsed, loss.item()
            )

    print("  epoch done in %.1fs", time.perf_counter() - t_start)
    return total_loss / total_n


def train_model(*, model, train_loader, val_loader, optimizer, criterion,
                cfg: Config, callbacks=(), resume=False):
    """Train for cfg.epochs epochs and return the history."""
    device = cfg.device

    history = {
        "train_loss_per_epoch": [],
        "val_loss_per_epoch": [],
        "val_acc_per_epoch": [],
    }
    best_val_loss = float("inf")
    start_epoch = 0

    if resume:
        ckpt = load_checkpoint(
            path=resume_from, name="last_run.pt",
            model=model, optimizer=optimizer
        )
        history = ckpt["history"]
        best_val_loss = ckpt["best_val_loss"]
        torch.set_rng_state(ckpt["rng_state"])
        start_epoch = ckpt["epoch"] + 1

    for epoch in range(start_epoch, cfg.epochs):
        logger.info("Training at epoch: %d", epoch)

        train_loss = _train_one_epoch(
            model=model, train_loader=train_loader, optimizer=optimizer,
            criterion=criterion, device=device,
        )
        val_loss, val_acc = _validate(
            model=model, val_loader=val_loader, criterion=criterion,
            device=device,
        )

        history["train_loss_per_epoch"].append(train_loss)
        history["val_loss_per_epoch"].append(val_loss)
        history["val_acc_per_epoch"].append(val_acc)

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss

    return history
