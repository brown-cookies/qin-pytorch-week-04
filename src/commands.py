from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import CheckpointMeta, load_checkpoint
from src.config import get_config
from src.dataset import load_data
from src.eval import evaluate_model
from src.helper import export_json, plot_confusion, plot_history, print_numbers
from src.loader import make_loader
from src.model import MyModel
from src.split import split_indices, split_train_val_test
from src.train import build_optimizer, seed_everything, train_model


def _load_split(cfg):
    """Load the dataset twice (augmented / plain) and cut it with split.json."""
    data = load_data(cfg.dataset_root)

    return split_train_val_test(
        data=data, split_path=cfg.split_path,
    )


def _fit(*, split, model_name, cfg, checkpoint_dir):
    """Build everything for ONE model and train it. Returns (model, history, val_loader)."""
    train_loader, val_loader = build_train_val_loaders(split, cfg)

    model = build_model(model_name, split.n_classes).to(cfg.device)
    optimizer = build_optimizer(model, cfg)
    criterion = torch.nn.CrossEntropyLoss()

    # Metadata that is saved INSIDE every checkpoint.
    meta = CheckpointMeta(
        model_name=model_name,
        class_names=split.class_names,
        image_size=cfg.image_size,
        image_mean=IMAGENET_MEAN,
        image_std=IMAGENET_STD,
    )

    history = train_model(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        criterion=criterion,
        cfg=cfg,
    )
    return model, history, val_loader


def command_run(*, seeds=(1,), lr=None, epochs=None, batch=None, workers=None):
    """Train + validate the model once per seed."""
    cfg = get_config(lr=lr, epochs=epochs, batch=batch, workers=workers)
    model_name = MyModel
    split = _load_split(cfg)

    for seed in seeds:
        print(f"\n========== RUN SEED {seed} ==========")

        seed_everything(seed)
        run_cfg = replace(cfg, seed=seed)

        checkpoint_dir = f"runs/{model_name}/seed-{seed}"
        figure_dir = Path(cfg.figures_path) / model_name / f"seed-{seed}"

        model, history, val_loader = _fit(
            split=split, model_name=model_name, cfg=run_cfg,
            checkpoint_dir=checkpoint_dir,
        )

        load_checkpoint(path=checkpoint_dir, name="best_run.pt", model=model)

        metrics = evaluate_model(
            model=model, loader=val_loader,
            n_classes=split.n_classes, device=cfg.device,
        )

        plot_history(history=history, fig_path=figure_dir, show=False)
        plot_confusion(
            confusion=metrics["confusion"], class_names=split.class_names,
            fig_path=figure_dir, show=False,
        )
        print_numbers(metrics)


def command_split(out):
    """Create split.json (stratified train/val/test indices)."""
    cfg = get_config()

    data = load_caltech(path=cfg.dataset_root, size=cfg.image_size)

    split = split_indices(
        labels=np.array(data.y),
        val_split=cfg.val_size_split,
        test_split=cfg.test_size_split,
        seed=cfg.split_seed,
    )

    export_json(out, {key: value.tolist() for key, value in split.items()})
    print("Split completed!")


def command_train(out, model_name=MyModel, is_smoke=False, lr=None, epochs=None, batch=None, workers=None):
    """Train one model and save best_run.pt / last_run.pt into `out`."""
    cfg = get_config(
        is_smoke=is_smoke, lr=lr, epochs=epochs,
        batch=batch, workers=workers
    )

    seed_everything(cfg.seed)
    split = _load_split(cfg)

    _fit(split=split, model_name=model_name, cfg=cfg, checkpoint_dir=out)

    print("Training completed!")


def command_evaluate(checkpoint, metrics_out, split_set="val"):
    """Score a checkpoint on the val or test set and write metrics to JSON."""
    cfg = get_config()

    data_eval = load_caltech(
        path=cfg.dataset_root, size=clf.meta.image_size,
        download=False, transform=clf.transform,
    )
    split = split_train_val_test(
        data_train=None, data_eval=data_eval, split_path=cfg.split_path,
    )

    if split.class_names != clf.meta.class_names:
        raise ValueError("checkpoint class names do not match the dataset")

    loader = make_loader(
        split.val if split_set == "val" else split.test,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, shuffle=False,
    )
    metrics = evaluate_model(
        model=clf.model, loader=loader,
        n_classes=clf.meta.n_classes, device=cfg.device,
    )

    export_json(metrics_out, metrics)
    print_numbers(metrics)
