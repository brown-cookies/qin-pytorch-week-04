from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from src.checkpoint import (
    CheckpointMeta, load_checkpoint, meta_from_checkpoint, read_checkpoint,
)
from src.config import get_config
from src.data.pipeline import load_data
from src.data.split import split_indices, split_train_val_test
from src.data.tokenizer import word_level_tokenizer
from src.data.vocabulary import build_vocabulary
from src.eval import evaluate_model
from src.helper import (
    export_json, plot_confusion, plot_history, print_numbers
)
from src.loader import build_loaders, make_loader
from src.model import DEFAULT_MODEL, build_model
from src.train import build_optimizer, seed_everything, train_model


def _fit(*, split, model_name, cfg, checkpoint_dir, vocabulary):
    """Build everything for ONE model and train it."""
    train_loader, val_loader, test_loader = build_loaders(split, cfg)
    model = build_model(
        model_name, split.n_classes,
    ).to(cfg.device)
    optimizer = build_optimizer(model, cfg)
    criterion = torch.nn.CrossEntropyLoss()

    meta = CheckpointMeta(
        model_name=model_name,
        class_names=split.class_names,
        vocabulary=vocabulary.to_dict(),
        min_freq=cfg.min_freq
    )

    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, criterion=criterion, cfg=cfg,
        n_classes=split.n_classes, checkpoint_dir=checkpoint_dir, meta=meta,
    )

    return model, history, val_loader


def command_run(*, seeds=(1,), model_name=DEFAULT_MODEL, lr=None,
                epochs=None, batch=None, workers=None, resume_from=None):
    """Train + validate the model once per seed."""
    cfg = get_config(lr=lr, epochs=epochs, batch=batch, workers=workers)
    data = load_data(cfg.dataset_root)
    split = split_train_val_test(data=data, split_path=cfg.split_path)

    vocabulary = build_vocabulary(
        texts=(text for text, _ in split.train),
        tokenizer=word_level_tokenizer,
        min_freq=cfg.min_freq
    )

    # for seed in seeds:
    #     print(f"\nRUN SEED {seed}")

    #     seed_everything(seed)
    #     run_cfg = replace(cfg, seed=seed)

    #     checkpoint_dir = Path("runs") / model_name / f"seed-{seed}"
    #     figure_dir = Path(cfg.figures_path) / model_name / f"seed-{seed}"

    #     model, history, val_loader = _fit(
    #         split=split, model_name=model_name, cfg=run_cfg,
    #         checkpoint_dir=checkpoint_dir, vocabulary=vocabulary
    #         resume_from=resume_from
    #     )

    #     load_checkpoint(path=checkpoint_dir / "best_run.pt", model=model)

    #     metrics = evaluate_model(
    #         model=model, loader=val_loader,
    #         n_classes=split.n_classes, device=cfg.device,
    #     )

    #     plot_history(history=history, fig_path=figure_dir, show=False)
    #     plot_confusion(
    #         confusion=metrics["confusion"], class_names=split.class_names,
    #         fig_path=figure_dir, show=False,
    #     )
    #     print_numbers(metrics)


def command_split(out):
    """Create split.json (stratified train/val/test indices)."""
    cfg = get_config()

    data_train, data_test = load_data(cfg.dataset_root)

    split = split_indices(
        data_train=data_train,
        data_test=data_test,
        val_split=cfg.val_size_split,
        seed=cfg.split_seed,
    )

    export_json(out, {key: value.tolist() for key, value in split.items()})
    print("Split completed!")


def command_train(out, model_name=DEFAULT_MODEL, is_smoke=False, lr=None,
                  epochs=None, batch=None, workers=None, resume_from=None):
    """Train one model and save best_run.pt / last_run.pt into `out`."""
    cfg = get_config(
        is_smoke=is_smoke, lr=lr, epochs=epochs,
        batch=batch, workers=workers
    )
    data = load_data(cfg.dataset_root)
    split = split_train_val_test(data=data, split_path=cfg.split_path)
    vocabulary = build_vocabulary(
        texts=(text for text, _ in split.train),
        tokenizer=word_level_tokenizer,
        min_freq=cfg.min_freq
    )

    seed_everything(cfg.seed)

    _fit(
        split=split, model_name=model_name, cfg=cfg,
        checkpoint_dir=out, vocabulary=vocabulary,
        resume_from=resume_from
    )

    print("Training completed!")


def command_evaluate(checkpoint, metrics_out, split_set="val", workers=None):
    """
    Score a checkpoint on the val or test set and write metrics to JSON.
    Everything about the model comes from the checkpoint file.
    """
    cfg = get_config(workers=workers)
    data = load_data(cfg.dataset_root)
    split = split_train_val_test(data=data, split_path=cfg.split_path)
    ckpt = read_checkpoint(checkpoint)
    meta = meta_from_checkpoint(ckpt)

    model = build_model(meta.model_name, meta.n_classes)
    model.load_state_dict(ckpt["model"])
    model.to(cfg.device)

    if split.class_names != meta.class_names:
        raise ValueError("checkpoint class names do not match the dataset")

    loader = make_loader(
        split.val if split_set == "val" else split.test,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers, shuffle=False,
    )
    metrics = evaluate_model(
        model=model, loader=loader,
        n_classes=meta.n_classes, device=cfg.device,
    )

    export_json(metrics_out, metrics)
    print_numbers(metrics)
