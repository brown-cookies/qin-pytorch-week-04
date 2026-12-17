"""Checkpoints: round trip, resume, and the old file format."""
import pytest
import torch

from src.checkpoint import (
    CheckpointMeta, LegacyCheckpointError, load_checkpoint,
    meta_from_checkpoint, read_checkpoint, save_checkpoint,
)
from src.callbacks import SaveCheckpoints
from src.config import Config
from src.dataset import IMAGENET_MEAN, IMAGENET_STD, eval_tf
from src.model import CUSTOM_CNN, build_model
from src.train import build_optimizer, seed_everything, train_model

N_CLASSES = 3
IMAGE_SIZE = 96
CLASS_NAMES = ["a", "b", "c"]


def make_meta():
    return CheckpointMeta(
        model_name=CUSTOM_CNN, class_names=CLASS_NAMES, image_size=IMAGE_SIZE,
        image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD,
    )


def test_round_trip_weights_match(tmp_path):
    seed_everything(1)
    model = build_model(CUSTOM_CNN, N_CLASSES)
    optimizer = build_optimizer(model, Config(lr=1e-3))

    save_checkpoint(path=tmp_path, name="m.pt", epoch=1, model=model,
                    optimizer=optimizer, history={}, best_val_loss=0.5,
                    meta=make_meta())

    seed_everything(2)                         # different init on purpose
    new_model = build_model(CUSTOM_CNN, N_CLASSES)
    new_optimizer = build_optimizer(new_model, Config(lr=1e-3))
    ckpt = load_checkpoint(path=tmp_path, name="m.pt",
                           model=new_model, optimizer=new_optimizer)

    assert ckpt["epoch"] == 1 and ckpt["best_val_loss"] == 0.5
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, new_model.state_dict()[name]), name


def test_meta_is_stored_and_read_back(tmp_path):
    model = build_model(CUSTOM_CNN, N_CLASSES)
    save_checkpoint(path=tmp_path, name="m.pt", epoch=0, model=model,
                    optimizer=build_optimizer(model, Config()), history={},
                    best_val_loss=1.0, meta=make_meta())

    ckpt = read_checkpoint(tmp_path / "m.pt")
    assert meta_from_checkpoint(ckpt, path=tmp_path / "m.pt") == make_meta()


def test_old_format_needs_class_names_and_reads_model_from_folder(tmp_path):
    # Old checkpoints only had image_size / mean / std (no "meta").
    path = tmp_path / "runs" / "resnet-cnn-fe" / "seed-2" / "best_run.pt"
    old = {"image_size": 224, "image_mean": IMAGENET_MEAN, "image_std": IMAGENET_STD}

    with pytest.raises(LegacyCheckpointError):
        meta_from_checkpoint(old, path=path)

    meta = meta_from_checkpoint(old, path=path, class_names=CLASS_NAMES)
    assert meta.model_name == "resnet-cnn-fe"
    assert meta.class_names == CLASS_NAMES and meta.image_size == 224


def _train(tmp_path, folder, cfg, loaders, *, resume_from=None):
    """Train the custom CNN from a fixed seed; return the model."""
    seed_everything(127)
    train_loader, val_loader = loaders
    model = build_model(CUSTOM_CNN, N_CLASSES)
    optimizer = build_optimizer(model, cfg)
    history = train_model(
        model=model, train_loader=train_loader, val_loader=val_loader,
        optimizer=optimizer, criterion=torch.nn.CrossEntropyLoss(), cfg=cfg,
        callbacks=[SaveCheckpoints(tmp_path / folder, make_meta())],
        resume_from=resume_from,
    )
    return model, history


def test_resumed_run_matches_uninterrupted_run(tmp_path, make_tiny_loaders):
    cfg = Config(device="cpu", batch_size=4, epochs=2, lr=0.01)

    # A) epoch 1, then stop ("interrupted")
    _train(tmp_path, "interrupted", Config(device="cpu", epochs=1, lr=0.01),
           make_tiny_loaders(127))
    # B) two epochs straight through
    uninterrupted, _ = _train(tmp_path, "uninterrupted", cfg, make_tiny_loaders(127))
    # C) start fresh, load A's last checkpoint, finish epoch 2
    resumed, _ = _train(tmp_path, "resumed", cfg, make_tiny_loaders(127),
                        resume_from=tmp_path / "interrupted")

    for name, value in uninterrupted.state_dict().items():
        assert torch.allclose(value, resumed.state_dict()[name]), name


def test_resuming_a_finished_run_does_not_crash(tmp_path, make_tiny_loaders):
    # Old bug: UnboundLocalError, because history was only created in the loop.
    cfg = Config(device="cpu", epochs=1, lr=0.01)
    _train(tmp_path, "done", cfg, make_tiny_loaders())

    _, history = _train(tmp_path, "again", cfg, make_tiny_loaders(),
                        resume_from=tmp_path / "done")
    assert len(history["train_loss_per_epoch"]) == 1


def test_eval_transform_built_from_checkpoint_meta_matches_default(sample_image):
    meta = make_meta()
    from_meta = eval_tf(meta.image_size, meta.image_mean, meta.image_std)(sample_image)
    default = eval_tf(IMAGE_SIZE)(sample_image)
    assert torch.allclose(from_meta, default)
