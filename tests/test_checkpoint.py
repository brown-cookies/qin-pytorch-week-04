from dataclasses import replace

import torch

from src.checkpoint import (
    CheckpointMeta,
    load_checkpoint,
    meta_from_checkpoint,
    read_checkpoint,
    save_checkpoint,
)
from src.config import Config
from src.data.preprocessor import Preprocessor
from src.eval import compute_metrics
from src.loader import make_loader
from src.model import build_model
from src.models.linear import Linear
from src.train import build_optimizer, train_model

N_CLASSES = 3
CLASS_NAMES = ["a", "b", "c"]


def make_preprocessor(texts):
    return Preprocessor(min_freq=1, max_length=10).build_vocabulary(texts)


def make_meta(preprocessor):
    return CheckpointMeta(
        model_name="linear",
        class_names=CLASS_NAMES,
        preprocessor=preprocessor.to_dict(),
    )


def test_round_trip_weights_and_bias_match(tmp_path, texts):
    cfg = Config()
    preprocessor = make_preprocessor(texts)

    torch.manual_seed(127)
    model = Linear(N_CLASSES, preprocessor)

    path = save_checkpoint(
        path=tmp_path,
        name="round_trip.pt",
        epoch=1,
        model=model,
        optimizer=build_optimizer(model, cfg),
        history={},
        best_score=0.5,
        select_by=cfg.select_by,
        meta=make_meta(preprocessor),
    )

    torch.manual_seed(128)
    new_model = Linear(N_CLASSES, preprocessor)

    load_checkpoint(
        path=path,
        model=new_model,
        optimizer=build_optimizer(new_model, cfg),
    )

    weights = model.state_dict()
    new_weights = new_model.state_dict()

    assert weights.keys() == new_weights.keys()

    for name, weight in weights.items():
        assert torch.equal(weight, new_weights[name])


def test_resume_run_match_with_uninterrupted_run(tmp_path, texts):
    preprocessor = make_preprocessor(texts)
    rows = [(text, i % N_CLASSES) for i, text in enumerate(texts)]

    cfg = Config(device="cpu", batch_size=4, epochs=2)

    def init_everything(seed):
        torch.manual_seed(seed)

        common = dict(batch_size=4, num_workers=0, preprocessor=preprocessor)
        train_loader = make_loader(rows[:8], shuffle=True, **common)
        val_loader = make_loader(rows[8:], shuffle=False, **common)

        model = Linear(N_CLASSES, preprocessor)

        return dict(
            model=model,
            optimizer=build_optimizer(model, cfg),
            criterion=torch.nn.CrossEntropyLoss(),
            train_loader=train_loader,
            val_loader=val_loader,
            n_classes=N_CLASSES,
            meta=make_meta(preprocessor),
        )

    # Train the first epoch, then stop.
    interrupted = init_everything(127)
    train_model(
        **interrupted,
        cfg=replace(cfg, epochs=1),
        checkpoint_dir=tmp_path / "interrupted",
    )

    # Train a fresh model uninterrupted for two epochs.
    uninterrupted = init_everything(127)
    train_model(
        **uninterrupted,
        cfg=cfg,
        checkpoint_dir=tmp_path / "uninterrupted",
    )

    # New seed, so the weights can only match if they are really loaded.
    resumed = init_everything(128)
    train_model(
        **resumed,
        cfg=cfg,
        checkpoint_dir=tmp_path / "resumed",
        resume_from=tmp_path / "interrupted" / "last_run.pt",
    )

    expected = uninterrupted["model"].state_dict()
    actual = resumed["model"].state_dict()

    assert expected.keys() == actual.keys()

    for name, value in expected.items():
        assert torch.allclose(value, actual[name]), f"{name} differs"


def test_preprocessor_match_from_train_to_evaluate(tmp_path, texts):
    cfg = Config()
    preprocessor = make_preprocessor(texts)
    model = Linear(N_CLASSES, preprocessor)

    path = save_checkpoint(
        path=tmp_path,
        name="eval.pt",
        epoch=0,
        model=model,
        optimizer=build_optimizer(model, cfg),
        history={},
        best_score=0.5,
        select_by=cfg.select_by,
        meta=make_meta(preprocessor),
    )

    ckpt = load_checkpoint(path=path, model=model)
    meta = meta_from_checkpoint(ckpt)
    restored = Preprocessor.from_dict(meta.preprocessor)

    sample = "Oil prices rise after an unseen zebra"

    assert restored.transform(sample) == preprocessor.transform(sample)
    assert restored.max_length == preprocessor.max_length



def test_fresh_and_rebuilt_model_scores_are_deterministic(tmp_path, texts):
    preprocessor = make_preprocessor(texts)
    rows = [(text, i % N_CLASSES) for i, text in enumerate(texts)]
    cfg = Config(device="cpu", batch_size=4, epochs=20)

    def score(model, prep):
        loader = make_loader(
            rows, batch_size=4, num_workers=0,
            shuffle=False, preprocessor=prep,
        )
        y_true, y_pred = [], []

        model.eval()
        with torch.no_grad():
            for X, y in loader:
                y_true.extend(y.tolist())
                y_pred.extend(model(X).argmax(dim=1).tolist())

        return compute_metrics(y_true, y_pred, N_CLASSES)

    torch.manual_seed(127)
    fresh = Linear(N_CLASSES, preprocessor)
    loader = make_loader(
        rows, batch_size=4, num_workers=0,
        shuffle=True, preprocessor=preprocessor,
    )
    train_model(
        model=fresh,
        train_loader=loader,
        val_loader=loader,
        optimizer=build_optimizer(fresh, cfg),
        criterion=torch.nn.CrossEntropyLoss(),
        cfg=cfg,
        n_classes=N_CLASSES,
        checkpoint_dir=tmp_path,
        meta=make_meta(preprocessor),
    )

    torch.manual_seed(128)
    ckpt = read_checkpoint(tmp_path / "last_run.pt")
    meta = meta_from_checkpoint(ckpt)
    restored = Preprocessor.from_dict(meta.preprocessor)
    rebuilt = build_model(meta.model_name, meta.n_classes, restored)
    rebuilt.load_state_dict(ckpt["model"])

    assert score(fresh, preprocessor) == score(rebuilt, restored)
