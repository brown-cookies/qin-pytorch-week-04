"""Observer callbacks."""
import torch

from src.callbacks import Callback, EpochState, SaveCheckpoints
from src.checkpoint import CheckpointMeta
from src.config import Config
from src.model import CUSTOM_CNN, build_model
from src.train import build_optimizer, train_model

META = CheckpointMeta(CUSTOM_CNN, ["a", "b", "c"], 96, [0.5] * 3, [0.5] * 3)


def _state(model, optimizer, *, is_best):
    return EpochState(epoch=0, model=model, optimizer=optimizer, history={},
                      best_val_loss=1.0, is_best=is_best)


def test_save_checkpoints_writes_best_only_when_improved(tmp_path):
    model = build_model(CUSTOM_CNN, 3)
    optimizer = build_optimizer(model, Config())
    saver = SaveCheckpoints(tmp_path, META)

    saver.on_epoch_end(_state(model, optimizer, is_best=False))
    assert (tmp_path / "last_run.pt").exists()
    assert not (tmp_path / "best_run.pt").exists()

    saver.on_epoch_end(_state(model, optimizer, is_best=True))
    assert (tmp_path / "best_run.pt").exists()


def test_training_loop_notifies_every_callback_each_epoch(make_tiny_loaders):
    class Counter(Callback):
        def __init__(self):
            self.epochs = []

        def on_epoch_end(self, state):
            self.epochs.append(state.epoch)

    first, second = Counter(), Counter()
    train_loader, val_loader = make_tiny_loaders()
    model = build_model(CUSTOM_CNN, 3)
    cfg = Config(device="cpu", epochs=2)

    train_model(model=model, train_loader=train_loader, val_loader=val_loader,
                optimizer=build_optimizer(model, cfg),
                criterion=torch.nn.CrossEntropyLoss(), cfg=cfg,
                callbacks=[first, second])

    assert first.epochs == second.epochs == [0, 1]
