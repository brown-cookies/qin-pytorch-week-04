"""The Classifier facade: checkpoint file in, predictions out."""
import pytest
import torch

from src.checkpoint import CheckpointMeta, LegacyCheckpointError, save_checkpoint
from src.classifier import Classifier
from src.config import Config
from src.dataset import IMAGENET_MEAN, IMAGENET_STD
from src.model import CUSTOM_CNN, build_model
from src.train import build_optimizer

CLASS_NAMES = ["cat", "dog", "fish"]


@pytest.fixture
def checkpoint_path(tmp_path):
    model = build_model(CUSTOM_CNN, len(CLASS_NAMES))
    meta = CheckpointMeta(CUSTOM_CNN, CLASS_NAMES, 96, IMAGENET_MEAN, IMAGENET_STD)
    save_checkpoint(path=tmp_path, name="best_run.pt", epoch=0, model=model,
                    optimizer=build_optimizer(model, Config()), history={},
                    best_val_loss=1.0, meta=meta)
    return tmp_path / "best_run.pt"


def test_predict_returns_sorted_labels_and_probabilities(checkpoint_path, sample_image):
    clf = Classifier.load(checkpoint_path)
    result = clf.predict(sample_image, top_k=3)

    assert [label for label, _ in result] != []
    assert {label for label, _ in result} == set(CLASS_NAMES)
    probs = [p for _, p in result]
    assert probs == sorted(probs, reverse=True)
    assert sum(probs) == pytest.approx(1.0, abs=1e-5)


def test_top_k_is_capped_at_number_of_classes(checkpoint_path, sample_image):
    assert len(Classifier.load(checkpoint_path).predict(sample_image, top_k=50)) == 3


def test_predict_file_reads_an_image_from_disk(checkpoint_path, sample_image, tmp_path):
    image_path = tmp_path / "x.png"
    sample_image.save(image_path)
    assert len(Classifier.load(checkpoint_path).predict_file(image_path, top_k=2)) == 2


def test_loaded_classifier_is_in_eval_mode(checkpoint_path):
    assert Classifier.load(checkpoint_path).model.training is False


def test_old_format_checkpoint_loads_only_with_class_names(tmp_path, sample_image):
    # Build a file shaped like the OLD checkpoints (no "meta").
    model = build_model(CUSTOM_CNN, len(CLASS_NAMES))
    path = tmp_path / "runs" / CUSTOM_CNN / "seed-1" / "best_run.pt"
    path.parent.mkdir(parents=True)
    torch.save({"model": model.state_dict(), "image_size": 96,
                "image_mean": IMAGENET_MEAN, "image_std": IMAGENET_STD}, path)

    with pytest.raises(LegacyCheckpointError):
        Classifier.load(path)

    clf = Classifier.load(path, fallback_class_names=CLASS_NAMES)
    assert len(clf.predict(sample_image)) == 1
