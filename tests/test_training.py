"""Unit tests for training callbacks and CLI argument parsers."""

import pytest
from pathlib import Path
from src.training.train_model import parse_args as parse_single_args
from src.training.train_all import parse_args as parse_all_args


def test_train_model_arg_parser(monkeypatch):
    monkeypatch.setattr("sys.argv", ["train_model.py", "--architecture", "vgg16"])
    args = parse_single_args()
    assert args.architecture == "vgg16"
    assert args.config is None


def test_train_all_arg_parser(monkeypatch):
    monkeypatch.setattr(
        "sys.argv",
        ["train_all.py", "--architectures", "vgg16", "resnet50"],
    )
    args = parse_all_args()
    assert args.architectures == ["vgg16", "resnet50"]


def test_training_callbacks_builder(tmp_path):
    pytest.importorskip("tensorflow")
    from src.training.callbacks import get_training_callbacks

    callbacks = get_training_callbacks(
        architecture="vgg16",
        checkpoint_dir=tmp_path,
        stage=1,
    )
    assert len(callbacks) == 5
