"""Unit tests for path resolution and environment utilities."""

from pathlib import Path
import pytest
from src.utils.paths import (
    get_project_root,
    load_config,
    resolve_path,
    get_manifest_path,
    get_dataset_root,
    get_checkpoint_dir,
    get_results_dir,
    get_logs_dir,
    is_running_in_colab,
)


def test_get_project_root():
    root = get_project_root()
    assert isinstance(root, Path)
    assert root.exists()
    assert (root / "config" / "config.yaml").exists()


def test_load_config():
    config = load_config()
    assert isinstance(config, dict)
    assert "project" in config
    assert "dataset" in config
    assert "models" in config
    assert config["dataset"]["num_classes"] == 4
    assert config["dataset"]["class_names"] == ["Normal", "Cyst", "Tumor", "Stone"]


def test_resolve_path():
    root = get_project_root()
    resolved = resolve_path("config/config.yaml")
    assert resolved == (root / "config" / "config.yaml").resolve()

    # Absolute path test
    assert resolve_path(root) == root


def test_get_paths_with_env(monkeypatch, tmp_path):
    # Test environment variable overrides
    fake_manifest = tmp_path / "mock_manifest.csv"
    fake_manifest.touch()
    fake_root = tmp_path / "raw_images"
    fake_root.mkdir()

    monkeypatch.setenv("MANIFEST_PATH", str(fake_manifest))
    monkeypatch.setenv("KIDNEY_DATASET_ROOT", str(fake_root))

    assert get_manifest_path() == fake_manifest.resolve()
    assert get_dataset_root() == fake_root.resolve()


def test_directories_creation():
    chk_dir = get_checkpoint_dir()
    res_dir = get_results_dir()
    log_dir = get_logs_dir()

    assert chk_dir.exists()
    assert res_dir.exists()
    assert log_dir.exists()
    assert (res_dir / "figures").exists()
    assert (res_dir / "metrics").exists()

