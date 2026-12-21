"""Unit tests for dataset manifest loader and record parsing."""

import pandas as pd
import pytest
from src.data.dataset_loader import (
    LABEL_MAP,
    INV_LABEL_MAP,
    load_manifest_records,
)


def test_label_mapping_integrity():
    assert LABEL_MAP["Normal"] == 0
    assert LABEL_MAP["Cyst"] == 1
    assert LABEL_MAP["Tumor"] == 2
    assert LABEL_MAP["Stone"] == 3
    assert len(LABEL_MAP) == 4

    for name, idx in LABEL_MAP.items():
        assert INV_LABEL_MAP[idx] == name


def test_load_manifest_records_mock(tmp_path):
    mock_csv = tmp_path / "test_manifest.csv"
    data = [
        {"relative_path": "Normal/img1.jpg", "class_name": "Normal", "image_hash": "h1", "split": "train"},
        {"relative_path": "Cyst/img2.jpg", "class_name": "Cyst", "image_hash": "h2", "split": "train"},
        {"relative_path": "Tumor/img3.jpg", "class_name": "Tumor", "image_hash": "h3", "split": "val"},
        {"relative_path": "Stone/img4.jpg", "class_name": "Stone", "image_hash": "h4", "split": "test"},
    ]
    pd.DataFrame(data).to_csv(mock_csv, index=False)

    fake_root = tmp_path / "images"
    fake_root.mkdir()

    # Load all records
    paths, labels, df = load_manifest_records(
        manifest_path=mock_csv,
        dataset_root=fake_root,
    )
    assert len(paths) == 4
    assert labels == [0, 1, 2, 3]

    # Load only 'train' split
    t_paths, t_labels, t_df = load_manifest_records(
        manifest_path=mock_csv,
        split="train",
        dataset_root=fake_root,
    )
    assert len(t_paths) == 2
    assert t_labels == [0, 1]

    # Load only 'val' split
    v_paths, v_labels, v_df = load_manifest_records(
        manifest_path=mock_csv,
        split="val",
        dataset_root=fake_root,
    )
    assert len(v_paths) == 1
    assert v_labels == [2]

    # Load only 'test' split
    s_paths, s_labels, s_df = load_manifest_records(
        manifest_path=mock_csv,
        split="test",
        dataset_root=fake_root,
    )
    assert len(s_paths) == 1
    assert s_labels == [3]


def test_load_manifest_records_invalid_split(tmp_path):
    mock_csv = tmp_path / "manifest.csv"
    pd.DataFrame([
        {"relative_path": "Normal/img1.jpg", "class_name": "Normal", "image_hash": "h1", "split": "train"},
    ]).to_csv(mock_csv, index=False)

    with pytest.raises(ValueError):
        load_manifest_records(manifest_path=mock_csv, split="nonexistent_split")

