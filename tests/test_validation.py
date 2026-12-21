"""Unit tests for dataset manifest validation and integrity checks."""

import pandas as pd
import pytest
from src.data.validation import (
    normalize_split_name,
    validate_manifest,
    get_academic_limitation_statement,
    REQUIRED_COLUMNS,
    EXPECTED_CLASSES,
)


def test_normalize_split_name():
    assert normalize_split_name("Train") == "train"
    assert normalize_split_name("training ") == "train"
    assert normalize_split_name("val") == "val"
    assert normalize_split_name("Validation") == "val"
    assert normalize_split_name("Test") == "test"
    assert normalize_split_name("testing") == "test"
    assert normalize_split_name("unknown") == "unknown"


def test_academic_limitation_statement():
    stmt = get_academic_limitation_statement()
    assert isinstance(stmt, str)
    assert "ACADEMIC RESEARCH METHODOLOGY LIMITATION" in stmt
    assert "image-level" in stmt
    assert "patient" in stmt


def test_validate_manifest_missing_file(tmp_path):
    missing_file = tmp_path / "non_existent_manifest.csv"
    is_valid, report = validate_manifest(manifest_path=missing_file)
    assert is_valid is False
    assert len(report.errors) > 0
    assert "does not exist" in report.errors[0]


def test_validate_manifest_missing_columns(tmp_path):
    bad_manifest = tmp_path / "bad_manifest.csv"
    df = pd.DataFrame({
        "image_path": ["img1.jpg"],
        "class": ["Normal"],
    })
    df.to_csv(bad_manifest, index=False)

    is_valid, report = validate_manifest(manifest_path=bad_manifest, strict_counts=False)
    assert is_valid is False
    assert any("missing required columns" in err for err in report.errors)


def test_validate_manifest_invalid_class(tmp_path):
    bad_manifest = tmp_path / "bad_classes.csv"
    df = pd.DataFrame({
        "relative_path": ["img1.jpg", "img2.jpg"],
        "class_name": ["Normal", "Infection"],  # 'Infection' is invalid
        "image_hash": ["hash1", "hash2"],
        "split": ["train", "val"],
    })
    df.to_csv(bad_manifest, index=False)

    is_valid, report = validate_manifest(manifest_path=bad_manifest, strict_counts=False)
    assert is_valid is False
    assert any("unrecognized classes" in err for err in report.errors)


def test_validate_manifest_duplicate_paths(tmp_path):
    dup_manifest = tmp_path / "dup_paths.csv"
    df = pd.DataFrame({
        "relative_path": ["Normal/img1.jpg", "Normal/img1.jpg"],
        "class_name": ["Normal", "Normal"],
        "image_hash": ["hash1", "hash2"],
        "split": ["train", "val"],
    })
    df.to_csv(dup_manifest, index=False)

    is_valid, report = validate_manifest(manifest_path=dup_manifest, strict_counts=False)
    assert is_valid is False
    assert report.duplicate_paths == 1
    assert any("duplicate relative paths" in err for err in report.errors)


def test_validate_manifest_valid_mock(tmp_path):
    good_manifest = tmp_path / "good_manifest.csv"
    rows = []
    # Build a small valid mock manifest
    for split in ["train", "val", "test"]:
        for cls in EXPECTED_CLASSES:
            rows.append({
                "relative_path": f"{cls}/{split}_{cls}.jpg",
                "class_name": cls,
                "image_hash": f"hash_{cls}_{split}",
                "split": split,
            })
    df = pd.DataFrame(rows)
    df.to_csv(good_manifest, index=False)

    # Valid when strict_counts is False (since total records < 11929 in mock)
    is_valid, report = validate_manifest(
        manifest_path=good_manifest,
        check_disk_files=False,
        strict_counts=False,
    )
    assert is_valid is True
    assert report.total_records == 12
    assert report.duplicate_paths == 0
    assert report.duplicate_hashes == 0
    summary_text = report.summary()
    assert "PASSED (VALID)" in summary_text

