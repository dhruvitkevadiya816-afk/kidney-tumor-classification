"""Dataset Manifest Verification and Integrity Validation Module.

Academic Research Integrity Notice:
This module verifies the existing dataset manifest (data/splits/dataset_manifest.csv).
STRICT RULES ENFORCED:
- Manifest is NEVER regenerated.
- Manifest is NEVER overwritten.
- Splits are NEVER altered.
- All four architectures benchmarked MUST evaluate on the exact same test records.
- Limitation of image-level splitting (due to lack of patient metadata) is formally documented.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import get_manifest_path, get_dataset_root, load_config

logger = get_logger(__name__)

# Expected class distribution from research specification
EXPECTED_CLASSES = ["Normal", "Cyst", "Tumor", "Stone"]

EXPECTED_CLASS_COUNTS = {
    "Normal": 5002,
    "Cyst": 3284,
    "Tumor": 2283,
    "Stone": 1360,
}

EXPECTED_SPLIT_COUNTS = {
    "train": 8349,
    "val": 1790,
    "test": 1790,
}

TOTAL_EXPECTED_IMAGES = 11929

REQUIRED_COLUMNS = ["relative_path", "class_name", "image_hash", "split"]


@dataclass
class ManifestValidationReport:
    """Detailed summary of manifest verification."""
    is_valid: bool
    manifest_path: str
    total_records: int
    split_counts: Dict[str, int] = field(default_factory=dict)
    class_counts: Dict[str, int] = field(default_factory=dict)
    duplicate_paths: int = 0
    duplicate_hashes: int = 0
    missing_files: int = 0
    available_files: int = 0
    dataset_root_checked: Optional[str] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Return formatted human-readable summary for console and notebook reports."""
        lines = [
            "===========================================================",
            "         DATASET MANIFEST VALIDATION REPORT               ",
            "===========================================================",
            f"Status:               {'PASSED (VALID)' if self.is_valid else 'FAILED (INVALID)'}",
            f"Manifest File:        {self.manifest_path}",
            f"Total Unique Images:  {self.total_records} (Expected: {TOTAL_EXPECTED_IMAGES})",
            "",
            "--- Split Distribution ---",
        ]
        for split_name, count in self.split_counts.items():
            expected = EXPECTED_SPLIT_COUNTS.get(split_name, "N/A")
            lines.append(f"  • {split_name:12s}: {count:5d} records (Expected: {expected})")

        lines.append("")
        lines.append("--- Class Distribution ---")
        for cls_name, count in self.class_counts.items():
            expected = EXPECTED_CLASS_COUNTS.get(cls_name, "N/A")
            lines.append(f"  • {cls_name:12s}: {count:5d} records (Expected: {expected})")

        lines.append("")
        lines.append(f"Duplicate Image Hashes: {self.duplicate_hashes}")
        lines.append(f"Duplicate Paths:        {self.duplicate_paths}")

        if self.dataset_root_checked:
            lines.append(f"Dataset Root Checked:   {self.dataset_root_checked}")
            lines.append(f"Files Found on Disk:    {self.available_files} / {self.total_records}")
            lines.append(f"Missing Files on Disk:  {self.missing_files}")

        if self.errors:
            lines.append("")
            lines.append("--- ERRORS ---")
            for err in self.errors:
                lines.append(f"  [ERROR] {err}")

        if self.warnings:
            lines.append("")
            lines.append("--- WARNINGS ---")
            for warn in self.warnings:
                lines.append(f"  [WARN]  {warn}")

        lines.append("===========================================================")
        return "\n".join(lines)


def normalize_split_name(split_val: Any) -> str:
    """Normalize various split naming conventions to standard: train, val, test."""
    val = str(split_val).strip().lower()
    if val in ("train", "training"):
        return "train"
    elif val in ("val", "validation", "valid"):
        return "val"
    elif val in ("test", "testing"):
        return "test"
    return val


def get_academic_limitation_statement() -> str:
    """Formal research statement documenting image-level data splitting limitation.

    This statement must be included in the thesis / methodology section to maintain
    academic rigor.
    """
    return (
        "ACADEMIC RESEARCH METHODOLOGY LIMITATION:\n"
        "The public CT Kidney Dataset (Nazmul, 2020) provides de-identified axial slices "
        "without patient-level metadata (such as PatientID, SeriesInstanceUID, or StudyDate). "
        "Consequently, the dataset partition was performed at the image slice level rather than "
        "the patient level. While exact duplicate images were identified and eliminated via "
        "cryptographic hashing (image_hash), adjacent CT slices from the same scanning session "
        "could theoretically appear across splits. In clinical settings, patient-stratified "
        "splitting is standard to rule out intra-patient slice leakage. This study adheres to a "
        "fixed, reproducible image-level manifest (8,349 train / 1,790 val / 1,790 test) across "
        "all four architectures (VGG16, ResNet50, DenseNet121, EfficientNetB0) to ensure strict "
        "internal benchmarking validity."
    )


def validate_manifest(
    manifest_path: Optional[str | Path] = None,
    dataset_root: Optional[str | Path] = None,
    check_disk_files: bool = True,
    strict_counts: bool = True,
) -> Tuple[bool, ManifestValidationReport]:
    """Validate dataset manifest CSV against academic benchmarks and integrity rules.

    Args:
        manifest_path: Path to manifest CSV. If None, auto-resolved.
        dataset_root: Path to image root directory. If None, auto-resolved.
        check_disk_files: If True and dataset_root exists, verify each file exists.
        strict_counts: If True, enforce exact counts (8349 train, 1790 val, 1790 test).

    Returns:
        tuple[bool, ManifestValidationReport]: (is_valid, detailed_report)
    """
    resolved_manifest = get_manifest_path(custom_path=manifest_path)
    logger.info("Verifying dataset manifest at: %s", resolved_manifest)

    report = ManifestValidationReport(
        is_valid=True,
        manifest_path=str(resolved_manifest),
        total_records=0,
    )

    if not resolved_manifest.exists():
        err = f"Manifest file does not exist at path: {resolved_manifest}"
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False
        return False, report

    # Load manifest strictly read-only
    try:
        df = pd.read_csv(resolved_manifest)
    except Exception as e:
        err = f"Failed to parse manifest CSV: {e}"
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False
        return False, report

    report.total_records = len(df)

    # 1. Verify Required Columns
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        err = f"Manifest is missing required columns: {missing_cols}. Expected: {REQUIRED_COLUMNS}"
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False

    if not report.is_valid:
        return False, report

    # 2. Normalize and verify split column
    df["split_normalized"] = df["split"].apply(normalize_split_name)
    split_counts = df["split_normalized"].value_counts().to_dict()
    report.split_counts = split_counts

    unknown_splits = set(split_counts.keys()) - {"train", "val", "test"}
    if unknown_splits:
        err = f"Manifest contains invalid split names: {unknown_splits}. Must be train/val/test."
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False

    # Check split count matches expected
    if strict_counts:
        for split_key, expected_num in EXPECTED_SPLIT_COUNTS.items():
            actual_num = split_counts.get(split_key, 0)
            if actual_num != expected_num:
                err = (
                    f"Split count mismatch for '{split_key}': Found {actual_num}, "
                    f"expected strictly {expected_num}."
                )
                logger.error(err)
                report.errors.append(err)
                report.is_valid = False

    # 3. Verify Class Names and Distribution
    class_counts = df["class_name"].value_counts().to_dict()
    report.class_counts = class_counts

    invalid_classes = set(class_counts.keys()) - set(EXPECTED_CLASSES)
    if invalid_classes:
        err = f"Manifest contains unrecognized classes: {invalid_classes}. Expected: {EXPECTED_CLASSES}"
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False

    if strict_counts:
        for cls_name, expected_num in EXPECTED_CLASS_COUNTS.items():
            actual_num = class_counts.get(cls_name, 0)
            if actual_num != expected_num:
                err = (
                    f"Class count mismatch for '{cls_name}': Found {actual_num}, "
                    f"expected strictly {expected_num}."
                )
                logger.error(err)
                report.errors.append(err)
                report.is_valid = False

    # 4. Check for duplicates in relative_path and image_hash
    report.duplicate_paths = int(df["relative_path"].duplicated().sum())
    report.duplicate_hashes = int(df["image_hash"].duplicated().sum())

    if report.duplicate_paths > 0:
        err = f"Found {report.duplicate_paths} duplicate relative paths in manifest."
        logger.error(err)
        report.errors.append(err)
        report.is_valid = False

    if report.duplicate_hashes > 0:
        # If dataset had exact duplicate removal, duplicate hashes in manifest is suspicious
        warn = (
            f"Found {report.duplicate_hashes} identical image hashes in manifest. "
            "Ensure duplicates have been properly resolved."
        )
        logger.warning(warn)
        report.warnings.append(warn)

    # 5. Check Disk Image Files (Optional/Conditional)
    resolved_root = get_dataset_root(custom_root=dataset_root)
    if check_disk_files and resolved_root.exists():
        report.dataset_root_checked = str(resolved_root)
        available = 0
        missing = 0
        for rel_path in df["relative_path"]:
            full_path = resolved_root / rel_path
            if full_path.exists() and full_path.is_file():
                available += 1
            else:
                missing += 1

        report.available_files = available
        report.missing_files = missing

        if missing > 0:
            warn = (
                f"{missing} image files from manifest were not found under {resolved_root}. "
                "Verify whether images are located in local data/raw or Google Drive."
            )
            logger.warning(warn)
            report.warnings.append(warn)
    else:
        report.warnings.append(
            f"Dataset root '{resolved_root}' does not exist on this machine. "
            "Image existence check skipped (normal during local development if images reside on Google Colab / Drive)."
        )

    if report.is_valid:
        logger.info("Manifest validation SUCCESSFUL. Manifest is intact and verified.")
    else:
        logger.error("Manifest validation FAILED with %d error(s).", len(report.errors))

    return report.is_valid, report

