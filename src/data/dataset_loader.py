"""Shared TensorFlow Data Pipeline for Multi-Model Kidney CT Classification.

This module builds a reusable, high-performance tf.data pipeline
feeding all four architectures from the single verified dataset manifest.

Key Requirements:
- Strictly reads from existing CSV manifest.
- Maps classes to integer targets: Normal=0, Cyst=1, Tumor=2, Stone=3.
- Resizes CT images to 224x224 RGB float32 tensors.
- Applies architecture-specific preprocessing (e.g., ImageNet zero-centering or scaling).
- Avoids double-normalization on EfficientNet.
- Shuffles and augments ONLY the training set.
- Never augments validation or test sets.
- Uses tf.data.AUTOTUNE for parallel I/O and GPU prefetching.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import get_manifest_path, get_dataset_root, load_config
from src.data.validation import normalize_split_name
from src.data.preprocessing import get_tf_preprocessor
from src.data.augmentation import create_augmentation_pipeline

logger = get_logger(__name__)

# Fixed academic class mapping across all models
LABEL_MAP = {
    "Normal": 0,
    "Cyst": 1,
    "Tumor": 2,
    "Stone": 3,
}

INV_LABEL_MAP = {v: k for k, v in LABEL_MAP.items()}


def load_manifest_records(
    manifest_path: Optional[str | Path] = None,
    split: Optional[str] = None,
    dataset_root: Optional[str | Path] = None,
) -> Tuple[List[str], List[int], pd.DataFrame]:
    """Extract file paths and numeric labels from the verified manifest.

    Args:
        manifest_path: Path to dataset_manifest.csv.
        split: Optional filter for 'train', 'val', or 'test'.
        dataset_root: Root directory where image files are stored.

    Returns:
        tuple[list[str], list[int], pd.DataFrame]:
            (resolved_image_paths, integer_labels, filtered_dataframe)
    """
    resolved_manifest = get_manifest_path(custom_path=manifest_path)
    resolved_root = get_dataset_root(custom_root=dataset_root)

    if not resolved_manifest.exists():
        raise FileNotFoundError(
            f"Dataset manifest not found at: {resolved_manifest}. "
            "Please ensure data/splits/dataset_manifest.csv exists."
        )

    df = pd.read_csv(resolved_manifest)
    df["split_normalized"] = df["split"].apply(normalize_split_name)

    if split:
        norm_split = normalize_split_name(split)
        df_filtered = df[df["split_normalized"] == norm_split].copy()
        if len(df_filtered) == 0:
            raise ValueError(
                f"No records found for split '{split}' in manifest. "
                f"Available splits: {df['split_normalized'].unique().tolist()}"
            )
    else:
        df_filtered = df.copy()

    # Map class names to fixed integer labels
    if "class_name" not in df_filtered.columns:
        raise KeyError("Manifest missing required 'class_name' column.")

    df_filtered["label"] = df_filtered["class_name"].map(LABEL_MAP)
    if df_filtered["label"].isnull().any():
        unmapped = df_filtered[df_filtered["label"].isnull()]["class_name"].unique()
        raise ValueError(
            f"Unrecognized class names in manifest: {unmapped}. Expected: {list(LABEL_MAP.keys())}"
        )

    # Resolve full absolute file paths
    full_paths = [
        str(resolved_root / str(rel_path).lstrip("/\\"))
        for rel_path in df_filtered["relative_path"]
    ]
    labels = df_filtered["label"].astype(int).tolist()

    return full_paths, labels, df_filtered


def build_tf_dataset(
    image_paths: List[str],
    labels: List[int],
    architecture: str,
    target_size: Tuple[int, int] = (224, 224),
    batch_size: int = 16,
    is_training: bool = False,
    augmentation_pipeline: Optional[Any] = None,
    shuffle_buffer: int = 1024,
    seed: int = 42,
):
    """Create a high-performance tf.data.Dataset pipeline.

    Args:
        image_paths: List of string file paths.
        labels: List of integer class labels.
        architecture: Target architecture name ('vgg16', 'resnet50', etc.)
        target_size: (height, width) tuple (default: 224, 224).
        batch_size: Batch size (default: 16).
        is_training: Whether dataset is for training (enables shuffle and augmentation).
        augmentation_pipeline: Optional Keras augmentation sequential model.
        shuffle_buffer: Number of records in shuffle buffer.
        seed: Random seed for shuffling.

    Returns:
        tf.data.Dataset: Configured dataset pipeline.
    """
    import tensorflow as tf

    preprocessor = get_tf_preprocessor(architecture)

    def _read_and_decode(file_path: tf.Tensor, label: tf.Tensor):
        # 1. Read raw byte string from disk
        raw_bytes = tf.io.read_file(file_path)
        # 2. Decode JPEG/PNG image ensuring 3 channels (RGB)
        img = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
        # 3. Ensure static shape metadata for downstream graph ops
        img.set_shape([None, None, 3])
        # 4. Resize to target dimension (224, 224)
        img = tf.image.resize(
            img,
            size=target_size,
            method=tf.image.ResizeMethod.BILINEAR,
        )
        # 5. Cast to float32 (Pixel range remains [0.0, 255.0])
        img = tf.cast(img, tf.float32)
        return img, label

    def _apply_augmentation(img: tf.Tensor, label: tf.Tensor):
        if augmentation_pipeline is not None:
            img = augmentation_pipeline(img, training=True)
        return img, label

    def _apply_model_preprocessing(img: tf.Tensor, label: tf.Tensor):
        # Model-specific preprocessing (e.g. VGG/ResNet zero-centering or DenseNet normalization)
        img = preprocessor(img)
        return img, label

    # Convert python lists to tensor slices
    dataset = tf.data.Dataset.from_tensor_slices((image_paths, labels))

    if is_training:
        # Shuffle path strings before disk reads to randomize I/O access
        dataset = dataset.shuffle(
            buffer_size=min(len(image_paths), shuffle_buffer),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    # Parallel image decoding and resizing
    dataset = dataset.map(
        _read_and_decode,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Apply data augmentation ONLY to training split
    if is_training and augmentation_pipeline is not None:
        dataset = dataset.map(
            _apply_augmentation,
            num_parallel_calls=tf.data.AUTOTUNE,
        )

    # Apply model-specific preprocessing (consistent across train, val, and test)
    dataset = dataset.map(
        _apply_model_preprocessing,
        num_parallel_calls=tf.data.AUTOTUNE,
    )

    # Batching and prefetching
    dataset = dataset.batch(batch_size, drop_remainder=False)
    dataset = dataset.prefetch(buffer_size=tf.data.AUTOTUNE)

    return dataset


def get_data_loaders(
    architecture: str,
    config: Optional[Dict[str, Any]] = None,
    dataset_root: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
) -> Tuple[Any, Any, Any, Dict[str, Any]]:
    """Build train, validation, and test data loaders for a specific architecture.

    Args:
        architecture: Target CNN architecture ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').
        config: Optional configuration dictionary.
        dataset_root: Optional override for dataset root directory.
        manifest_path: Optional override for manifest CSV file.

    Returns:
        tuple: (train_dataset, val_dataset, test_dataset, metadata)
    """
    if config is None:
        config = load_config()

    pipe_cfg = config.get("pipeline", {})
    batch_size = pipe_cfg.get("batch_size", 16)
    target_size = tuple(pipe_cfg.get("image_size", [224, 224]))
    shuffle_buffer = pipe_cfg.get("shuffle_buffer_size", 1024)
    seed = pipe_cfg.get("seed", 42)

    logger.info(
        "Configuring data pipeline for '%s' (batch_size=%d, target_size=%s)...",
        architecture,
        batch_size,
        target_size,
    )

    # Load splits from manifest
    train_paths, train_labels, df_train = load_manifest_records(
        manifest_path=manifest_path,
        split="train",
        dataset_root=dataset_root,
    )
    val_paths, val_labels, df_val = load_manifest_records(
        manifest_path=manifest_path,
        split="val",
        dataset_root=dataset_root,
    )
    test_paths, test_labels, df_test = load_manifest_records(
        manifest_path=manifest_path,
        split="test",
        dataset_root=dataset_root,
    )

    # Build augmentation pipeline for training only
    aug_pipeline = create_augmentation_pipeline(config=config, seed=seed)

    train_ds = build_tf_dataset(
        image_paths=train_paths,
        labels=train_labels,
        architecture=architecture,
        target_size=target_size,
        batch_size=batch_size,
        is_training=True,
        augmentation_pipeline=aug_pipeline,
        shuffle_buffer=shuffle_buffer,
        seed=seed,
    )

    val_ds = build_tf_dataset(
        image_paths=val_paths,
        labels=val_labels,
        architecture=architecture,
        target_size=target_size,
        batch_size=batch_size,
        is_training=False,
        augmentation_pipeline=None,
    )

    test_ds = build_tf_dataset(
        image_paths=test_paths,
        labels=test_labels,
        architecture=architecture,
        target_size=target_size,
        batch_size=batch_size,
        is_training=False,
        augmentation_pipeline=None,
    )

    metadata = {
        "architecture": architecture,
        "batch_size": batch_size,
        "image_size": target_size,
        "train_samples": len(train_paths),
        "val_samples": len(val_paths),
        "test_samples": len(test_paths),
        "train_steps": (len(train_paths) + batch_size - 1) // batch_size,
        "val_steps": (len(val_paths) + batch_size - 1) // batch_size,
        "test_steps": (len(test_paths) + batch_size - 1) // batch_size,
        "class_mapping": LABEL_MAP,
    }

    logger.info(
        "Data pipeline configured successfully. Train: %d, Val: %d, Test: %d samples.",
        metadata["train_samples"],
        metadata["val_samples"],
        metadata["test_samples"],
    )

    return train_ds, val_ds, test_ds, metadata

