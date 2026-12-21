"""Data Augmentation Module for Kidney CT Scans.

Medical Imaging Considerations:
1. Horizontal Flip:
   - Kidneys are bilateral organs (left and right flank).
   - Horizontal mirroring simulates either kidney and is medically valid.
2. Vertical Flip (DISABLED):
   - In standard axial CT slices, anterior (anterior abdominal wall) is at the top
     and posterior (spine / vertebral column) is at the bottom.
   - Vertical flipping introduces biologically impossible anatomical orientations.
3. Subtle Rotation (+/- 10 degrees):
   - Simulates minor patient posture variation or pelvic tilt on the CT scanner bed.
4. Subtle Zoom & Translation:
   - Simulates slight variation in reconstruction Field of View (FOV) and patient centering.
5. STRICT RULE:
   - Augmentation is applied ONLY during training.
   - NEVER apply augmentation to validation or test datasets.
"""

from __future__ import annotations

from typing import Any, Dict, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


def create_augmentation_pipeline(
    config: Optional[Dict[str, Any]] = None,
    seed: int = 42,
):
    """Build a Keras Sequential data augmentation pipeline for Kidney CT scans.

    Args:
        config: Optional configuration dictionary containing augmentation settings.
        seed: Random seed for deterministic augmentation.

    Returns:
        tf.keras.Sequential or None (if TensorFlow is not available).
    """
    try:
        import tensorflow as tf
        from tensorflow.keras import layers

        aug_cfg = config.get("augmentation", {}) if config else {}

        h_flip = aug_cfg.get("horizontal_flip", True)
        rot_factor = aug_cfg.get("rotation_factor", 0.03)  # ~10.8 degrees
        zoom_factor = tuple(aug_cfg.get("zoom_factor", [-0.05, 0.05]))
        trans_factor = aug_cfg.get("translation_factor", 0.03)

        aug_layers = []

        if h_flip:
            aug_layers.append(layers.RandomFlip("horizontal", seed=seed))

        if rot_factor > 0:
            aug_layers.append(
                layers.RandomRotation(
                    factor=rot_factor,
                    fill_mode="constant",
                    fill_value=0.0,
                    seed=seed,
                )
            )

        if zoom_factor:
            aug_layers.append(
                layers.RandomZoom(
                    height_factor=zoom_factor,
                    width_factor=zoom_factor,
                    fill_mode="constant",
                    fill_value=0.0,
                    seed=seed,
                )
            )

        if trans_factor > 0:
            aug_layers.append(
                layers.RandomTranslation(
                    height_factor=trans_factor,
                    width_factor=trans_factor,
                    fill_mode="constant",
                    fill_value=0.0,
                    seed=seed,
                )
            )

        pipeline = tf.keras.Sequential(aug_layers, name="kidney_ct_augmentation")
        logger.info(
            "Created Kidney CT data augmentation pipeline with %d layers.",
            len(aug_layers),
        )
        return pipeline

    except ImportError:
        logger.warning(
            "TensorFlow is not installed in the local environment. "
            "Data augmentation pipeline cannot be compiled locally."
        )
        return None

