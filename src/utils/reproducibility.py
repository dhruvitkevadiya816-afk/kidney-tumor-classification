"""Reproducibility Utilities for Research Integrity.

Ensures deterministic execution across Python, NumPy, and TensorFlow
to guarantee reproducible splits, weight initializations, and augmentations.
"""

from __future__ import annotations

import os
import random
from typing import Optional
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)


def set_seed(seed: int = 42, deterministic_tf: bool = False) -> None:
    """Set random seeds across Python, NumPy, and TensorFlow.

    Args:
        seed: The integer seed value (default: 42).
        deterministic_tf: Whether to enforce deterministic TensorFlow ops.
                          Note: Some CUDA GPU operations may run slightly slower
                          or lack deterministic implementations when set to True.
    """
    logger.info("Setting global random seed: %d", seed)

    # 1. Python built-in random
    random.seed(seed)

    # 2. Python hash seed
    os.environ["PYTHONHASHSEED"] = str(seed)

    # 3. NumPy
    np.random.seed(seed)

    # 4. TensorFlow (if installed)
    try:
        import tensorflow as tf

        tf.random.set_seed(seed)
        logger.info("TensorFlow random seed set to %d", seed)

        if deterministic_tf:
            try:
                tf.config.experimental.enable_op_determinism()
                logger.info("TensorFlow operational determinism enabled.")
            except Exception as e:
                logger.warning(
                    "Could not enable TensorFlow op determinism: %s", str(e)
                )
    except ImportError:
        logger.info(
            "TensorFlow is not installed in the local environment. "
            "Seed set for Python and NumPy only."
        )

