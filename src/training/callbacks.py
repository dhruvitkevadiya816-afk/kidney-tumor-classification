"""Training Callbacks Module.

Provides standard Keras callbacks for training stability, early stopping,
learning rate scheduling, model checkpointing, and duration logging.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from src.utils.logger import get_logger

logger = get_logger(__name__)


def get_training_callbacks(
    architecture: str,
    checkpoint_dir: Path,
    config: Optional[Dict[str, Any]] = None,
    stage: int = 1,
):
    """Build a comprehensive list of Keras training callbacks.

    Includes:
    1. ModelCheckpoint: Saves the best model checkpoint based on val_loss.
    2. EarlyStopping: Prevents overfitting by terminating when val_loss plateaus.
    3. ReduceLROnPlateau: Decays learning rate when validation loss stops improving.
    4. CSVLogger: Persists epoch-by-epoch loss and metrics to CSV for plotting.

    Args:
        architecture: Name of model architecture.
        checkpoint_dir: Target directory to save checkpoints and logs.
        config: Optional configuration dictionary.
        stage: Training stage (1 = Head training, 2 = Fine-tuning).

    Returns:
        list: Configured Keras Callback instances.
    """
    import tensorflow as tf
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
        CSVLogger,
        Callback,
    )

    cb_cfg = config.get("callbacks", {}) if config else {}
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # 1. Model Checkpoint
    checkpoint_path = checkpoint_dir / f"{architecture}_best_stage{stage}.keras"
    best_overall_path = checkpoint_dir / f"{architecture}_best.keras"

    chk_cfg = cb_cfg.get("model_checkpoint", {})
    checkpoint_callback = ModelCheckpoint(
        filepath=str(best_overall_path),
        monitor=chk_cfg.get("monitor", "val_loss"),
        save_best_only=chk_cfg.get("save_best_only", True),
        mode=chk_cfg.get("mode", "min"),
        verbose=1,
    )

    # 2. Early Stopping
    es_cfg = cb_cfg.get("early_stopping", {})
    early_stopping_callback = EarlyStopping(
        monitor=es_cfg.get("monitor", "val_loss"),
        patience=es_cfg.get("patience", 7),
        restore_best_weights=es_cfg.get("restore_best_weights", True),
        mode=es_cfg.get("mode", "min"),
        verbose=1,
    )

    # 3. Learning Rate Scheduler
    lr_cfg = cb_cfg.get("reduce_lr", {})
    reduce_lr_callback = ReduceLROnPlateau(
        monitor=lr_cfg.get("monitor", "val_loss"),
        factor=lr_cfg.get("factor", 0.2),
        patience=lr_cfg.get("patience", 3),
        min_lr=float(lr_cfg.get("min_lr", 1e-6)),
        mode=lr_cfg.get("mode", "min"),
        verbose=1,
    )

    # 4. CSV Logger
    csv_log_path = checkpoint_dir / f"{architecture}_history_stage{stage}.csv"
    csv_logger = CSVLogger(filename=str(csv_log_path), append=True)

    # 5. Timing Callback
    class EpochTimerCallback(Callback):
        def on_train_begin(self, logs=None):
            self.train_start_time = time.time()

        def on_train_end(self, logs=None):
            self.total_duration = time.time() - self.train_start_time
            logger.info(
                "Training for '%s' (Stage %d) finished in %.2f seconds.",
                architecture,
                stage,
                self.total_duration,
            )

    timer_callback = EpochTimerCallback()

    return [
        checkpoint_callback,
        early_stopping_callback,
        reduce_lr_callback,
        csv_logger,
        timer_callback,
    ]

