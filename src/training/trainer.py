"""Two-Stage Model Trainer for Kidney CT Classification.

Academic Two-Stage Transfer Learning Protocol:
----------------------------------------------
Stage 1: Feature Extraction / Head Training
- The pretrained backbone (ImageNet) is completely frozen (weights untrainable).
- Only the newly added classification head (GlobalAveragePooling, Dropout, Dense) is trained.
- Optimizer: Adam (lr = 1e-3 / 0.001).
- Purpose: Prevent massive initial classification error gradients from destroying
  the rich, general feature representations learned by the backbone on ImageNet.

Stage 2: Fine-Tuning
- Selected deeper layers of the backbone are unfrozen (e.g., top residual/dense/MBConv blocks).
- BatchNormalization layers are strictly kept frozen (inference mode) to preserve
  running mean/variance statistics and avoid destabilizing small-batch CT training.
- Optimizer: Adam with a much smaller learning rate (lr = 1e-4 / 0.0001 or 1e-5).
- Purpose: Gently adapt high-level visual representations to the kidney CT domain
  (identifying cysts, tumors, stones, vs normal renal parenchyma).

GPU Memory Management:
- Enforces garbage collection (`gc.collect()`) and `tf.keras.backend.clear_session()`
  between stages and training runs to guarantee 100% stability on Tesla T4 GPUs (15 GB).
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import (
    load_config,
    get_checkpoint_dir,
    get_dataset_root,
    get_manifest_path,
)
from src.utils.reproducibility import set_seed
from src.data.dataset_loader import get_data_loaders
from src.models.model_factory import (
    build_model,
    configure_stage,
    compile_model,
    get_model_parameter_counts,
)
from src.training.callbacks import get_training_callbacks

logger = get_logger(__name__)


class ModelTrainer:
    """Manages the full two-stage training lifecycle for a single CNN architecture."""

    def __init__(
        self,
        architecture: str,
        config: Optional[Dict[str, Any]] = None,
        dataset_root: Optional[str | Path] = None,
        manifest_path: Optional[str | Path] = None,
        checkpoint_dir: Optional[str | Path] = None,
    ):
        """Initialize trainer.

        Args:
            architecture: Target model ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').
            config: Optional configuration dictionary.
            dataset_root: Optional dataset root directory override.
            manifest_path: Optional manifest CSV override.
            checkpoint_dir: Optional checkpoints directory override.
        """
        self.architecture = architecture.strip().lower()
        self.config = config or load_config()
        self.dataset_root = dataset_root
        self.manifest_path = manifest_path
        self.checkpoint_dir = get_checkpoint_dir(self.config, custom_dir=checkpoint_dir)

        # Ensure seed is set before graph initialization
        seed = self.config.get("project", {}).get("seed", 42)
        set_seed(seed)

        self.model = None
        self.history_stage1 = None
        self.history_stage2 = None
        self.total_training_duration = 0.0

    def run_training(self) -> Dict[str, Any]:
        """Execute Stage 1 and Stage 2 training pipeline sequentially.

        Returns:
            dict: Summary report containing epochs trained, parameter counts,
                  and final loss/accuracy metrics.
        """
        import tensorflow as tf

        logger.info(
            "===========================================================\n"
            "   STARTING TWO-STAGE TRAINING: %s\n"
            "===========================================================",
            self.architecture.upper(),
        )
        overall_start_time = time.time()

        # 1. Build tf.data datasets
        train_ds, val_ds, test_ds, meta = get_data_loaders(
            architecture=self.architecture,
            config=self.config,
            dataset_root=self.dataset_root,
            manifest_path=self.manifest_path,
        )

        # 2. Build Model (Stage 1: Backbone frozen)
        self.model = build_model(
            architecture=self.architecture,
            config=self.config,
            freeze_backbone=True,
            weights="imagenet",
        )
        params_s1 = get_model_parameter_counts(self.model)
        logger.info(
            "Model: %s | Total Params: %d | Trainable (Head): %d | Non-trainable: %d",
            self.architecture,
            params_s1["total_params"],
            params_s1["trainable_params"],
            params_s1["non_trainable_params"],
        )

        # -------------------------------------------------------------
        # STAGE 1: Head Training (Feature Extractor Frozen)
        # -------------------------------------------------------------
        stage1_cfg = self.config.get("models", {}).get("stage1", {})
        epochs_s1 = stage1_cfg.get("epochs", 15)
        lr_s1 = stage1_cfg.get("learning_rate", 0.001)

        self.model = compile_model(
            model=self.model,
            learning_rate=lr_s1,
            optimizer_name=stage1_cfg.get("optimizer", "adam"),
        )
        callbacks_s1 = get_training_callbacks(
            architecture=self.architecture,
            checkpoint_dir=self.checkpoint_dir,
            config=self.config,
            stage=1,
        )

        logger.info(">>> Beginning Stage 1 Training (Epochs: %d, LR: %g)...", epochs_s1, lr_s1)
        self.history_stage1 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=epochs_s1,
            callbacks=callbacks_s1,
            verbose=1,
        )

        # -------------------------------------------------------------
        # STAGE 2: Fine-Tuning (Unfreeze Deeper Layers)
        # -------------------------------------------------------------
        stage2_cfg = self.config.get("models", {}).get("stage2", {})
        epochs_s2 = stage2_cfg.get("epochs", 25)
        lr_s2 = stage2_cfg.get("learning_rate", 0.0001)

        logger.info(">>> Configuring Stage 2 Fine-Tuning...")
        self.model = configure_stage(
            model=self.model,
            architecture=self.architecture,
            stage=2,
            config=self.config,
        )
        params_s2 = get_model_parameter_counts(self.model)
        logger.info(
            "Stage 2 Trainable Params: %d (increased from %d)",
            params_s2["trainable_params"],
            params_s1["trainable_params"],
        )

        self.model = compile_model(
            model=self.model,
            learning_rate=lr_s2,
            optimizer_name=stage2_cfg.get("optimizer", "adam"),
        )
        callbacks_s2 = get_training_callbacks(
            architecture=self.architecture,
            checkpoint_dir=self.checkpoint_dir,
            config=self.config,
            stage=2,
        )

        # Offset initial epoch so tensorboard / charts continue seamlessly
        initial_epoch_s2 = len(self.history_stage1.epoch)
        total_epochs = initial_epoch_s2 + epochs_s2

        logger.info(
            ">>> Beginning Stage 2 Training (Epochs: %d to %d, LR: %g)...",
            initial_epoch_s2,
            total_epochs,
            lr_s2,
        )
        self.history_stage2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=total_epochs,
            initial_epoch=initial_epoch_s2,
            callbacks=callbacks_s2,
            verbose=1,
        )

        self.total_training_duration = time.time() - overall_start_time
        logger.info(
            "Training completed for %s in %.2f minutes (%.2f seconds).",
            self.architecture,
            self.total_training_duration / 60.0,
            self.total_training_duration,
        )

        # Save final model state
        final_model_path = self.checkpoint_dir / f"{self.architecture}_final.keras"
        self.model.save(str(final_model_path))
        logger.info("Saved final model to: %s", final_model_path)

        # Consolidate and export training history
        summary = self._save_training_summary(meta, params_s1, params_s2)

        # Clean GPU memory explicitly
        self._clear_gpu_memory()

        return summary

    def _save_training_summary(
        self,
        metadata: Dict[str, Any],
        params_s1: Dict[str, int],
        params_s2: Dict[str, int],
    ) -> Dict[str, Any]:
        """Combine Stage 1 & Stage 2 history into unified JSON and CSV artifacts."""
        h1 = self.history_stage1.history if self.history_stage1 else {}
        h2 = self.history_stage2.history if self.history_stage2 else {}

        # Combine histories
        combined_history = {}
        for key in set(list(h1.keys()) + list(h2.keys())):
            vals_s1 = [float(v) for v in h1.get(key, [])]
            vals_s2 = [float(v) for v in h2.get(key, [])]
            combined_history[key] = vals_s1 + vals_s2

        # Save to CSV
        history_df = pd.DataFrame(combined_history)
        history_df["epoch"] = range(1, len(history_df) + 1)
        csv_history_path = self.checkpoint_dir / f"{self.architecture}_combined_history.csv"
        history_df.to_csv(csv_history_path, index=False)

        summary = {
            "architecture": self.architecture,
            "total_epochs": len(history_df),
            "stage1_epochs": len(self.history_stage1.epoch) if self.history_stage1 else 0,
            "stage2_epochs": len(self.history_stage2.epoch) if self.history_stage2 else 0,
            "training_duration_seconds": round(self.total_training_duration, 2),
            "training_duration_minutes": round(self.total_training_duration / 60.0, 2),
            "parameters": {
                "total": params_s2["total_params"],
                "trainable_stage1": params_s1["trainable_params"],
                "trainable_stage2": params_s2["trainable_params"],
                "non_trainable": params_s2["non_trainable_params"],
            },
            "final_metrics": {
                "loss": float(history_df["loss"].iloc[-1]) if "loss" in history_df else None,
                "accuracy": float(history_df["accuracy"].iloc[-1]) if "accuracy" in history_df else None,
                "val_loss": float(history_df["val_loss"].iloc[-1]) if "val_loss" in history_df else None,
                "val_accuracy": float(history_df["val_accuracy"].iloc[-1]) if "val_accuracy" in history_df else None,
            },
            "best_val_loss": float(history_df["val_loss"].min()) if "val_loss" in history_df else None,
            "best_val_accuracy": float(history_df["val_accuracy"].max()) if "val_accuracy" in history_df else None,
            "checkpoint_paths": {
                "best_model": str(self.checkpoint_dir / f"{self.architecture}_best.keras"),
                "final_model": str(self.checkpoint_dir / f"{self.architecture}_final.keras"),
                "history_csv": str(csv_history_path),
            },
        }

        json_summary_path = self.checkpoint_dir / f"{self.architecture}_training_summary.json"
        with open(json_summary_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)

        logger.info("Saved training summary to: %s", json_summary_path)
        return summary

    def _clear_gpu_memory(self):
        """Clear Keras computational graph and free Python memory."""
        try:
            import tensorflow as tf

            tf.keras.backend.clear_session()
        except Exception:
            pass
        gc.collect()
        logger.info("GPU session cleared and garbage collection complete.")
