"""Command-Line Interface to Train a Single Architecture.

Usage:
    python -m src.training.train_model --architecture vgg16
    python -m src.training.train_model --architecture resnet50
    python -m src.training.train_model --architecture densenet121
    python -m src.training.train_model --architecture efficientnetb0
"""

from __future__ import annotations

import argparse
import sys
from src.utils.logger import get_logger
from src.training.trainer import ModelTrainer

logger = get_logger(__name__)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a CNN architecture on Kidney CT dataset using Two-Stage Transfer Learning."
    )
    parser.add_argument(
        "--architecture",
        type=str,
        required=True,
        choices=["vgg16", "resnet50", "densenet121", "efficientnetb0"],
        help="Target architecture to train.",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to custom config.yaml.",
    )
    parser.add_argument(
        "--dataset_root",
        type=str,
        default=None,
        help="Path to raw image dataset directory.",
    )
    parser.add_argument(
        "--manifest_path",
        type=str,
        default=None,
        help="Path to dataset_manifest.csv.",
    )
    parser.add_argument(
        "--checkpoint_dir",
        type=str,
        default=None,
        help="Path to directory for saving model checkpoints.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("Initializing trainer for: %s", args.architecture)

    trainer = ModelTrainer(
        architecture=args.architecture,
        dataset_root=args.dataset_root,
        manifest_path=args.manifest_path,
        checkpoint_dir=args.checkpoint_dir,
    )

    try:
        summary = trainer.run_training()
        logger.info(
            "Training successfully completed for %s!\n"
            "Final Validation Accuracy: %.4f | Best Validation Loss: %.4f",
            args.architecture,
            summary["final_metrics"]["val_accuracy"],
            summary["best_val_loss"],
        )
    except Exception as e:
        logger.exception("Training failed for %s with error: %s", args.architecture, str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
