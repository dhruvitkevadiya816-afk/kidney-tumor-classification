"""Sequential Training Script for All Four Architectures.

Usage:
    python -m src.training.train_all
    python -m src.training.train_all --architectures vgg16 resnet50
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import List
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import get_results_dir
from src.training.trainer import ModelTrainer

logger = get_logger(__name__)

ALL_ARCHITECTURES = ["vgg16", "resnet50", "densenet121", "efficientnetb0"]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Sequentially train all four architectures on the Kidney CT dataset."
    )
    parser.add_argument(
        "--architectures",
        nargs="+",
        default=ALL_ARCHITECTURES,
        choices=ALL_ARCHITECTURES,
        help="List of architectures to train in sequence.",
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
    return parser.parse_args()


def main():
    args = parse_args()
    logger.info("Starting sequential training for: %s", args.architectures)

    overall_start = time.time()
    results = []

    for idx, arch in enumerate(args.architectures, start=1):
        logger.info(
            "\n"
            "===========================================================\n"
            "  BENCHMARK PROGRESS [%d/%d]: TRAINING %s\n"
            "===========================================================",
            idx,
            len(args.architectures),
            arch.upper(),
        )

        try:
            trainer = ModelTrainer(
                architecture=arch,
                dataset_root=args.dataset_root,
                manifest_path=args.manifest_path,
            )
            summary = trainer.run_training()

            results.append({
                "architecture": arch,
                "status": "SUCCESS",
                "training_duration_min": summary["training_duration_minutes"],
                "total_params": summary["parameters"]["total"],
                "trainable_params_stage2": summary["parameters"]["trainable_stage2"],
                "best_val_loss": summary["best_val_loss"],
                "best_val_accuracy": summary["best_val_accuracy"],
            })

        except Exception as e:
            logger.exception("Failed training for %s: %s", arch, str(e))
            results.append({
                "architecture": arch,
                "status": f"FAILED ({str(e)})",
                "training_duration_min": 0,
                "total_params": 0,
                "trainable_params_stage2": 0,
                "best_val_loss": None,
                "best_val_accuracy": None,
            })

    total_time_min = (time.time() - overall_start) / 60.0
    summary_df = pd.DataFrame(results)

    # Save training benchmark table
    results_dir = get_results_dir()
    summary_path = results_dir / "metrics" / "training_summary_all_models.csv"
    summary_df.to_csv(summary_path, index=False)

    logger.info(
        "\n"
        "===========================================================\n"
        "          ALL ARCHITECTURES TRAINING COMPLETE              \n"
        "===========================================================\n"
        "Total Elapsed Time: %.2f minutes\n\n%s\n"
        "Benchmark summary written to: %s",
        total_time_min,
        summary_df.to_string(index=False),
        summary_path,
    )


if __name__ == "__main__":
    main()
