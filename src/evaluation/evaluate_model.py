"""Model Evaluation Engine on Validation and Test Sets.

Usage:
    python -m src.evaluation.evaluate_model --architecture vgg16 --split test
    python -m src.evaluation.evaluate_model --architecture resnet50 --split val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np

from src.utils.logger import get_logger
from src.utils.paths import load_config, get_checkpoint_dir, get_results_dir
from src.data.dataset_loader import get_data_loaders, LABEL_MAP
from src.evaluation.metrics import compute_classification_metrics, measure_inference_latency
from src.evaluation.visualizations import plot_confusion_matrix, plot_multiclass_roc_curves

logger = get_logger(__name__)


def evaluate_architecture(
    architecture: str,
    split: str = "test",
    model_path: Optional[str | Path] = None,
    dataset_root: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
    save_artifacts: bool = True,
) -> Dict[str, Any]:
    """Run rigorous evaluation on a trained model checkpoint for a specific split.

    Args:
        architecture: Architecture name ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').
        split: 'val' or 'test'.
        model_path: Explicit path to model checkpoint (.keras).
        dataset_root: Optional dataset root directory override.
        manifest_path: Optional manifest CSV override.
        save_artifacts: If True, save figures and metric JSON files to disk.

    Returns:
        dict: Exhaustive evaluation metrics and latency statistics.
    """
    import tensorflow as tf

    config = load_config()
    chk_dir = get_checkpoint_dir(config)
    res_dir = get_results_dir(config)

    # Resolve checkpoint path
    if model_path is None:
        model_path = chk_dir / f"{architecture}_best.keras"
    else:
        model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(
            f"Checkpoint for '{architecture}' not found at {model_path}. "
            "Please ensure model has been trained before evaluation."
        )

    logger.info("Loading '%s' checkpoint from: %s", architecture, model_path)
    model = tf.keras.models.load_model(str(model_path))

    # Retrieve data loaders
    train_ds, val_ds, test_ds, meta = get_data_loaders(
        architecture=architecture,
        config=config,
        dataset_root=dataset_root,
        manifest_path=manifest_path,
    )
    target_ds = test_ds if split == "test" else val_ds

    logger.info("Evaluating '%s' on '%s' split (%d batches)...", architecture, split, len(target_ds))

    y_true_list = []
    y_pred_probs_list = []

    for images, labels in target_ds:
        probs = model(images, training=False)
        y_true_list.append(labels.numpy())
        y_pred_probs_list.append(probs.numpy())

    y_true = np.concatenate(y_true_list, axis=0)
    y_pred_probs = np.concatenate(y_pred_probs_list, axis=0)

    # Compute complete classification metrics
    class_names = list(LABEL_MAP.keys())
    metrics = compute_classification_metrics(y_true, y_pred_probs, class_names=class_names)
    metrics["architecture"] = architecture
    metrics["split"] = split
    metrics["checkpoint_evaluated"] = str(model_path)

    # Measure latency on single sample
    sample_batch = np.zeros((1, 224, 224, 3), dtype=np.float32)
    latency_stats = measure_inference_latency(model, sample_batch)
    metrics["latency"] = latency_stats

    logger.info(
        "Evaluation Results (%s - %s):\n"
        "  • Accuracy:        %.4f\n"
        "  • Macro F1-Score:  %.4f\n"
        "  • Macro Precision: %.4f\n"
        "  • Macro Recall:    %.4f\n"
        "  • ROC-AUC (OvR):   %s\n"
        "  • Mean Latency:    %.2f ms/sample (%.1f FPS)",
        architecture.upper(),
        split.upper(),
        metrics["accuracy"],
        metrics["macro_f1"],
        metrics["macro_precision"],
        metrics["macro_recall"],
        f"{metrics['roc_auc_macro']:.4f}" if metrics["roc_auc_macro"] is not None else "N/A",
        latency_stats["mean_latency_ms"],
        latency_stats["throughput_fps"],
    )

    if save_artifacts:
        # Save JSON metrics
        json_path = res_dir / "metrics" / f"{architecture}_{split}_metrics.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        logger.info("Saved evaluation metrics JSON: %s", json_path)

        # Plot and save Confusion Matrix
        cm_path = res_dir / "figures" / f"{architecture}_{split}_confusion_matrix.png"
        plot_confusion_matrix(
            cm=np.array(metrics["confusion_matrix"]),
            class_names=class_names,
            architecture=architecture,
            save_path=cm_path,
        )

        # Plot and save ROC Curves
        roc_path = res_dir / "figures" / f"{architecture}_{split}_roc_curves.png"
        plot_multiclass_roc_curves(
            y_true=y_true,
            y_pred_probs=y_pred_probs,
            architecture=architecture,
            class_names=class_names,
            save_path=roc_path,
        )

    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a trained Kidney CT model.")
    parser.add_argument(
        "--architecture",
        type=str,
        required=True,
        choices=["vgg16", "resnet50", "densenet121", "efficientnetb0"],
        help="Target architecture.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=["val", "test"],
        help="Data partition to evaluate on.",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to .keras model checkpoint.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate_architecture(
        architecture=args.architecture,
        split=args.split,
        model_path=args.model_path,
    )
