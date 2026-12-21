"""Cross-Architecture Model Comparison and Champion Selection Module.

Academic Model Selection Protocol:
1. All four candidate models (VGG16, ResNet50, DenseNet121, EfficientNetB0)
   are first evaluated on the untouched Validation set.
2. The best-performing architecture is identified based on Validation Macro F1-Score:
   $$\text{Champion} = \arg\max_{m \in \mathcal{M}} \text{Macro-F1}_{\text{val}}(m)$$
3. The final comparative evaluation is conducted on the held-out Test set.
4. Generates:
   - Summary CSV: `results/metrics/model_comparison_table.csv`
   - Champion JSON: `results/metrics/champion_model.json`
   - Comparison Figures: `results/figures/model_comparison_bar.png`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from src.utils.logger import get_logger
from src.utils.paths import load_config, get_checkpoint_dir, get_results_dir
from src.evaluation.evaluate_model import evaluate_architecture
from src.evaluation.visualizations import plot_model_comparison_bar

logger = get_logger(__name__)

ARCHITECTURES = ["vgg16", "resnet50", "densenet121", "efficientnetb0"]


def compare_all_models(
    architectures: Optional[List[str]] = None,
    dataset_root: Optional[str | Path] = None,
    manifest_path: Optional[str | Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Execute model comparison across all architectures.

    Args:
        architectures: List of models to evaluate (defaults to all 4).
        dataset_root: Optional dataset root override.
        manifest_path: Optional manifest CSV override.

    Returns:
        tuple[pd.DataFrame, dict]: Comparison summary DataFrame and champion report dict.
    """
    if architectures is None:
        architectures = ARCHITECTURES

    config = load_config()
    res_dir = get_results_dir(config)
    chk_dir = get_checkpoint_dir(config)

    logger.info("Starting model comparison for: %s", architectures)

    val_records = []
    test_records = []

    # 1. Evaluate on Validation Set to determine Champion
    logger.info("--- PHASE A: VALIDATION SET EVALUATION FOR MODEL SELECTION ---")
    for arch in architectures:
        checkpoint = chk_dir / f"{arch}_best.keras"
        if not checkpoint.exists():
            logger.warning("Checkpoint for '%s' not found at %s. Skipping.", arch, checkpoint)
            continue

        metrics_val = evaluate_architecture(
            architecture=arch,
            split="val",
            model_path=checkpoint,
            dataset_root=dataset_root,
            manifest_path=manifest_path,
        )
        val_records.append({
            "architecture": arch,
            "accuracy": metrics_val["accuracy"],
            "macro_f1": metrics_val["macro_f1"],
            "macro_precision": metrics_val["macro_precision"],
            "macro_recall": metrics_val["macro_recall"],
            "roc_auc_macro": metrics_val["roc_auc_macro"],
            "latency_ms": metrics_val["latency"]["mean_latency_ms"],
        })

    if not val_records:
        raise RuntimeError("No trained checkpoints found to evaluate. Run training first.")

    val_df = pd.DataFrame(val_records)
    val_df = val_df.sort_values(by="macro_f1", ascending=False).reset_index(drop=True)

    champion_arch = val_df.iloc[0]["architecture"]
    champion_f1 = val_df.iloc[0]["macro_f1"]
    logger.info(
        "=== CHAMPION SELECTED BY VALIDATION MACRO F1 ==="
        "\nWinner: %s (Validation Macro F1: %.4f)",
        champion_arch.upper(),
        champion_f1,
    )

    # 2. Evaluate all available models on the Held-Out Test Set
    logger.info("--- PHASE B: HELD-OUT TEST SET EVALUATION ---")
    for arch in architectures:
        checkpoint = chk_dir / f"{arch}_best.keras"
        if not checkpoint.exists():
            continue

        metrics_test = evaluate_architecture(
            architecture=arch,
            split="test",
            model_path=checkpoint,
            dataset_root=dataset_root,
            manifest_path=manifest_path,
        )
        test_records.append({
            "architecture": arch,
            "accuracy": metrics_test["accuracy"],
            "macro_f1": metrics_test["macro_f1"],
            "macro_precision": metrics_test["macro_precision"],
            "macro_recall": metrics_test["macro_recall"],
            "roc_auc_macro": metrics_test["roc_auc_macro"],
            "latency_ms": metrics_test["latency"]["mean_latency_ms"],
            "is_champion": (arch == champion_arch),
        })

    test_df = pd.DataFrame(test_records).sort_values(by="macro_f1", ascending=False).reset_index(drop=True)

    # Export comparison artifacts
    comparison_csv_path = res_dir / "metrics" / "model_comparison_table.csv"
    test_df.to_csv(comparison_csv_path, index=False)
    logger.info("Saved comparison table to: %s", comparison_csv_path)

    # Plot comparison bar chart
    fig_path = res_dir / "figures" / "model_comparison_bar.png"
    plot_model_comparison_bar(test_df, save_path=fig_path)

    champion_report = {
        "champion_architecture": champion_arch,
        "selection_metric": "validation_macro_f1",
        "validation_macro_f1": float(champion_f1),
        "test_performance": test_df[test_df["architecture"] == champion_arch].iloc[0].to_dict(),
        "ranking_by_validation_f1": val_df[["architecture", "macro_f1", "accuracy"]].to_dict(orient="records"),
    }

    champion_json_path = res_dir / "metrics" / "champion_model.json"
    with open(champion_json_path, "w", encoding="utf-8") as f:
        json.dump(champion_report, f, indent=2)

    logger.info(
        "\n===========================================================\n"
        "             FINAL TEST SET BENCHMARK RESULTS              \n"
        "===========================================================\n"
        "%s\n"
        "Champion report saved to: %s",
        test_df.to_string(index=False),
        champion_json_path,
    )

    return test_df, champion_report


if __name__ == "__main__":
    compare_all_models()
