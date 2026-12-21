"""Evaluation Metrics Module for Kidney CT Classification.

Calculates academic-grade multi-class classification metrics:
- Overall Accuracy
- Macro Precision, Recall, and F1-Score (unweighted average across classes)
- Weighted Precision, Recall, and F1-Score (accounting for class imbalance)
- Per-Class Precision, Recall, and Specificity
- Multi-Class One-vs-Rest (OvR) ROC-AUC (macro and weighted)
- Confusion Matrix
- Inference Latency (milliseconds per sample)
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    roc_auc_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASS_NAMES = ["Normal", "Cyst", "Tumor", "Stone"]


def compute_classification_metrics(
    y_true: Union[np.ndarray, List[int]],
    y_pred_probs: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute exhaustive multi-class classification metrics.

    Args:
        y_true: Ground truth integer class labels (shape: [N]).
        y_pred_probs: Predicted class probabilities (shape: [N, num_classes]).
        class_names: Optional list of class names (defaults to 4 kidney classes).

    Returns:
        dict: Exhaustive metrics dictionary.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    num_classes = len(class_names)
    y_true = np.asarray(y_true, dtype=int)
    y_pred_probs = np.asarray(y_pred_probs, dtype=np.float32)

    # Predicted classes via argmax
    y_pred = np.argmax(y_pred_probs, axis=1)

    # 1. Overall Accuracy
    accuracy = float(accuracy_score(y_true, y_pred))

    # 2. Macro & Weighted Precision, Recall, F1
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    weighted_p, weighted_r, weighted_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    # 3. Per-Class Metrics
    per_class_p, per_class_r, per_class_f1, per_class_support = precision_recall_fscore_support(
        y_true, y_pred, average=None, labels=list(range(num_classes)), zero_division=0
    )

    per_class_metrics = {}
    for idx, cname in enumerate(class_names):
        per_class_metrics[cname] = {
            "precision": float(per_class_p[idx]),
            "recall": float(per_class_r[idx]),
            "f1_score": float(per_class_f1[idx]),
            "support": int(per_class_support[idx]),
        }

    # 4. Confusion Matrix
    cm = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))

    # Compute per-class specificity from confusion matrix: TN / (TN + FP)
    for idx, cname in enumerate(class_names):
        tp = cm[idx, idx]
        fn = cm[idx, :].sum() - tp
        fp = cm[:, idx].sum() - tp
        tn = cm.sum() - (tp + fn + fp)
        specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
        per_class_metrics[cname]["specificity"] = specificity

    # 5. One-vs-Rest (OvR) ROC-AUC
    roc_auc_macro = None
    roc_auc_weighted = None
    try:
        # Check if all classes are present in y_true
        if len(np.unique(y_true)) == num_classes:
            roc_auc_macro = float(
                roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="macro")
            )
            roc_auc_weighted = float(
                roc_auc_score(y_true, y_pred_probs, multi_class="ovr", average="weighted")
            )
    except Exception as e:
        logger.warning("Could not calculate ROC-AUC: %s", str(e))

    return {
        "accuracy": accuracy,
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_precision": float(weighted_p),
        "weighted_recall": float(weighted_r),
        "weighted_f1": float(weighted_f1),
        "roc_auc_macro": roc_auc_macro,
        "roc_auc_weighted": roc_auc_weighted,
        "per_class": per_class_metrics,
        "confusion_matrix": cm.tolist(),
        "total_evaluated_samples": len(y_true),
    }


def measure_inference_latency(
    model,
    sample_input: np.ndarray,
    num_iterations: int = 50,
    warmup_iterations: int = 10,
) -> Dict[str, float]:
    """Benchmark inference latency (milliseconds per sample).

    Args:
        model: Trained model (Keras or callable).
        sample_input: Single image or batch array (shape: [1, 224, 224, 3]).
        num_iterations: Number of timed runs.
        warmup_iterations: Warmup runs to stabilize GPU caches and runtime.

    Returns:
        dict: Mean latency, standard deviation, and throughput (FPS).
    """
    # Warmup runs
    for _ in range(warmup_iterations):
        _ = model(sample_input, training=False)

    timings = []
    for _ in range(num_iterations):
        t0 = time.perf_counter()
        _ = model(sample_input, training=False)
        t1 = time.perf_counter()
        timings.append((t1 - t0) * 1000.0)  # Convert to ms

    timings = np.array(timings)
    mean_latency = float(np.mean(timings))
    std_latency = float(np.std(timings))
    fps = float(1000.0 / mean_latency) if mean_latency > 0 else 0.0

    return {
        "mean_latency_ms": round(mean_latency, 3),
        "std_latency_ms": round(std_latency, 3),
        "throughput_fps": round(fps, 1),
    }
