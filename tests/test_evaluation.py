"""Unit tests for evaluation metrics and visualization helper utilities."""

import numpy as np
import pytest
from src.evaluation.metrics import compute_classification_metrics
from src.evaluation.visualizations import (
    plot_confusion_matrix,
    plot_multiclass_roc_curves,
    plot_model_comparison_bar,
)
import pandas as pd


def test_compute_classification_metrics_perfect():
    y_true = np.array([0, 1, 2, 3])
    # Perfect probabilities (one-hot)
    y_pred_probs = np.eye(4, dtype=np.float32)

    metrics = compute_classification_metrics(y_true, y_pred_probs)

    assert metrics["accuracy"] == 1.0
    assert metrics["macro_f1"] == 1.0
    assert metrics["macro_precision"] == 1.0
    assert metrics["macro_recall"] == 1.0
    assert metrics["confusion_matrix"] == [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]
    assert metrics["per_class"]["Normal"]["specificity"] == 1.0


def test_compute_classification_metrics_imperfect():
    y_true = np.array([0, 1, 2, 3, 0, 1])
    # Predict everything as class 0
    y_pred_probs = np.zeros((6, 4), dtype=np.float32)
    y_pred_probs[:, 0] = 1.0

    metrics = compute_classification_metrics(y_true, y_pred_probs)

    assert metrics["accuracy"] == 2.0 / 6.0
    assert metrics["per_class"]["Normal"]["recall"] == 1.0
    assert metrics["per_class"]["Cyst"]["recall"] == 0.0
    assert metrics["per_class"]["Tumor"]["recall"] == 0.0
    assert metrics["per_class"]["Stone"]["recall"] == 0.0


def test_visualizations_runs(tmp_path):
    cm = np.array([[50, 2, 1, 0], [1, 40, 2, 0], [0, 3, 35, 1], [0, 0, 1, 25]])
    save_cm = tmp_path / "cm.png"
    fig_cm = plot_confusion_matrix(cm, architecture="test_model", save_path=save_cm)
    assert save_cm.exists()

    df = pd.DataFrame([
        {"architecture": "vgg16", "accuracy": 0.91, "macro_f1": 0.90, "macro_precision": 0.90, "macro_recall": 0.90},
        {"architecture": "resnet50", "accuracy": 0.94, "macro_f1": 0.93, "macro_precision": 0.93, "macro_recall": 0.93},
    ])
    save_bar = tmp_path / "bar.png"
    fig_bar = plot_model_comparison_bar(df, save_path=save_bar)
    assert save_bar.exists()
