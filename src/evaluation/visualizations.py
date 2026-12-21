"""Publication-Quality Visualizations for Model Evaluation and Comparison.

Generates:
1. Confusion Matrix Heatmaps (raw counts and normalized percentages).
2. Multi-Class ROC Curves (One-vs-Rest per class with individual AUC scores).
3. Model Comparison Bar Charts (Accuracy, Macro F1, Sensitivity, Specificity).
4. Training History Progression Curves (Loss & Accuracy across Stage 1 and Stage 2).
5. Latency vs Accuracy Trade-off Scatter Plot.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import roc_curve, auc
from sklearn.preprocessing import label_binarize

from src.utils.logger import get_logger

logger = get_logger(__name__)

CLASS_NAMES = ["Normal", "Cyst", "Tumor", "Stone"]
PALETTE = ["#2b5c8f", "#d95f02", "#7570b3", "#1b9e77"]


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Optional[List[str]] = None,
    architecture: str = "Model",
    save_path: Optional[Path | str] = None,
    normalize: bool = True,
) -> plt.Figure:
    """Plot and optionally save a publication-ready confusion matrix.

    Args:
        cm: 2D numpy array confusion matrix.
        class_names: Class labels.
        architecture: Name of model for title.
        save_path: Path to save the figure (.png or .pdf).
        normalize: If True, overlay row-normalized percentages.

    Returns:
        plt.Figure: Matplotlib figure object.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    if normalize:
        cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]
        # Format text to show both count and percentage
        annot = np.empty_like(cm, dtype=object)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j]*100:.1f}%)"
        sns.heatmap(
            cm_norm,
            annot=annot,
            fmt="",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            ax=ax,
            annot_kws={"size": 10},
        )
    else:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            cbar=True,
            ax=ax,
        )

    ax.set_title(f"Confusion Matrix: {architecture.upper()} on Kidney CT Test Set", fontsize=12, pad=12)
    ax.set_xlabel("Predicted Diagnosis", fontsize=11, labelpad=8)
    ax.set_ylabel("True Diagnosis (Ground Truth)", fontsize=11, labelpad=8)
    plt.tight_layout()

    if save_path:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        logger.info("Saved confusion matrix figure to: %s", save_p)

    return fig


def plot_multiclass_roc_curves(
    y_true: np.ndarray,
    y_pred_probs: np.ndarray,
    architecture: str = "Model",
    class_names: Optional[List[str]] = None,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot One-vs-Rest (OvR) ROC curves for all classes.

    Args:
        y_true: True integer labels.
        y_pred_probs: Predicted probability matrix [N, num_classes].
        architecture: Architecture name.
        class_names: Class labels.
        save_path: File path to save figure.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    if class_names is None:
        class_names = CLASS_NAMES

    num_classes = len(class_names)
    y_true_bin = label_binarize(y_true, classes=list(range(num_classes)))

    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)

    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_probs[:, i])
        roc_auc = auc(fpr, tpr)
        ax.plot(
            fpr,
            tpr,
            lw=2,
            label=f"{class_names[i]} (AUC = {roc_auc:.4f})",
        )

    # Reference diagonal
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, alpha=0.7, label="Chance (AUC = 0.50)")
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontsize=11)
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontsize=11)
    ax.set_title(f"One-vs-Rest ROC Curves: {architecture.upper()}", fontsize=12, pad=12)
    ax.legend(loc="lower right", frameon=True, fontsize=10)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save_path:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        logger.info("Saved ROC curves to: %s", save_p)

    return fig


def plot_model_comparison_bar(
    comparison_df: pd.DataFrame,
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot comparative metrics across the 4 architectures.

    Args:
        comparison_df: DataFrame containing columns:
                       ['architecture', 'accuracy', 'macro_f1', 'macro_precision', 'macro_recall']
        save_path: Output file path.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    metrics = ["accuracy", "macro_f1", "macro_precision", "macro_recall"]
    metric_labels = ["Accuracy", "Macro F1", "Macro Precision", "Macro Recall"]

    # Pivot for clustered bar chart
    df_melt = pd.melt(
        comparison_df,
        id_vars=["architecture"],
        value_vars=[m for m in metrics if m in comparison_df.columns],
        var_name="Metric",
        value_name="Score",
    )
    df_melt["architecture"] = df_melt["architecture"].str.upper()

    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=300)
    sns.barplot(
        data=df_melt,
        x="architecture",
        y="Score",
        hue="Metric",
        palette="viridis",
        ax=ax,
    )

    ax.set_ylim([0.0, 1.05])
    ax.set_title("Performance Comparison Across Pretrained Architectures", fontsize=13, pad=12)
    ax.set_xlabel("Architecture", fontsize=11)
    ax.set_ylabel("Metric Score", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(title="Metric", loc="lower right", frameon=True)

    # Annotate bars with values
    for p in ax.patches:
        val = p.get_height()
        if not np.isnan(val) and val > 0:
            ax.annotate(
                f"{val:.3f}",
                (p.get_x() + p.get_width() / 2.0, val),
                ha="center",
                va="bottom",
                fontsize=8,
                xytext=(0, 2),
                textcoords="offset points",
            )

    plt.tight_layout()

    if save_path:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        logger.info("Saved comparison bar chart to: %s", save_p)

    return fig


def plot_training_history(
    history_df: pd.DataFrame,
    architecture: str = "Model",
    save_path: Optional[Path | str] = None,
) -> plt.Figure:
    """Plot combined Stage 1 & Stage 2 loss and accuracy learning curves.

    Args:
        history_df: DataFrame with columns: ['epoch', 'loss', 'accuracy', 'val_loss', 'val_accuracy']
        architecture: Architecture name.
        save_path: Output file path.

    Returns:
        plt.Figure: Matplotlib figure.
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5), dpi=300)

    # 1. Loss Curve
    ax1.plot(history_df["epoch"], history_df["loss"], label="Training Loss", lw=2, color="#1f77b4")
    ax1.plot(history_df["epoch"], history_df["val_loss"], label="Validation Loss", lw=2, color="#d62728", linestyle="--")
    ax1.set_title(f"{architecture.upper()} - Loss Progression", fontsize=11)
    ax1.set_xlabel("Epoch", fontsize=10)
    ax1.set_ylabel("Sparse Categorical Cross-Entropy", fontsize=10)
    ax1.legend()
    ax1.grid(alpha=0.3)

    # 2. Accuracy Curve
    ax2.plot(history_df["epoch"], history_df["accuracy"], label="Training Accuracy", lw=2, color="#1f77b4")
    ax2.plot(history_df["epoch"], history_df["val_accuracy"], label="Validation Accuracy", lw=2, color="#2ca02c", linestyle="--")
    ax2.set_title(f"{architecture.upper()} - Accuracy Progression", fontsize=11)
    ax2.set_xlabel("Epoch", fontsize=10)
    ax2.set_ylabel("Accuracy", fontsize=10)
    ax2.set_ylim([0.0, 1.02])
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.suptitle(f"Two-Stage Training Dynamics: {architecture.upper()}", fontsize=13)
    plt.tight_layout()

    if save_path:
        save_p = Path(save_path)
        save_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_p, dpi=300, bbox_inches="tight")
        logger.info("Saved training curves to: %s", save_p)

    return fig
