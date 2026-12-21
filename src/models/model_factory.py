"""Unified Model Factory for Kidney CT Multi-Model Comparison.

Provides a standardized interface to build, compile, and transition models
between Stage 1 (Head Training) and Stage 2 (Fine-Tuning) across:
- VGG16
- ResNet50
- DenseNet121
- EfficientNetB0
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple
from src.utils.logger import get_logger
from src.utils.paths import load_config
from src.models.vgg16 import build_vgg16, configure_vgg16_fine_tuning
from src.models.resnet50 import build_resnet50, configure_resnet50_fine_tuning
from src.models.densenet121 import build_densenet121, configure_densenet121_fine_tuning
from src.models.efficientnetb0 import build_efficientnetb0, configure_efficientnetb0_fine_tuning

logger = get_logger(__name__)

SUPPORTED_MODELS = ("vgg16", "resnet50", "densenet121", "efficientnetb0")


def build_model(
    architecture: str,
    config: Optional[Dict[str, Any]] = None,
    freeze_backbone: bool = True,
    weights: str = "imagenet",
):
    """Factory function to build any of the 4 benchmarked CNN architectures.

    Args:
        architecture: Name of model ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').
        config: Optional configuration dictionary.
        freeze_backbone: If True, backbone is frozen (Stage 1).
        weights: Pretrained weights to load ('imagenet' or None).

    Returns:
        tf.keras.Model: Configured model.
    """
    arch = architecture.strip().lower()
    if arch not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Supported models: {SUPPORTED_MODELS}"
        )

    if config is None:
        config = load_config()

    m_cfg = config.get("models", {}).get("common", {})
    input_shape = tuple(m_cfg.get("input_shape", [224, 224, 3]))
    dropout_rate = float(m_cfg.get("dropout_rate", 0.4))
    num_classes = int(config.get("dataset", {}).get("num_classes", 4))

    logger.info(
        "Building model '%s' (input_shape=%s, classes=%d, dropout=%.2f, weights=%s)...",
        arch,
        input_shape,
        num_classes,
        dropout_rate,
        weights,
    )

    if arch == "vgg16":
        return build_vgg16(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )
    elif arch == "resnet50":
        return build_resnet50(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )
    elif arch == "densenet121":
        return build_densenet121(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )
    elif arch == "efficientnetb0":
        return build_efficientnetb0(
            input_shape=input_shape,
            num_classes=num_classes,
            dropout_rate=dropout_rate,
            weights=weights,
            freeze_backbone=freeze_backbone,
        )


def configure_stage(
    model,
    architecture: str,
    stage: int = 1,
    config: Optional[Dict[str, Any]] = None,
):
    """Configure layer trainability for Stage 1 (Head training) or Stage 2 (Fine-tuning).

    Args:
        model: tf.keras.Model instance.
        architecture: Model architecture name.
        stage: 1 (feature extraction / head only) or 2 (fine-tuning backbone).
        config: Optional configuration dictionary.

    Returns:
        tf.keras.Model: Configured model.
    """
    arch = architecture.strip().lower()
    if config is None:
        config = load_config()

    if stage == 1:
        # Backbone frozen
        backbone_name = f"{arch}_backbone"
        try:
            backbone = model.get_layer(backbone_name)
            backbone.trainable = False
            logger.info("Configured '%s' for Stage 1: Backbone is completely frozen.", arch)
        except ValueError:
            logger.warning("Could not find layer '%s' to freeze.", backbone_name)
        return model

    elif stage == 2:
        # Stage 2: Fine-tune deeper layers
        stage2_cfg = config.get("models", {}).get("stage2", {})
        fine_tune_dict = stage2_cfg.get("fine_tune_layers", {})
        num_layers = fine_tune_dict.get(arch, 30)

        if arch == "vgg16":
            return configure_vgg16_fine_tuning(model, fine_tune_layers=num_layers)
        elif arch == "resnet50":
            return configure_resnet50_fine_tuning(model, fine_tune_layers=num_layers)
        elif arch == "densenet121":
            return configure_densenet121_fine_tuning(model, fine_tune_layers=num_layers)
        elif arch == "efficientnetb0":
            return configure_efficientnetb0_fine_tuning(model, fine_tune_layers=num_layers)

    else:
        raise ValueError(f"Invalid training stage '{stage}'. Must be 1 or 2.")


def compile_model(
    model,
    learning_rate: float = 0.001,
    optimizer_name: str = "adam",
    loss: str = "sparse_categorical_crossentropy",
    metrics: Optional[List[str]] = None,
):
    """Compile a Keras model with specified optimizer, loss, and evaluation metrics.

    Args:
        model: tf.keras.Model instance.
        learning_rate: Optimizer learning rate.
        optimizer_name: Optimizer algorithm name ('adam', 'sgd', etc.).
        loss: Loss function identifier.
        metrics: List of metrics (defaults to ['accuracy']).

    Returns:
        tf.keras.Model: Compiled model.
    """
    import tensorflow as tf

    if metrics is None:
        metrics = ["accuracy"]

    opt_name = optimizer_name.strip().lower()
    if opt_name == "adam":
        optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    elif opt_name == "sgd":
        optimizer = tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    else:
        optimizer = tf.keras.optimizers.get(optimizer_name)

    model.compile(
        optimizer=optimizer,
        loss=loss,
        metrics=metrics,
    )
    logger.info(
        "Compiled model with %s optimizer (lr=%g), loss='%s', metrics=%s",
        opt_name,
        learning_rate,
        loss,
        metrics,
    )
    return model


def get_model_parameter_counts(model) -> Dict[str, int]:
    """Calculate trainable, non-trainable, and total parameter counts.

    Args:
        model: tf.keras.Model instance.

    Returns:
        dict: {'total_params': int, 'trainable_params': int, 'non_trainable_params': int}
    """
    import numpy as np

    total_params = int(model.count_params())
    trainable_params = int(
        np.sum([np.prod(v.get_shape().as_list()) for v in model.trainable_weights])
    )
    non_trainable_params = total_params - trainable_params

    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }

