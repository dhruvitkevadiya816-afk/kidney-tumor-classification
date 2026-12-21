"""ResNet50 Model Architecture Implementation.

Academic Context:
ResNet50 (He et al., 2016) introduced deep residual learning using identity shortcut
connections (skip connections) that mitigate the degradation / vanishing gradient problem.
Unlike plain CNNs like VGG, ResNet incorporates Batch Normalization after each convolution.
When fine-tuning ResNet on specialized medical CT data, it is a critical deep learning
best practice to keep Batch Normalization layers frozen (in inference mode) to prevent
small batch sizes from degrading the pretrained running mean and variance statistics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_resnet50(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout_rate: float = 0.4,
    weights: str = "imagenet",
    freeze_backbone: bool = True,
):
    """Build ResNet50 model with custom classification head for Kidney CT classification.

    Architecture pipeline:
    Input(224, 224, 3) -> ResNet50 Backbone (include_top=False)
                       -> GlobalAveragePooling2D
                       -> Dropout(dropout_rate)
                       -> Dense(num_classes, activation='softmax', name='predictions')

    Args:
        input_shape: Input tensor shape (H, W, C).
        num_classes: Number of target categories (4: Normal, Cyst, Tumor, Stone).
        dropout_rate: Dropout probability for regularization.
        weights: Pretrained weights to load ('imagenet' or None).
        freeze_backbone: If True, freeze all backbone layers for Stage 1 training.

    Returns:
        tf.keras.Model: Configured Keras Model instance.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, models
    from tensorflow.keras.applications import ResNet50

    logger.info("Constructing ResNet50 (input_shape=%s, weights=%s)...", input_shape, weights)

    inputs = layers.Input(shape=input_shape, name="input_image")

    backbone = ResNet50(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling=None,
    )
    backbone._name = "resnet50_backbone"

    # Set backbone trainability for Stage 1
    backbone.trainable = not freeze_backbone

    # Custom classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="kidney_resnet50")
    logger.info("ResNet50 constructed successfully. Backbone frozen: %s", freeze_backbone)
    return model


def configure_resnet50_fine_tuning(
    model,
    fine_tune_layers: int = 30,
    freeze_bn: bool = True,
):
    """Configure ResNet50 for Stage 2 fine-tuning.

    Unfreezes the deepest residual block (conv5_block) while optionally
    keeping all BatchNormalization layers frozen to protect ImageNet statistics.

    Args:
        model: tf.keras.Model built by build_resnet50.
        fine_tune_layers: Number of top layers in the backbone to unfreeze.
        freeze_bn: If True, strictly keep BatchNormalization layers frozen.

    Returns:
        tf.keras.Model: Model with updated layer trainability.
    """
    from tensorflow.keras.layers import BatchNormalization

    backbone = model.get_layer("resnet50_backbone")
    backbone.trainable = True

    total_layers = len(backbone.layers)
    cutoff = total_layers - fine_tune_layers

    unfrozen_count = 0
    bn_frozen_count = 0

    for i, layer in enumerate(backbone.layers):
        if i < cutoff:
            layer.trainable = False
        else:
            if freeze_bn and isinstance(layer, BatchNormalization):
                layer.trainable = False
                bn_frozen_count += 1
            else:
                layer.trainable = True
                unfrozen_count += 1

    logger.info(
        "ResNet50 Stage 2 fine-tuning configured: %d layers trainable, "
        "%d BatchNormalization layers kept frozen for stability.",
        unfrozen_count,
        bn_frozen_count,
    )
    return model

