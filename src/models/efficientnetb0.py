"""EfficientNetB0 Model Architecture Implementation.

Academic Context:
EfficientNetB0 (Tan & Le, 2019) introduced compound scaling, uniformly scaling network
depth, width, and resolution using a fixed compound coefficient.
It is based on inverted residual blocks (MBConv) with Squeeze-and-Excitation (SE)
optimization, achieving state-of-the-art accuracy with significantly fewer parameters
(~5.3 million) than traditional CNNs.

CRITICAL IMPLEMENTATION NOTE:
Keras's implementation of EfficientNet includes internal `Rescaling(1./255)` and
`Normalization` layers embedded at the beginning of the model graph.
Input tensors must be passed as `float32` in the raw `[0, 255]` pixel range.
DO NOT divide inputs by 255 before passing to this model.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_efficientnetb0(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout_rate: float = 0.4,
    weights: str = "imagenet",
    freeze_backbone: bool = True,
):
    """Build EfficientNetB0 model with custom classification head for Kidney CT classification.

    Architecture pipeline:
    Input(224, 224, 3) -> EfficientNetB0 Backbone (include_top=False)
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
    from tensorflow.keras.applications import EfficientNetB0

    logger.info("Constructing EfficientNetB0 (input_shape=%s, weights=%s)...", input_shape, weights)

    inputs = layers.Input(shape=input_shape, name="input_image")

    # EfficientNetB0 backbone (includes internal Rescaling and Normalization layers)
    backbone = EfficientNetB0(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling=None,
    )
    backbone._name = "efficientnetb0_backbone"

    # Set backbone trainability for Stage 1
    backbone.trainable = not freeze_backbone

    # Custom classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="kidney_efficientnetb0")
    logger.info("EfficientNetB0 constructed successfully. Backbone frozen: %s", freeze_backbone)
    return model


def configure_efficientnetb0_fine_tuning(
    model,
    fine_tune_layers: int = 30,
    freeze_bn: bool = True,
):
    """Configure EfficientNetB0 for Stage 2 fine-tuning.

    Unfreezes top MBConv blocks (Block 7 and top layers) while keeping
    BatchNormalization layers frozen in inference mode for numerical stability.

    Args:
        model: tf.keras.Model built by build_efficientnetb0.
        fine_tune_layers: Number of top layers in the backbone to unfreeze.
        freeze_bn: If True, strictly keep BatchNormalization layers frozen.

    Returns:
        tf.keras.Model: Model with updated layer trainability.
    """
    from tensorflow.keras.layers import BatchNormalization

    backbone = model.get_layer("efficientnetb0_backbone")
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
        "EfficientNetB0 Stage 2 fine-tuning configured: %d layers trainable, "
        "%d BatchNormalization layers kept frozen for stability.",
        unfrozen_count,
        bn_frozen_count,
    )
    return model

