"""DenseNet121 Model Architecture Implementation.

Academic Context:
DenseNet121 (Huang et al., 2017) introduces dense connectivity where each layer connects
to every other layer in a feed-forward fashion. For each layer, the feature-maps of all
preceding layers are used as inputs, and its own feature-maps are used as inputs into all
subsequent layers.

Key Advantages in Medical CT Imaging:
1. Feature Reuse: Dense connections preserve low-level spatial edges and high-level
   lesion representations across all depths.
2. Parameter Efficiency: Substantially fewer parameters than VGG or ResNet while maintaining
   expressive representational power.
3. Stable Gradient Flow: Direct connections from loss to earlier layers alleviate vanishing
   gradients.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_densenet121(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout_rate: float = 0.4,
    weights: str = "imagenet",
    freeze_backbone: bool = True,
):
    """Build DenseNet121 model with custom classification head for Kidney CT classification.

    Architecture pipeline:
    Input(224, 224, 3) -> DenseNet121 Backbone (include_top=False)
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
    from tensorflow.keras.applications import DenseNet121

    logger.info("Constructing DenseNet121 (input_shape=%s, weights=%s)...", input_shape, weights)

    inputs = layers.Input(shape=input_shape, name="input_image")

    backbone = DenseNet121(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling=None,
    )
    backbone._name = "densenet121_backbone"

    # Set backbone trainability for Stage 1
    backbone.trainable = not freeze_backbone

    # Custom classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="kidney_densenet121")
    logger.info("DenseNet121 constructed successfully. Backbone frozen: %s", freeze_backbone)
    return model


def configure_densenet121_fine_tuning(
    model,
    fine_tune_layers: int = 32,
    freeze_bn: bool = True,
):
    """Configure DenseNet121 for Stage 2 fine-tuning.

    Unfreezes the deepest dense block (Dense Block 4 / conv5_block) while keeping
    BatchNormalization layers frozen in inference mode for numerical stability.

    Args:
        model: tf.keras.Model built by build_densenet121.
        fine_tune_layers: Number of top layers in the backbone to unfreeze.
        freeze_bn: If True, strictly keep BatchNormalization layers frozen.

    Returns:
        tf.keras.Model: Model with updated layer trainability.
    """
    from tensorflow.keras.layers import BatchNormalization

    backbone = model.get_layer("densenet121_backbone")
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
        "DenseNet121 Stage 2 fine-tuning configured: %d layers trainable, "
        "%d BatchNormalization layers kept frozen for stability.",
        unfrozen_count,
        bn_frozen_count,
    )
    return model

