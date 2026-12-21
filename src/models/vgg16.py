"""VGG16 Model Architecture Implementation.

Academic Context:
VGG16 (Simonyan & Zisserman, 2014) is a seminal deep CNN architecture characterized by
its uniform use of small 3x3 convolution filters throughout all 5 convolutional blocks.
In transfer learning for medical imaging, VGG16 serves as a classical baseline without
residual or skip connections. It lacks Batch Normalization in its standard configuration,
relying purely on ReLU non-linearities and max-pooling downsampling.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
from src.utils.logger import get_logger

logger = get_logger(__name__)


def build_vgg16(
    input_shape: Tuple[int, int, int] = (224, 224, 3),
    num_classes: int = 4,
    dropout_rate: float = 0.4,
    weights: str = "imagenet",
    freeze_backbone: bool = True,
):
    """Build VGG16 model with custom classification head for Kidney CT classification.

    Architecture pipeline:
    Input(224, 224, 3) -> VGG16 Backbone (include_top=False)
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
    from tensorflow.keras.applications import VGG16

    logger.info("Constructing VGG16 (input_shape=%s, weights=%s)...", input_shape, weights)

    inputs = layers.Input(shape=input_shape, name="input_image")

    # Load pretrained VGG16 backbone without ImageNet 1000-class top
    backbone = VGG16(
        include_top=False,
        weights=weights,
        input_tensor=inputs,
        pooling=None,
    )
    backbone._name = "vgg16_backbone"

    # Set backbone trainability for Stage 1
    backbone.trainable = not freeze_backbone

    # Custom classification head
    x = layers.GlobalAveragePooling2D(name="global_avg_pool")(backbone.output)
    if dropout_rate > 0.0:
        x = layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="kidney_vgg16")
    logger.info("VGG16 constructed successfully. Backbone frozen: %s", freeze_backbone)
    return model


def configure_vgg16_fine_tuning(model, fine_tune_layers: int = 4):
    """Configure VGG16 for Stage 2 fine-tuning.

    Unfreezes the deepest convolutional block (Block 5):
    - block5_conv1
    - block5_conv2
    - block5_conv3
    - block5_pool

    Args:
        model: tf.keras.Model built by build_vgg16.
        fine_tune_layers: Number of top layers in the backbone to unfreeze.

    Returns:
        tf.keras.Model: Model with updated layer trainability.
    """
    backbone = model.get_layer("vgg16_backbone")
    backbone.trainable = True

    # Freeze all layers except the last `fine_tune_layers`
    total_layers = len(backbone.layers)
    cutoff = total_layers - fine_tune_layers

    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= cutoff

    logger.info(
        "VGG16 Stage 2 fine-tuning enabled: %d of %d backbone layers set to trainable.",
        fine_tune_layers,
        total_layers,
    )
    return model

