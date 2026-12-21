"""Architecture-Specific Image Preprocessing Module.

Crucial Deep Learning Preprocessing Rules:
Different pretrained CNN architectures were trained with different normalization
and color space conventions on ImageNet:

1. VGG16:
   - Expects RGB image with pixel values in [0, 255] as float32.
   - Mode: 'caffe'.
   - Converts RGB to BGR.
   - Zero-centers each color channel with respect to ImageNet means:
     Blue: -103.939, Green: -116.779, Red: -123.68.
   - Output range: approx [-128, 128].

2. ResNet50:
   - Expects RGB image with pixel values in [0, 255] as float32.
   - Mode: 'caffe'.
   - Converts RGB to BGR and subtracts ImageNet channel means.

3. DenseNet121:
   - Expects RGB image with pixel values in [0, 255] as float32.
   - Mode: 'torch'.
   - Scales pixels to [0, 1] by dividing by 255.
   - Standardizes using ImageNet mean [0.485, 0.456, 0.406] and std [0.229, 0.224, 0.225].

4. EfficientNetB0:
   - Expects RGB image with pixel values in [0, 255] as float32.
   - Keras's tf.keras.applications.efficientnet.preprocess_input is an identity pass-through.
   - WARNING: EfficientNet models in tf.keras contain an INTERNAL Rescaling(1./255) layer
     and Normalization layer at the top of the computation graph.
   - NEVER divide by 255 before passing to EfficientNet, as doing so causes
     "double normalization" (dividing by 255 twice -> pixel values ~ 0.000015),
     which severely cripples training.

DO NOT apply a generic /255 division before these functions.
"""

from __future__ import annotations

from typing import Callable, Union
import numpy as np

from src.utils.logger import get_logger

logger = get_logger(__name__)

SUPPORTED_ARCHITECTURES = ("vgg16", "resnet50", "densenet121", "efficientnetb0")


# ==============================================================================
# NumPy Implementations (Usable in inference, testing, or offline environments)
# ==============================================================================

def preprocess_vgg16_numpy(x: np.ndarray) -> np.ndarray:
    """Preprocess image array for VGG16 using NumPy.

    Converts RGB to BGR and subtracts ImageNet channel means [103.939, 116.779, 123.68].
    Expects input range [0, 255].
    """
    x = x.astype(np.float32, copy=True)
    # RGB to BGR: reverse the last axis
    x = x[..., ::-1]
    # Subtract ImageNet mean (BGR order)
    x[..., 0] -= 103.939
    x[..., 1] -= 116.779
    x[..., 2] -= 123.680
    return x


def preprocess_resnet50_numpy(x: np.ndarray) -> np.ndarray:
    """Preprocess image array for ResNet50 using NumPy.

    Converts RGB to BGR and subtracts ImageNet channel means.
    Expects input range [0, 255].
    """
    return preprocess_vgg16_numpy(x)


def preprocess_densenet121_numpy(x: np.ndarray) -> np.ndarray:
    """Preprocess image array for DenseNet121 using NumPy.

    Scales to [0, 1] then normalizes with ImageNet mean and std.
    Expects input range [0, 255].
    """
    x = x.astype(np.float32, copy=True)
    x /= 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    x -= mean
    x /= std
    return x


def preprocess_efficientnetb0_numpy(x: np.ndarray) -> np.ndarray:
    """Preprocess image array for EfficientNetB0 using NumPy.

    Identity function: EfficientNet expects raw float32 pixels in [0, 255]
    because rescaling and normalization layers are embedded internally in the model.
    """
    return x.astype(np.float32, copy=True)


# ==============================================================================
# TensorFlow Preprocessor Factory
# ==============================================================================

def get_tf_preprocessor(architecture: str) -> Callable:
    """Retrieve the official tf.keras.applications preprocessing function for an architecture.

    Args:
        architecture: Name of the architecture ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').

    Returns:
        Callable: Preprocessing function that accepts a tf.Tensor with values in [0, 255].
    """
    arch = architecture.strip().lower()
    if arch not in SUPPORTED_ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Must be one of: {SUPPORTED_ARCHITECTURES}"
        )

    try:
        import tensorflow as tf

        if arch == "vgg16":
            return tf.keras.applications.vgg16.preprocess_input
        elif arch == "resnet50":
            return tf.keras.applications.resnet50.preprocess_input
        elif arch == "densenet121":
            return tf.keras.applications.densenet.preprocess_input
        elif arch == "efficientnetb0":
            # tf.keras.applications.efficientnet.preprocess_input is an identity function
            # expecting values in [0, 255] float32
            return tf.keras.applications.efficientnet.preprocess_input

    except ImportError:
        logger.warning(
            "TensorFlow is not installed in the local environment. "
            "Falling back to NumPy preprocessor for '%s'.",
            arch,
        )
        return get_numpy_preprocessor(arch)


def get_numpy_preprocessor(architecture: str) -> Callable[[np.ndarray], np.ndarray]:
    """Retrieve the NumPy preprocessing function for an architecture.

    Useful for FastAPI inference, unit tests, and validation without full TF dependencies.

    Args:
        architecture: Name of the architecture ('vgg16', 'resnet50', 'densenet121', 'efficientnetb0').

    Returns:
        Callable[[np.ndarray], np.ndarray]: NumPy preprocessing function.
    """
    arch = architecture.strip().lower()
    if arch == "vgg16":
        return preprocess_vgg16_numpy
    elif arch == "resnet50":
        return preprocess_resnet50_numpy
    elif arch == "densenet121":
        return preprocess_densenet121_numpy
    elif arch == "efficientnetb0":
        return preprocess_efficientnetb0_numpy
    else:
        raise ValueError(
            f"Unsupported architecture '{architecture}'. "
            f"Must be one of: {SUPPORTED_ARCHITECTURES}"
        )


def preprocess_image_tensor(image_tensor, architecture: str):
    """Preprocess an image tensor or array using the model-specific convention.

    Args:
        image_tensor: Either a tf.Tensor or np.ndarray with values in range [0, 255].
        architecture: Target model architecture name.

    Returns:
        Preprocessed image with the identical type/container as input.
    """
    if isinstance(image_tensor, np.ndarray):
        preprocessor = get_numpy_preprocessor(architecture)
        return preprocessor(image_tensor)

    preprocessor = get_tf_preprocessor(architecture)
    return preprocessor(image_tensor)

