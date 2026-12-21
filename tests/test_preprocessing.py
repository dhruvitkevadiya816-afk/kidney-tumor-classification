"""Unit tests for architecture-specific image preprocessing."""

import numpy as np
import pytest
from src.data.preprocessing import (
    SUPPORTED_ARCHITECTURES,
    get_numpy_preprocessor,
    preprocess_vgg16_numpy,
    preprocess_resnet50_numpy,
    preprocess_densenet121_numpy,
    preprocess_efficientnetb0_numpy,
    preprocess_image_tensor,
)


@pytest.fixture
def sample_rgb_image():
    # Synthetic RGB image of shape (224, 224, 3) with known values
    img = np.zeros((224, 224, 3), dtype=np.float32)
    img[:, :, 0] = 200.0  # R
    img[:, :, 1] = 100.0  # G
    img[:, :, 2] = 50.0   # B
    return img


def test_supported_architectures_list():
    assert "vgg16" in SUPPORTED_ARCHITECTURES
    assert "resnet50" in SUPPORTED_ARCHITECTURES
    assert "densenet121" in SUPPORTED_ARCHITECTURES
    assert "efficientnetb0" in SUPPORTED_ARCHITECTURES


def test_vgg16_preprocessing(sample_rgb_image):
    processed = preprocess_vgg16_numpy(sample_rgb_image)
    assert processed.shape == sample_rgb_image.shape

    # VGG16 converts RGB to BGR and subtracts [103.939, 116.779, 123.68]
    # In BGR:
    # Channel 0 is B: 50.0 - 103.939 = -53.939
    # Channel 1 is G: 100.0 - 116.779 = -16.779
    # Channel 2 is R: 200.0 - 123.680 = +76.320
    assert np.isclose(processed[0, 0, 0], 50.0 - 103.939, atol=1e-3)
    assert np.isclose(processed[0, 0, 1], 100.0 - 116.779, atol=1e-3)
    assert np.isclose(processed[0, 0, 2], 200.0 - 123.680, atol=1e-3)


def test_resnet50_preprocessing(sample_rgb_image):
    processed = preprocess_resnet50_numpy(sample_rgb_image)
    assert processed.shape == sample_rgb_image.shape
    # ResNet uses caffe mode (same channel subtraction and BGR order)
    assert np.isclose(processed[0, 0, 0], 50.0 - 103.939, atol=1e-3)
    assert np.isclose(processed[0, 0, 2], 200.0 - 123.680, atol=1e-3)


def test_densenet121_preprocessing(sample_rgb_image):
    processed = preprocess_densenet121_numpy(sample_rgb_image)
    assert processed.shape == sample_rgb_image.shape

    # DenseNet divides by 255 and standardizes with mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225]
    expected_r = ((200.0 / 255.0) - 0.485) / 0.229
    assert np.isclose(processed[0, 0, 0], expected_r, atol=1e-3)


def test_efficientnetb0_preprocessing_no_double_normalization(sample_rgb_image):
    processed = preprocess_efficientnetb0_numpy(sample_rgb_image)
    assert processed.shape == sample_rgb_image.shape

    # CRITICAL: EfficientNet expects raw [0, 255] float32 pixels
    # Preprocessing must NOT divide by 255 beforehand
    assert np.isclose(processed[0, 0, 0], 200.0, atol=1e-3)
    assert np.isclose(processed[0, 0, 1], 100.0, atol=1e-3)
    assert np.isclose(processed[0, 0, 2], 50.0, atol=1e-3)


def test_get_numpy_preprocessor_invalid_architecture():
    with pytest.raises(ValueError):
        get_numpy_preprocessor("invalid_model_xyz")


def test_preprocess_image_tensor_dispatcher(sample_rgb_image):
    for arch in SUPPORTED_ARCHITECTURES:
        out = preprocess_image_tensor(sample_rgb_image, arch)
        assert out.shape == (224, 224, 3)

