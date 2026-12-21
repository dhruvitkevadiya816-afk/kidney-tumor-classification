"""Unit tests for model architectures and model factory."""

import pytest
from src.models.model_factory import SUPPORTED_MODELS, build_model


def test_supported_models_list():
    assert "vgg16" in SUPPORTED_MODELS
    assert "resnet50" in SUPPORTED_MODELS
    assert "densenet121" in SUPPORTED_MODELS
    assert "efficientnetb0" in SUPPORTED_MODELS
    assert len(SUPPORTED_MODELS) == 4


def test_build_model_invalid_architecture():
    with pytest.raises(ValueError):
        build_model("unsupported_cnn_xyz")


def test_tf_model_construction_and_shapes():
    """Verify layer construction and output shape (None, 4) if TensorFlow is installed."""
    tf = pytest.importorskip("tensorflow")
    from src.models.model_factory import build_model, configure_stage, get_model_parameter_counts

    for arch in SUPPORTED_MODELS:
        # Build without imagenet weights in test to run fast without downloading weights
        model = build_model(arch, weights=None, freeze_backbone=True)
        assert model.output_shape == (None, 4)

        counts_stage1 = get_model_parameter_counts(model)
        assert counts_stage1["total_params"] > 0
        assert counts_stage1["trainable_params"] > 0
        assert counts_stage1["non_trainable_params"] > 0

        # Test transition to Stage 2
        model_s2 = configure_stage(model, arch, stage=2)
        counts_stage2 = get_model_parameter_counts(model_s2)
        assert counts_stage2["trainable_params"] > counts_stage1["trainable_params"]

