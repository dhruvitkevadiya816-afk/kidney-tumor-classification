"""Unit tests for reproducibility seed configuration."""

import random
import numpy as np
from src.utils.reproducibility import set_seed


def test_set_seed_reproducible_numpy():
    set_seed(42)
    val1 = np.random.rand(5)

    set_seed(42)
    val2 = np.random.rand(5)

    np.testing.assert_allclose(val1, val2)


def test_set_seed_reproducible_random():
    set_seed(123)
    val1 = [random.random() for _ in range(5)]

    set_seed(123)
    val2 = [random.random() for _ in range(5)]

    assert val1 == val2

