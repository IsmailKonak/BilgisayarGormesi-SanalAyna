import numpy as np
import pytest
from core.filters import apply_filter, FILTER_NAMES


@pytest.fixture
def frame():
    """100×100 BGR frame with one non-zero pixel."""
    f = np.zeros((100, 100, 3), dtype=np.uint8)
    f[50, 50] = [100, 150, 200]
    return f


def test_filter_names_contains_expected():
    assert set(FILTER_NAMES) == {"None", "Grayscale", "Sepia", "Blur", "Sharpen", "Edge"}


def test_none_filter_returns_identical_array(frame):
    result = apply_filter(frame, "None")
    np.testing.assert_array_equal(result, frame)


def test_none_filter_does_not_mutate_input(frame):
    original = frame.copy()
    apply_filter(frame, "None")
    np.testing.assert_array_equal(frame, original)


def test_grayscale_preserves_shape(frame):
    result = apply_filter(frame, "Grayscale")
    assert result.shape == (100, 100, 3)


def test_grayscale_all_channels_equal(frame):
    result = apply_filter(frame, "Grayscale")
    assert np.all(result[:, :, 0] == result[:, :, 1])
    assert np.all(result[:, :, 1] == result[:, :, 2])


def test_sepia_preserves_shape_and_dtype(frame):
    result = apply_filter(frame, "Sepia")
    assert result.shape == (100, 100, 3)
    assert result.dtype == np.uint8


def test_sepia_values_in_valid_range(frame):
    result = apply_filter(frame, "Sepia")
    assert int(result.min()) >= 0
    assert int(result.max()) <= 255


def test_blur_preserves_shape(frame):
    assert apply_filter(frame, "Blur").shape == (100, 100, 3)


def test_sharpen_preserves_shape(frame):
    assert apply_filter(frame, "Sharpen").shape == (100, 100, 3)


def test_edge_preserves_shape(frame):
    assert apply_filter(frame, "Edge").shape == (100, 100, 3)


def test_all_named_filters_return_uint8(frame):
    for name in FILTER_NAMES:
        result = apply_filter(frame, name)
        assert result.dtype == np.uint8, f"Filter '{name}' returned {result.dtype}"


def test_unknown_filter_name_returns_frame(frame):
    result = apply_filter(frame, "DoesNotExist")
    np.testing.assert_array_equal(result, frame)
