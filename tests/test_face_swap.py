import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from core.face_swap import detect_gpu_mode, has_inswapper_model, swap_face, get_swapper


def test_detect_gpu_mode_returns_bool():
    result = detect_gpu_mode()
    assert isinstance(result, bool)


def test_detect_gpu_mode_false_when_onnxruntime_unavailable():
    with patch("core.face_swap.ort") as mock_ort:
        mock_ort.get_available_providers.return_value = []
        # Reset the cached value so detect_gpu_mode re-runs
        import core.face_swap as fs
        result = fs.detect_gpu_mode()
        assert result is False


def test_has_inswapper_model_returns_bool():
    result = has_inswapper_model()
    assert isinstance(result, bool)


def test_has_inswapper_model_false_when_file_missing(tmp_path, monkeypatch):
    import core.face_swap as fs
    monkeypatch.setattr(fs, "INSWAPPER_PATH", tmp_path / "nonexistent.onnx")
    assert fs.has_inswapper_model() is False


def test_swap_face_returns_array_same_shape():
    """When no model and no real face, swap_face must return an array of same shape."""
    target = np.zeros((480, 640, 3), dtype=np.uint8)
    source = np.zeros((480, 640, 3), dtype=np.uint8)
    result = swap_face(target, source)
    assert isinstance(result, np.ndarray)
    assert result.shape == target.shape
    assert result.dtype == np.uint8
