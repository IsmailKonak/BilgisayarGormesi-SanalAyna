import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from core.pipeline import draw_hud, process_frame


@pytest.fixture
def frame():
    return np.zeros((480, 640, 3), dtype=np.uint8)


@pytest.fixture
def asymmetric_frame():
    """Frame whose left half is blue — used to verify the mirror flip."""
    f = np.zeros((100, 100, 3), dtype=np.uint8)
    f[:, :50] = [255, 0, 0]  # left half: blue channel
    return f


# --- draw_hud ---

def test_draw_hud_returns_same_shape(frame):
    result = draw_hud(frame, "Grayscale", True, False, False, False)
    assert result.shape == frame.shape


def test_draw_hud_no_crash_all_off(frame):
    result = draw_hud(frame, "None", False, False, False, False)
    assert result.shape == frame.shape


# --- process_frame ---

def test_process_frame_none_returns_none_none():
    frame, path = process_frame(None)
    assert frame is None
    assert path is None


def test_process_frame_returns_tuple_with_none_path(frame):
    result_frame, path = process_frame(frame)
    assert isinstance(result_frame, np.ndarray)
    assert path is None


def test_process_frame_mirror_flips_frame(asymmetric_frame):
    """After mirror, right half should be blue (was left half)."""
    result, _ = process_frame(asymmetric_frame.copy(), filter_name="None")
    # Right half (columns 50-99) should now be blue
    assert result[50, 75, 0] == 255   # blue channel
    # Left half should now be zero
    assert result[50, 25, 0] == 0


def test_process_frame_applies_filter(frame):
    result, _ = process_frame(frame, filter_name="Grayscale")
    assert result.shape == frame.shape
    assert result.dtype == np.uint8


@patch("core.pipeline.get_detector")
def test_process_frame_calls_detector_when_glasses_on(mock_get_detector, frame):
    mock_det = MagicMock()
    mock_det.get_landmarks.return_value = None
    mock_get_detector.return_value = mock_det
    process_frame(frame, glasses=True)
    mock_det.get_landmarks.assert_called_once()


@patch("core.pipeline.get_detector")
def test_process_frame_skips_detector_when_nothing_active(mock_get_detector, frame):
    process_frame(frame)
    mock_get_detector.assert_not_called()


def test_process_frame_capture_saves_file(frame, tmp_path):
    with patch("core.pipeline.CAPTURES_DIR", tmp_path):
        _, path = process_frame(frame, capture=True)
    assert path is not None
    from pathlib import Path
    assert Path(path).exists()
    assert Path(path).suffix == ".png"
