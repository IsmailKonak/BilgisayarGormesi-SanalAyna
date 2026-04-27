import cv2
import mediapipe as mp
import numpy as np
import os
import sys
from pathlib import Path
from typing import List, Optional, Tuple

_MODEL_PATH = Path(__file__).parent.parent / "models" / "face_landmarker_v2_with_blendshapes.task"

_BaseOptions = mp.tasks.BaseOptions
_FaceLandmarker = mp.tasks.vision.FaceLandmarker
_FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
_RunningMode = mp.tasks.vision.RunningMode


def _safe_model_path(path: Path) -> str:
    """
    Return an ASCII-safe path for the model file.
    On Windows, falls back to the 8.3 short path when the long path contains
    non-ASCII characters that the MediaPipe C++ runtime cannot handle.
    """
    p = str(path)
    try:
        p.encode("ascii")
        return p  # already pure ASCII, use as-is
    except UnicodeEncodeError:
        pass
    if sys.platform == "win32":
        import ctypes
        buf = ctypes.create_unicode_buffer(32768)
        ctypes.windll.kernel32.GetShortPathNameW(p, buf, 32768)
        short = buf.value
        if short:
            return short
    # Last resort: copy to a temp path with no special characters
    import shutil, tempfile
    tmp = os.path.join(tempfile.gettempdir(), "face_landmarker.task")
    if not os.path.exists(tmp):
        shutil.copy2(p, tmp)
    return tmp


class FaceMeshDetector:
    """Wraps MediaPipe FaceLandmarker (Tasks API). Returns landmark pixel coordinates."""

    def __init__(self) -> None:
        model_path = _safe_model_path(_MODEL_PATH)
        options = _FaceLandmarkerOptions(
            base_options=_BaseOptions(model_asset_path=model_path),
            running_mode=_RunningMode.VIDEO,   # VIDEO: temporal tracking between frames
            num_faces=1,
            min_face_detection_confidence=0.3,
            min_face_presence_confidence=0.3,
            min_tracking_confidence=0.3,
        )
        self._landmarker = _FaceLandmarker.create_from_options(options)
        self._frame_counter = 0  # monotonically increasing, avoids same-ms collisions

    def get_landmarks(
        self, frame_bgr: np.ndarray
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Process a BGR frame.
        Returns a list of 478 (x, y) pixel tuples,
        or None if no face is detected.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self._frame_counter += 1
        result = self._landmarker.detect_for_video(mp_image, self._frame_counter)
        if not result.face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return [
            (int(p.x * w), int(p.y * h))
            for p in result.face_landmarks[0]
        ]

    def close(self) -> None:
        self._landmarker.close()


# Module-level lazy singleton — created once on first use
_instance: Optional[FaceMeshDetector] = None


def get_detector() -> FaceMeshDetector:
    global _instance
    if _instance is None:
        _instance = FaceMeshDetector()
    return _instance
