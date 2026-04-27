import cv2
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple

ASSETS_DIR = Path(__file__).parent.parent / "assets"

# ---------------------------------------------------------------------------
# MediaPipe FaceMesh landmark indices (478-point model with refine_landmarks)
# ---------------------------------------------------------------------------
_LEFT_EYE_OUTER  = 33    # left eye outer corner
_RIGHT_EYE_OUTER = 263   # right eye outer corner
_NOSE_BRIDGE     = 168   # nose bridge (used to vertically centre glasses)
_FOREHEAD_TOP    = 10    # top of forehead
_FACE_LEFT       = 234   # left cheek edge
_FACE_RIGHT      = 454   # right cheek edge
_MOUTH_LEFT      = 61    # left mouth corner
_MOUTH_RIGHT     = 291   # right mouth corner
_UPPER_LIP       = 13    # upper lip centre (mustache sits just below)


def _load_rgba(name: str) -> Optional[np.ndarray]:
    """Load assets/<name>.png as a BGRA array, or return None if missing/invalid."""
    path = ASSETS_DIR / f"{name}.png"
    if not path.exists():
        return None
    # cv2.imread silently returns None on Windows when the path contains
    # non-ASCII characters (e.g. Turkish ı in "Sınıf").  Read raw bytes via
    # Python I/O (which handles Unicode paths) and decode in memory instead.
    raw = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    return img  # shape (H, W, 4) in BGRA


def _alpha_blend(
    frame: np.ndarray,
    overlay: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
) -> np.ndarray:
    """
    Resize *overlay* (BGRA) to (w, h) and alpha-blend onto *frame* (BGR) at (x, y).
    Clips to frame boundaries. Returns the modified frame in-place.
    """
    if w <= 0 or h <= 0:
        return frame
    resized = cv2.resize(overlay, (w, h), interpolation=cv2.INTER_AREA)
    # Clamp to frame
    fh, fw = frame.shape[:2]
    x1, y1 = max(x, 0), max(y, 0)
    x2, y2 = min(x + w, fw), min(y + h, fh)
    if x1 >= x2 or y1 >= y2:
        return frame
    # Corresponding slice inside the resized overlay
    ox1, oy1 = x1 - x, y1 - y
    ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)

    roi = frame[y1:y2, x1:x2].astype(np.float32)
    fg  = resized[oy1:oy2, ox1:ox2, :3].astype(np.float32)
    alpha = resized[oy1:oy2, ox1:ox2, 3:4].astype(np.float32) / 255.0

    frame[y1:y2, x1:x2] = np.clip(fg * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)
    return frame


def overlay_glasses(
    frame: np.ndarray, lm: List[Tuple[int, int]]
) -> np.ndarray:
    png = _load_rgba("glasses")
    if png is None:
        return frame
    lx, ly = lm[_LEFT_EYE_OUTER]
    rx, ry = lm[_RIGHT_EYE_OUTER]
    eye_dist = int(((rx - lx) ** 2 + (ry - ly) ** 2) ** 0.5)
    w = int(eye_dist * 1.8)
    h = max(1, int(w * png.shape[0] / png.shape[1]))
    cx = (lx + rx) // 2
    ny = lm[_NOSE_BRIDGE][1]
    return _alpha_blend(frame, png, cx - w // 2, ny - h // 2, w, h)


def overlay_hat(
    frame: np.ndarray, lm: List[Tuple[int, int]]
) -> np.ndarray:
    png = _load_rgba("hat")
    if png is None:
        return frame
    lx = lm[_FACE_LEFT][0]
    rx = lm[_FACE_RIGHT][0]
    ty = lm[_FOREHEAD_TOP][1]
    face_w = abs(rx - lx)
    w = int(face_w * 1.3)
    h = max(1, int(w * png.shape[0] / png.shape[1]))
    cx = (lx + rx) // 2
    return _alpha_blend(frame, png, cx - w // 2, ty - h, w, h)


def overlay_mustache(
    frame: np.ndarray, lm: List[Tuple[int, int]]
) -> np.ndarray:
    png = _load_rgba("mustache")
    if png is None:
        return frame
    lx = lm[_MOUTH_LEFT][0]
    rx = lm[_MOUTH_RIGHT][0]
    ty = lm[_UPPER_LIP][1]
    mouth_w = abs(rx - lx)
    w = max(1, int(mouth_w * 1.5))
    h = max(1, int(w * png.shape[0] / png.shape[1]))
    cx = (lx + rx) // 2
    return _alpha_blend(frame, png, cx - w // 2, ty - h, w, h)


def apply_accessories(
    frame: np.ndarray,
    landmarks: Optional[List[Tuple[int, int]]],
    glasses: bool = False,
    hat: bool = False,
    mustache: bool = False,
) -> np.ndarray:
    """Apply enabled accessories to frame using face landmarks. No-op if landmarks is None."""
    if landmarks is None:
        return frame
    if glasses:
        frame = overlay_glasses(frame, landmarks)
    if hat:
        frame = overlay_hat(frame, landmarks)
    if mustache:
        frame = overlay_mustache(frame, landmarks)
    return frame
