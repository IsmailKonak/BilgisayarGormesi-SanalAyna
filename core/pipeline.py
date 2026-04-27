import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from core.filters import apply_filter
from core.face_mesh import get_detector
from core.accessories import apply_accessories
from core.face_swap import swap_face, get_gpu_mode, has_inswapper_model, _get_gpu_provider

_FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58, 132,
    93, 234, 127, 162, 21, 54, 103, 67, 109,
]


def blur_background(frame: np.ndarray, lm, strength: int = 35) -> np.ndarray:
    h, w     = frame.shape[:2]
    oval_pts = np.array([lm[i] for i in _FACE_OVAL], dtype=np.int32)
    mask     = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(oval_pts), 255)
    kernel  = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (60, 60))
    mask    = cv2.dilate(mask, kernel)
    mask    = cv2.GaussianBlur(mask, (61, 61), 0)
    ksize   = strength | 1
    blurred = cv2.GaussianBlur(frame, (ksize, ksize), 0)
    alpha   = mask[:, :, np.newaxis] / 255.0
    return np.clip(
        frame.astype(np.float32) * alpha + blurred.astype(np.float32) * (1.0 - alpha),
        0, 255,
    ).astype(np.uint8)

CAPTURES_DIR = Path(__file__).parent.parent / "captures"
CAPTURES_DIR.mkdir(exist_ok=True)


def draw_hud(
    frame: np.ndarray,
    filter_name: str,
    glasses: bool,
    hat: bool,
    mustache: bool,
    swap_enabled: bool,
    bg_blur: bool = False,
) -> np.ndarray:
    """Render active effect names as a white-outlined text overlay."""
    lines = []
    if filter_name != "None":
        lines.append(f"Filtre: {filter_name}")
    active_acc = [label for label, on in [("Gozluk", glasses), ("Sapka", hat), ("Biyik", mustache)] if on]
    if active_acc:
        lines.append("Aksesuar: " + ", ".join(active_acc))
    if bg_blur:
        lines.append("Arka plan: Blur")
    if swap_enabled:
        provider = _get_gpu_provider()
        if provider == "CUDAExecutionProvider":
            gpu_label = "CUDA"
        elif provider == "DmlExecutionProvider":
            gpu_label = "DirectML"
        else:
            gpu_label = "CPU"
        model_label = "InsightFace" if has_inswapper_model() else "Fallback"
        lines.append(f"Yuz Degistirme: {model_label} [{gpu_label}]")

    for i, text in enumerate(lines):
        y = 30 + i * 28
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)
    return frame


def process_frame(
    frame: Optional[np.ndarray],
    filter_name: str = "None",
    glasses: bool = False,
    hat: bool = False,
    mustache: bool = False,
    swap_enabled: bool = False,
    source_face: Optional[np.ndarray] = None,
    bg_blur: bool = False,
    capture: bool = False,
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """
    Master pipeline.

    Returns:
        (processed_frame, capture_path_or_None)
    """
    if frame is None:
        return None, None

    # [1] Mirror
    frame = cv2.flip(frame, 1)

    # [2] Filter
    frame = apply_filter(frame, filter_name)

    # [3] Face landmarks (when any downstream step needs them)
    need_face = glasses or hat or mustache or swap_enabled or bg_blur
    landmarks = None
    if need_face:
        landmarks = get_detector().get_landmarks(frame)

    # [4a] Background blur
    if bg_blur and landmarks is not None:
        frame = blur_background(frame, landmarks)

    # [4b] Accessories
    frame = apply_accessories(frame, landmarks, glasses=glasses, hat=hat, mustache=mustache)

    # [4c] Face swap — always live when enabled
    if swap_enabled and source_face is not None:
        frame = swap_face(frame, source_face)

    # [5] HUD
    frame = draw_hud(frame, filter_name, glasses, hat, mustache, swap_enabled, bg_blur)

    # [6] Capture
    capture_path: Optional[str] = None
    if capture:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_path = str(CAPTURES_DIR / f"{ts}.png")
        # cv2.imwrite may fail with non-ASCII paths on Windows
        # Use imencode + write as bytes instead
        success, buf = cv2.imencode(".png", frame)
        if success:
            with open(capture_path, "wb") as f:
                f.write(buf.tobytes())

    return frame, capture_path
