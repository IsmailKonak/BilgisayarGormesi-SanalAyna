import cv2
import numpy as np

FILTER_NAMES = ["None", "Grayscale", "Sepia", "Blur", "Sharpen", "Edge"]

_SEPIA_KERNEL = np.array(
    [[0.272, 0.534, 0.131],
     [0.349, 0.686, 0.168],
     [0.393, 0.769, 0.189]],
    dtype=np.float64,
)

_SHARPEN_KERNEL = np.array(
    [[0, -1, 0],
     [-1, 5, -1],
     [0, -1, 0]],
    dtype=np.float32,
)


def apply_filter(frame: np.ndarray, name: str) -> np.ndarray:
    """Apply a named filter to a BGR frame. Returns a new BGR uint8 array."""
    if name == "None":
        return frame
    if name == "Grayscale":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    if name == "Sepia":
        out = cv2.transform(frame.astype(np.float64), _SEPIA_KERNEL)
        return np.clip(out, 0, 255).astype(np.uint8)
    if name == "Blur":
        return cv2.GaussianBlur(frame, (21, 21), 0)
    if name == "Sharpen":
        return cv2.filter2D(frame, -1, _SHARPEN_KERNEL)
    if name == "Edge":
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 100, 200)
        return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return frame
