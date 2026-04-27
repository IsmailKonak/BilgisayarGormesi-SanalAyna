import cv2
import numpy as np
from pathlib import Path
from typing import Optional

try:
    import onnxruntime as ort
except ImportError:
    ort = None  # type: ignore

MODELS_DIR = Path(__file__).parent.parent / "models"
INSWAPPER_PATH = MODELS_DIR / "inswapper_128.onnx"


# ---------------------------------------------------------------------------
# GPU detection
# ---------------------------------------------------------------------------

def _get_gpu_provider() -> Optional[str]:
    """
    Return the best available GPU execution provider name, or None if only
    CPU is available.

    Priority: CUDAExecutionProvider → DmlExecutionProvider → None
    DirectML (Dml) works on Windows via DirectX 12 — no CUDA required.
    """
    if ort is None:
        return None
    available = ort.get_available_providers()
    if "CUDAExecutionProvider" in available:
        return "CUDAExecutionProvider"
    if "DmlExecutionProvider" in available:
        return "DmlExecutionProvider"
    return None


def detect_gpu_mode() -> bool:
    return _get_gpu_provider() is not None


def has_inswapper_model() -> bool:
    return INSWAPPER_PATH.exists()


# ---------------------------------------------------------------------------
# Swapper implementations
# ---------------------------------------------------------------------------

class InsightFaceSwapper:
    """Full-quality swap via InsightFace + inswapper_128.onnx."""

    def __init__(self, gpu: bool) -> None:
        import insightface
        from insightface.app import FaceAnalysis

        gpu_provider = _get_gpu_provider()
        providers = (
            [gpu_provider, "CPUExecutionProvider"]
            if gpu and gpu_provider
            else ["CPUExecutionProvider"]
        )
        self._app = FaceAnalysis(name="buffalo_l", providers=providers)
        self._app.prepare(ctx_id=0 if gpu else -1, det_size=(640, 640))
        self._swapper = insightface.model_zoo.get_model(
            str(INSWAPPER_PATH), providers=providers
        )

    def swap(self, target: np.ndarray, source: np.ndarray) -> np.ndarray:
        src_faces = self._app.get(source)
        tgt_faces = self._app.get(target)
        if not src_faces or not tgt_faces:
            return target
        result = target.copy()
        for face in tgt_faces:
            result = self._swapper.get(result, face, src_faces[0], paste_back=True)
        return result


class LightweightSwapper:
    """
    Fallback when inswapper_128.onnx is absent.
    Uses MediaPipe FaceMesh + affine warp + Poisson seamless cloning.
    Quality is lower but requires no model download.
    """

    def swap(self, target: np.ndarray, source: np.ndarray) -> np.ndarray:
        from core.face_mesh import FaceMeshDetector

        def get_lm(img: np.ndarray):
            det = FaceMeshDetector()
            lm = det.get_landmarks(img)
            det.close()
            if lm is None:
                return None
            return np.array(lm, dtype=np.int32)

        src_lm = get_lm(source)
        tgt_lm = get_lm(target)
        if src_lm is None or tgt_lm is None:
            return target

        tgt_h, tgt_w = target.shape[:2]
        # Key triangle: left eye (#33), right eye (#263), nose tip (#1)
        tri_idx = [33, 263, 1]
        M = cv2.getAffineTransform(
            src_lm[tri_idx].astype(np.float32),
            tgt_lm[tri_idx].astype(np.float32),
        )
        warped = cv2.warpAffine(source, M, (tgt_w, tgt_h))

        hull = cv2.convexHull(tgt_lm)
        mask = np.zeros(target.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)

        rx, ry, rw, rh = cv2.boundingRect(hull)
        center = (rx + rw // 2, ry + rh // 2)
        try:
            return cv2.seamlessClone(warped, target, mask, center, cv2.NORMAL_CLONE)
        except cv2.error:
            return target


# ---------------------------------------------------------------------------
# Lazy singletons
# ---------------------------------------------------------------------------

_gpu_mode: Optional[bool] = None
_swapper_instance = None


def get_gpu_mode() -> bool:
    global _gpu_mode
    if _gpu_mode is None:
        _gpu_mode = detect_gpu_mode()
    return _gpu_mode


def get_swapper():
    global _swapper_instance
    if _swapper_instance is None:
        if has_inswapper_model():
            try:
                _swapper_instance = InsightFaceSwapper(gpu=get_gpu_mode())
            except Exception as e:
                print(f"[face_swap] InsightFace init failed ({e}), using lightweight fallback.")
                _swapper_instance = LightweightSwapper()
        else:
            print("[face_swap] inswapper_128.onnx not found — using lightweight fallback.")
            _swapper_instance = LightweightSwapper()
    return _swapper_instance


def swap_face(target: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Swap the face in *target* to match the face in *source*. Returns BGR array."""
    return get_swapper().swap(target, source)
