# Virtual Mirror Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a browser-based real-time virtual mirror app with face filters, PNG accessories, and face swap using Gradio + MediaPipe + InsightFace on Python 3.10.

**Architecture:** Webcam frames stream from the browser into a Gradio event handler; each frame is processed through a sequential pipeline (mirror → filter → landmarks → accessories → face swap → HUD) and returned as the live display. InsightFace with `inswapper_128.onnx` handles face swap when the model file is present; a Poisson-blend fallback runs otherwise. GPU mode auto-detected at startup.

**Tech Stack:** Python 3.10, uv, opencv-python, mediapipe==0.10.33, insightface==0.7.3, onnxruntime, gradio>=4.44,<6, numpy<2.0, pillow, pytest

---

## File Map

| File | Role |
|------|------|
| `.python-version` | Pin Python 3.10 |
| `pyproject.toml` | All dependencies + pytest config |
| `core/__init__.py` | Empty package marker |
| `core/filters.py` | 6 image filters, pure functions |
| `core/face_mesh.py` | MediaPipe FaceMesh singleton, returns landmark pixel coords |
| `core/accessories.py` | PNG alpha-blend overlay, one function per accessory |
| `core/face_swap.py` | GPU detection, InsightFaceSwapper, LightweightSwapper, lazy singletons |
| `core/pipeline.py` | `process_frame()` — calls all core modules in sequence |
| `main.py` | Gradio Blocks app, streaming handler, capture handler |
| `scripts/generate_assets.py` | Generates assets/*.png programmatically with Pillow |
| `assets/glasses.png` | RGBA glasses PNG (generated) |
| `assets/hat.png` | RGBA hat PNG (generated) |
| `assets/mustache.png` | RGBA mustache PNG (generated) |
| `models/README.txt` | Instructions to download inswapper_128.onnx |
| `tests/__init__.py` | Empty package marker |
| `tests/test_filters.py` | Unit tests for all filters |
| `tests/test_face_swap.py` | Unit tests for GPU detection + swap availability |
| `tests/test_pipeline.py` | Unit tests for pipeline logic (mirror, HUD, capture) |

---

## Task 1: Project Setup

**Files:**
- Modify: `.python-version`
- Modify: `pyproject.toml`
- Create: `core/__init__.py`
- Create: `models/README.txt`
- Create: `captures/.gitkeep`
- Create: `tests/__init__.py`

- [ ] **Step 1: Change Python version to 3.10**

Edit `.python-version` — replace its contents with:
```
3.10
```

- [ ] **Step 2: Update pyproject.toml with all dependencies**

Replace `pyproject.toml` entirely with:
```toml
[project]
name = "proje2"
version = "0.1.0"
description = "Sanal Ayna — Virtual Mirror"
readme = "README.md"
requires-python = ">=3.10,<3.11"
dependencies = [
    "opencv-python>=4.9",
    "mediapipe==0.10.33",
    "gradio>=4.44,<6",
    "numpy>=1.24,<2.0",
    "pillow>=10",
    "insightface==0.7.3",
    "onnxruntime>=1.18",
]

[tool.pytest.ini_options]
testpaths = ["tests"]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- [ ] **Step 3: Create empty package markers and directories**

Create `core/__init__.py` with empty contents:
```python
```

Create `tests/__init__.py` with empty contents:
```python
```

Create `captures/.gitkeep` with empty contents (ensures `captures/` is tracked by git):
```
```

- [ ] **Step 4: Create models/README.txt**

Create `models/README.txt`:
```
# Yüz Değiştirme Modeli

Bu klasöre inswapper_128.onnx dosyasını yerleştirin.

İndirme linki:
  https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx

Dosya boyutu: ~530 MB

Dosyayı indirip bu klasöre (models/) kopyalayın.
Model yoksa uygulama otomatik olarak hafif fallback moduna geçer.

buffalo_l yüz analiz modeli InsightFace tarafından ilk çalıştırmada
~/.insightface/models/ klasörüne otomatik indirilir (~300 MB).
```

- [ ] **Step 5: Install dependencies**

```bash
uv python pin 3.10
uv sync
```

Expected: all packages install without error. InsightFace wheel `insightface-0.7.3-cp310-cp310-win_amd64.whl` installs from PyPI without compilation.

- [ ] **Step 6: Verify install**

```bash
uv run python -c "import cv2, mediapipe, insightface, gradio, onnxruntime; print('OK')"
```

Expected output: `OK`

- [ ] **Step 7: Commit**

```bash
git add .python-version pyproject.toml core/__init__.py tests/__init__.py models/README.txt captures/.gitkeep
git commit -m "chore: project setup, Python 3.10, add all dependencies"
```

---

## Task 2: Generate PNG Assets

**Files:**
- Create: `scripts/generate_assets.py`
- Create: `assets/glasses.png` (output of script)
- Create: `assets/hat.png` (output of script)
- Create: `assets/mustache.png` (output of script)

- [ ] **Step 1: Create the asset generation script**

Create `scripts/generate_assets.py`:
```python
"""Generate simple RGBA PNG accessories for the virtual mirror app.
Run once: uv run python scripts/generate_assets.py
"""
from pathlib import Path
from PIL import Image, ImageDraw

ASSETS = Path(__file__).parent.parent / "assets"
ASSETS.mkdir(exist_ok=True)


def make_glasses(path: Path, w: int = 320, h: int = 110) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Left lens
    d.ellipse([8, 8, 130, 102], outline=(20, 20, 20, 240), width=7)
    # Right lens
    d.ellipse([190, 8, 312, 102], outline=(20, 20, 20, 240), width=7)
    # Bridge
    d.line([130, 55, 190, 55], fill=(20, 20, 20, 240), width=5)
    # Left temple arm
    d.line([8, 55, 0, 55], fill=(20, 20, 20, 240), width=5)
    # Right temple arm
    d.line([312, 55, 320, 55], fill=(20, 20, 20, 240), width=5)
    img.save(path)
    print(f"  Created {path}")


def make_hat(path: Path, w: int = 300, h: int = 260) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Brim (ellipse at bottom)
    d.ellipse([0, 195, 300, 255], fill=(35, 22, 10, 235))
    # Crown (rectangle)
    d.rectangle([55, 25, 245, 205], fill=(35, 22, 10, 235))
    # Hat band
    d.rectangle([55, 172, 245, 198], fill=(110, 65, 20, 235))
    img.save(path)
    print(f"  Created {path}")


def make_mustache(path: Path, w: int = 220, h: int = 90) -> None:
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    # Left lobe
    d.ellipse([5, 8, 118, 82], fill=(45, 28, 15, 235))
    # Right lobe
    d.ellipse([102, 8, 215, 82], fill=(45, 28, 15, 235))
    img.save(path)
    print(f"  Created {path}")


if __name__ == "__main__":
    print("Generating assets...")
    make_glasses(ASSETS / "glasses.png")
    make_hat(ASSETS / "hat.png")
    make_mustache(ASSETS / "mustache.png")
    print("Done.")
```

- [ ] **Step 2: Run the script**

```bash
uv run python scripts/generate_assets.py
```

Expected output:
```
Generating assets...
  Created .../assets/glasses.png
  Created .../assets/hat.png
  Created .../assets/mustache.png
Done.
```

- [ ] **Step 3: Verify files were created**

```bash
uv run python -c "
from pathlib import Path
for f in ['glasses', 'hat', 'mustache']:
    p = Path('assets') / f'{f}.png'
    assert p.exists(), f'{p} missing'
    print(f'{p}: OK ({p.stat().st_size} bytes)')
"
```

Expected: all three files listed with non-zero sizes.

- [ ] **Step 4: Commit**

```bash
git add scripts/generate_assets.py assets/glasses.png assets/hat.png assets/mustache.png
git commit -m "feat: add PNG accessory asset generator and generated assets"
```

---

## Task 3: Filters Module (TDD)

**Files:**
- Create: `tests/test_filters.py`
- Create: `core/filters.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_filters.py`:
```python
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
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_filters.py -v
```

Expected: `ImportError: cannot import name 'apply_filter' from 'core.filters'` (file does not exist yet).

- [ ] **Step 3: Implement core/filters.py**

Create `core/filters.py`:
```python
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
```

- [ ] **Step 4: Run tests — expect all pass**

```bash
uv run pytest tests/test_filters.py -v
```

Expected: `12 passed` (all green).

- [ ] **Step 5: Commit**

```bash
git add core/filters.py tests/test_filters.py
git commit -m "feat: add image filters module with TDD (grayscale, sepia, blur, sharpen, edge)"
```

---

## Task 4: FaceMesh Wrapper

**Files:**
- Create: `core/face_mesh.py`

> No meaningful unit test without a real face image. Integration is validated in Task 7 (pipeline test with mock).

- [ ] **Step 1: Create core/face_mesh.py**

```python
import cv2
import mediapipe as mp
import numpy as np
from typing import List, Optional, Tuple


class FaceMeshDetector:
    """Wraps MediaPipe FaceMesh. Returns landmark pixel coordinates."""

    def __init__(self) -> None:
        self._mesh = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def get_landmarks(
        self, frame_bgr: np.ndarray
    ) -> Optional[List[Tuple[int, int]]]:
        """
        Process a BGR frame.
        Returns a list of 478 (x, y) pixel tuples (refine_landmarks=True gives 478),
        or None if no face is detected.
        """
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        results = self._mesh.process(rgb)
        if not results.multi_face_landmarks:
            return None
        h, w = frame_bgr.shape[:2]
        return [
            (int(p.x * w), int(p.y * h))
            for p in results.multi_face_landmarks[0].landmark
        ]

    def close(self) -> None:
        self._mesh.close()


# Module-level lazy singleton — created once on first use
_instance: Optional[FaceMeshDetector] = None


def get_detector() -> FaceMeshDetector:
    global _instance
    if _instance is None:
        _instance = FaceMeshDetector()
    return _instance
```

- [ ] **Step 2: Smoke-test the import**

```bash
uv run python -c "from core.face_mesh import get_detector; d = get_detector(); print('FaceMesh OK')"
```

Expected: `FaceMesh OK` (MediaPipe initialises without error).

- [ ] **Step 3: Commit**

```bash
git add core/face_mesh.py
git commit -m "feat: add MediaPipe FaceMesh wrapper with lazy singleton"
```

---

## Task 5: Accessories Module

**Files:**
- Create: `core/accessories.py`

- [ ] **Step 1: Create core/accessories.py**

```python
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
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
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
    return _alpha_blend(frame, png, cx - w // 2, ty, w, h)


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
```

- [ ] **Step 2: Smoke-test the import**

```bash
uv run python -c "from core.accessories import apply_accessories; print('Accessories OK')"
```

Expected: `Accessories OK`

- [ ] **Step 3: Commit**

```bash
git add core/accessories.py
git commit -m "feat: add PNG accessory overlay module (glasses, hat, mustache)"
```

---

## Task 6: Face Swap Module (TDD)

**Files:**
- Create: `tests/test_face_swap.py`
- Create: `core/face_swap.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_face_swap.py`:
```python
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
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_face_swap.py -v
```

Expected: `ImportError: cannot import name 'detect_gpu_mode' from 'core.face_swap'`

- [ ] **Step 3: Implement core/face_swap.py**

Create `core/face_swap.py`:
```python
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

def detect_gpu_mode() -> bool:
    """Returns True when onnxruntime can use CUDAExecutionProvider."""
    if ort is None:
        return False
    try:
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False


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

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if gpu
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
        import mediapipe as mp

        def get_lm(img: np.ndarray):
            with mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True,
                max_num_faces=1,
                min_detection_confidence=0.5,
            ) as mesh:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                res = mesh.process(rgb)
                if not res.multi_face_landmarks:
                    return None
                h, w = img.shape[:2]
                return np.array(
                    [(int(p.x * w), int(p.y * h))
                     for p in res.multi_face_landmarks[0].landmark],
                    dtype=np.int32,
                )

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
```

- [ ] **Step 4: Run tests — expect all pass**

```bash
uv run pytest tests/test_face_swap.py -v
```

Expected: `5 passed`

- [ ] **Step 5: Commit**

```bash
git add core/face_swap.py tests/test_face_swap.py
git commit -m "feat: add face swap module (InsightFace + Poisson fallback, GPU auto-detect)"
```

---

## Task 7: Pipeline Module (TDD)

**Files:**
- Create: `tests/test_pipeline.py`
- Create: `core/pipeline.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_pipeline.py`:
```python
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
```

- [ ] **Step 2: Run tests — expect failure**

```bash
uv run pytest tests/test_pipeline.py -v
```

Expected: `ImportError: cannot import name 'draw_hud' from 'core.pipeline'`

- [ ] **Step 3: Implement core/pipeline.py**

Create `core/pipeline.py`:
```python
import cv2
import numpy as np
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from core.filters import apply_filter
from core.face_mesh import get_detector
from core.accessories import apply_accessories
from core.face_swap import swap_face, get_gpu_mode, has_inswapper_model

CAPTURES_DIR = Path(__file__).parent.parent / "captures"
CAPTURES_DIR.mkdir(exist_ok=True)


def draw_hud(
    frame: np.ndarray,
    filter_name: str,
    glasses: bool,
    hat: bool,
    mustache: bool,
    swap_enabled: bool,
) -> np.ndarray:
    """Render active effect names as a white-outlined text overlay."""
    lines = []
    if filter_name != "None":
        lines.append(f"Filtre: {filter_name}")
    active_acc = [label for label, on in [("Gözlük", glasses), ("Şapka", hat), ("Bıyık", mustache)] if on]
    if active_acc:
        lines.append("Aksesuar: " + ", ".join(active_acc))
    if swap_enabled:
        gpu_label = "GPU" if get_gpu_mode() else "CPU"
        model_label = "InsightFace" if has_inswapper_model() else "Fallback"
        lines.append(f"Yüz Değiştirme: {model_label} [{gpu_label}]")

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

    # [3] Face landmarks (only when at least one downstream step needs them)
    need_face = glasses or hat or mustache or swap_enabled
    landmarks = None
    if need_face:
        landmarks = get_detector().get_landmarks(frame)

    # [4a] Accessories
    frame = apply_accessories(frame, landmarks, glasses=glasses, hat=hat, mustache=mustache)

    # [4b] Face swap — real-time on GPU, or on capture only on CPU
    if swap_enabled and source_face is not None:
        if get_gpu_mode() or capture:
            frame = swap_face(frame, source_face)

    # [5] HUD
    frame = draw_hud(frame, filter_name, glasses, hat, mustache, swap_enabled)

    # [6] Capture
    capture_path: Optional[str] = None
    if capture:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        capture_path = str(CAPTURES_DIR / f"{ts}.png")
        cv2.imwrite(capture_path, frame)

    return frame, capture_path
```

- [ ] **Step 4: Run tests — expect all pass**

```bash
uv run pytest tests/test_pipeline.py -v
```

Expected: `9 passed`

- [ ] **Step 5: Run the full test suite**

```bash
uv run pytest -v
```

Expected: all tests pass (test_filters + test_face_swap + test_pipeline).

- [ ] **Step 6: Commit**

```bash
git add core/pipeline.py tests/test_pipeline.py
git commit -m "feat: add master pipeline module with TDD"
```

---

## Task 8: Gradio UI

**Files:**
- Modify: `main.py`

- [ ] **Step 1: Write main.py**

Replace `main.py` entirely with:
```python
import gradio as gr
import numpy as np
from core.pipeline import process_frame
from core.filters import FILTER_NAMES

# Store the most recent processed frame so the capture button can grab it
_last_frame: np.ndarray | None = None


def stream_handler(
    frame: np.ndarray | None,
    filter_name: str,
    glasses: bool,
    hat: bool,
    mustache: bool,
    swap_enabled: bool,
    source_face: np.ndarray | None,
) -> np.ndarray | None:
    global _last_frame
    if frame is None:
        return None
    processed, _ = process_frame(
        frame,
        filter_name=filter_name,
        glasses=glasses,
        hat=hat,
        mustache=mustache,
        swap_enabled=swap_enabled,
        source_face=source_face,
    )
    _last_frame = processed
    return processed


def capture_handler(
    filter_name: str,
    glasses: bool,
    hat: bool,
    mustache: bool,
    swap_enabled: bool,
    source_face: np.ndarray | None,
) -> tuple:
    global _last_frame
    if _last_frame is None:
        return None, None
    _, path = process_frame(
        _last_frame.copy(),
        filter_name=filter_name,
        glasses=glasses,
        hat=hat,
        mustache=mustache,
        swap_enabled=swap_enabled,
        source_face=source_face,
        capture=True,
    )
    return _last_frame, path


def toggle_source_visibility(swap_enabled: bool):
    return gr.update(visible=swap_enabled)


with gr.Blocks(title="Sanal Ayna", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Sanal Ayna")

    with gr.Row():
        # --- Left: live processed view + webcam input ---
        with gr.Column(scale=3):
            processed_view = gr.Image(
                label="Canlı Önizleme",
                type="numpy",
                interactive=False,
            )
            webcam = gr.Image(
                sources=["webcam"],
                streaming=True,
                type="numpy",
                mirror_webcam=False,
                label="Kamera (kaynak)",
            )

        # --- Right: controls ---
        with gr.Column(scale=1):
            filter_dd = gr.Dropdown(
                choices=FILTER_NAMES,
                value="None",
                label="Filtre",
            )
            gr.Markdown("**Aksesuarlar**")
            glasses_cb  = gr.Checkbox(label="Gözlük")
            hat_cb      = gr.Checkbox(label="Şapka")
            mustache_cb = gr.Checkbox(label="Bıyık")

            gr.Markdown("**Yüz Değiştirme**")
            swap_cb    = gr.Checkbox(label="Etkinleştir")
            source_img = gr.Image(
                label="Kaynak Yüz (PNG/JPG)",
                type="numpy",
                visible=False,
            )
            capture_btn = gr.Button("Fotoğraf Çek", variant="primary")

    with gr.Row():
        output_img   = gr.Image(label="Son Çekilen Fotoğraf", interactive=False)
        download_btn = gr.File(label="İndir")

    # --- Event wiring ---
    swap_cb.change(
        fn=toggle_source_visibility,
        inputs=[swap_cb],
        outputs=[source_img],
    )

    webcam.stream(
        fn=stream_handler,
        inputs=[webcam, filter_dd, glasses_cb, hat_cb, mustache_cb, swap_cb, source_img],
        outputs=[processed_view],
        stream_every=0.033,
        time_limit=60,
    )

    capture_btn.click(
        fn=capture_handler,
        inputs=[filter_dd, glasses_cb, hat_cb, mustache_cb, swap_cb, source_img],
        outputs=[output_img, download_btn],
    )


if __name__ == "__main__":
    demo.launch()
```

- [ ] **Step 2: Run the app and verify in browser**

```bash
uv run python main.py
```

Expected output includes a local URL like `http://127.0.0.1:7860`. Open it.

Manual verification checklist:
- [ ] Webcam permissions dialog appears
- [ ] After allowing, camera feed appears in "Kamera (kaynak)"
- [ ] "Canlı Önizleme" shows mirrored, processed frames
- [ ] Changing filter dropdown updates the preview
- [ ] Checking "Gözlük" overlays glasses when a face is visible
- [ ] Checking "Yüz Değiştirme" reveals the source face upload field
- [ ] "Fotoğraf Çek" saves to `captures/` and shows result below

- [ ] **Step 3: Commit**

```bash
git add main.py
git commit -m "feat: add Gradio UI with webcam streaming, filters, accessories, face swap, capture"
```

---

## Task 9: README and Final Polish

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Write README.md**

```markdown
# Sanal Ayna — Virtual Mirror

Gerçek zamanlı sanal ayna uygulaması. Webcam görüntüsü üzerinde filtreler,
yüz aksesuarları ve yüz değiştirme özelliklerini tarayıcıdan kontrol edin.

## Kurulum

Python 3.10 ve [uv](https://docs.astral.sh/uv/) gereklidir.

```bash
uv sync
uv run python scripts/generate_assets.py
uv run python main.py
```

Tarayıcı otomatik açılmaz; çıktıdaki adresi açın (varsayılan: http://127.0.0.1:7860).

## Yüz Değiştirme Modeli (Opsiyonel)

Tam kalite yüz değiştirme için `inswapper_128.onnx` dosyasını indirin:

```
https://huggingface.co/ezioruan/inswapper_128.onnx/resolve/main/inswapper_128.onnx
```

İndirdiğiniz dosyayı `models/` klasörüne kopyalayın (~530 MB).
Model yoksa uygulama hafif fallback modunda çalışır.

buffalo_l yüz analiz modeli ilk çalıştırmada otomatik indirilir (~300 MB).

## GPU Notu

CUDA 12.x: `uv add onnxruntime-gpu` komutuyla GPU hızlandırmayı etkinleştirin.

CUDA 13.x: PyPI'daki stabil paket CUDA 13 desteklemiyor.
Nightly kurulum için:
```bash
pip install --pre --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ort-cuda-13-nightly/pypi/simple/ onnxruntime-gpu
```
GPU yoksa veya uyumsuzsa uygulama otomatik olarak CPU moduna geçer.

## Testler

```bash
uv run pytest -v
```

## Özellikler

| Özellik | Detay |
|---------|-------|
| Ayna efekti | Her frame yatay çevrilir |
| Filtreler | None, Grayscale, Sepia, Blur, Sharpen, Edge |
| Aksesuarlar | Gözlük, Şapka, Bıyık (PNG overlay) |
| Yüz değiştirme | InsightFace (model varsa) veya Poisson blend fallback |
| GPU modu | Otomatik tespit; GPU varsa gerçek zamanlı swap |
| Fotoğraf çekme | `captures/` klasörüne PNG olarak kaydedilir |
```

- [ ] **Step 2: Run full test suite one final time**

```bash
uv run pytest -v
```

Expected: all tests pass.

- [ ] **Step 3: Final commit**

```bash
git add README.md
git commit -m "docs: add README with setup instructions and feature overview"
```

---

## Self-Review

**Spec coverage check:**

| Spec requirement | Task |
|-----------------|------|
| Webcam + mirror | Task 7 (`main.py`), Task 7 pipeline `cv2.flip` |
| 6 filters | Task 3 |
| FaceMesh landmarks | Task 4 |
| Glasses (required) | Task 5 |
| Hat, mustache (optional) | Task 5 |
| HUD overlay | Task 7 (`draw_hud`) |
| Photo capture + save | Task 7 (`process_frame capture=True`) |
| Face swap — InsightFace | Task 6 (`InsightFaceSwapper`) |
| Face swap — fallback | Task 6 (`LightweightSwapper`) |
| GPU real-time / CPU on-capture | Task 6 + Task 7 pipeline |
| Source face via upload | Task 8 (`source_img` component) |
| Gradio browser UI | Task 8 |
| PNG assets | Task 2 |
| Model download docs | Task 1 + Task 9 |

All spec requirements covered. ✓

**Placeholder scan:** No TBD, TODO, or incomplete steps. ✓

**Type consistency:**
- `get_detector()` → `FaceMeshDetector` used in `core/pipeline.py` ✓
- `apply_accessories(frame, landmarks, glasses, hat, mustache)` — signature matches all call sites ✓
- `process_frame()` return type `(np.ndarray | None, str | None)` — consistent in `main.py` ✓
- `swap_face(target, source)` — called correctly in `pipeline.py` ✓
