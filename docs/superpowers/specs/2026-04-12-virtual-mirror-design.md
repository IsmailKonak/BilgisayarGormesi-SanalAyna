# Virtual Mirror — Design Spec
**Date:** 2026-04-12  
**Project:** Bilgisayar Görmesi Proje2  
**Status:** Approved

---

## Overview

A real-time "virtual mirror" web application built with Python. The webcam feed is mirrored horizontally, processed with filters, enriched with virtual accessories overlaid on the face, and optionally swaps the user's face with an uploaded photo. A browser-based UI (Gradio) allows live control of all effects.

---

## Technology Stack

| Component | Library | Version |
|-----------|---------|---------|
| Python | — | 3.10 (changed from 3.11 for InsightFace wheel compatibility) |
| Package manager | uv | latest |
| Webcam / image processing | opencv-python | >=4.9 |
| Face detection & landmarks | mediapipe | 0.10.33 |
| Face swap (full) | insightface | 0.7.3 |
| Face swap inference | onnxruntime / onnxruntime-gpu | >=1.18 |
| UI & webcam streaming | gradio | >=4.44,<6 |
| Array ops | numpy | >=1.24,<2.0 |
| Image I/O | pillow | >=10.0 |

**Why Python 3.10:** InsightFace 0.7.3 ships an official `cp310-cp310-win_amd64.whl` on PyPI. Python 3.11 has no official wheel and requires either C++ build tools or a community wheel, adding fragility to a school demo.

**Why Gradio over Streamlit:** Gradio's `stream_every` parameter on `gr.Image(sources=["webcam"])` provides a simple polling-based streaming loop with zero WebRTC configuration. Latency is acceptable for all effects except heavy face swap on CPU (handled by on-capture-only mode).

**Why MediaPipe over dlib:** MediaPipe FaceMesh gives 468 landmarks, is actively maintained (0.10.33 in March 2026), installs cleanly on Windows, and requires no separate model download.

**Why InsightFace over custom swap:** InsightFace + inswapper_128.onnx is the de-facto standard lightweight face swap pipeline. It is MIT licensed, inference-only (no training), and produces visually convincing results at school project level.

---

## Project Structure

```
proje2/
├── main.py                  # Gradio app, entry point
├── core/
│   ├── __init__.py
│   ├── pipeline.py          # Master per-frame processing function
│   ├── filters.py           # grayscale, sepia, blur, sharpen filters
│   ├── accessories.py       # PNG alpha-blend overlay on face landmarks
│   ├── face_mesh.py         # MediaPipe FaceMesh singleton wrapper
│   └── face_swap.py         # InsightFace + lightweight fallback
├── assets/
│   ├── glasses.png          # RGBA transparent PNG
│   ├── hat.png
│   └── mustache.png
├── models/
│   └── README.txt           # Instructions: place inswapper_128.onnx here
├── captures/                # Auto-created; saved photos land here
├── .python-version          # 3.10
└── pyproject.toml
```

---

## Feature List (MVP)

1. **Mirror effect** — horizontal flip on every frame
2. **Filters** — None, Grayscale, Sepia, Blur, Sharpen, Edge Detect (6 options)
3. **Face detection** — MediaPipe FaceMesh, runs every frame when accessories or swap are active
4. **Accessories** — Glasses (required), Hat (optional), Mustache (optional); PNG alpha-blend using landmarks
5. **Active effect HUD** — current filter + accessory names rendered as text overlay on the frame
6. **Photo capture** — saves current processed frame to `captures/YYYYMMDD_HHMMSS.png`
7. **Face swap** — InsightFace if `models/inswapper_128.onnx` present; lightweight Poisson-blend fallback otherwise
8. **GPU / CPU mode** — auto-detected at startup; if GPU → swap every frame; if CPU → swap only at capture

---

## Architecture: Per-Frame Pipeline

```
Webcam frame (numpy BGR)
  │
  ├─[1] cv2.flip(frame, 1)                   # Mirror
  │
  ├─[2] apply_filter(frame, filter_name)     # core/filters.py
  │
  ├─[3] face_mesh.process(frame)             # core/face_mesh.py
  │       → landmarks (or None if no face)
  │
  ├─[4] overlay_accessories(frame, landmarks, active_accessories)
  │       # core/accessories.py — PNG alpha blend
  │
  ├─[5] if swap_enabled and source_face is not None:
  │       if GPU_MODE or capture_requested:
  │           face_swap.swap(frame, source_face)  # core/face_swap.py
  │
  ├─[6] draw_hud(frame, filter_name, accessories)  # text overlay
  │
  └─[7] return frame   →  Gradio display
              └─ if capture: save to captures/
```

---

## GPU Detection Logic

Runs once at application startup:

```python
def detect_gpu_mode() -> bool:
    try:
        import onnxruntime as ort
        return "CUDAExecutionProvider" in ort.get_available_providers()
    except Exception:
        return False
```

- If `True` → `GPU_MODE = True`, InsightFace uses `CUDAExecutionProvider`
- If `False` → `GPU_MODE = False`, InsightFace uses `CPUExecutionProvider`

**CUDA 13.1 note:** `onnxruntime-gpu` on PyPI supports CUDA 12.x. On a CUDA 13.1 system, `CUDAExecutionProvider` will likely not be available from the PyPI build, so the app will automatically fall back to CPU mode. For GPU acceleration on CUDA 13.1, the README will document the optional nightly install:  
`pip install --pre --index-url https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/ort-cuda-13-nightly/pypi/simple/ onnxruntime-gpu`

---

## Face Swap Modes

### Full Mode (InsightFace)
- Requires: `models/inswapper_128.onnx` (~530MB, downloaded manually from Hugging Face)
- Also requires: InsightFace downloads `buffalo_l` face analysis model on first run (~300MB, auto to `~/.insightface`)
- **GPU mode:** swap applied every frame in pipeline
- **CPU mode:** swap applied only when capture button is pressed (too slow for real-time)

### Lightweight Fallback (no model file)
- Uses MediaPipe landmarks to find face bounding triangles in source and target
- Applies Delaunay triangulation + affine warp + `cv2.seamlessClone` (Poisson blending)
- Quality is noticeably lower but visually demonstrates the concept
- Works on CPU, always real-time (fast enough)

---

## Accessory Overlay Details

All PNGs are RGBA (transparent background).

| Accessory | Landmark anchors | Scaling |
|-----------|-----------------|---------|
| Glasses | Left eye corner (#33) + Right eye corner (#263) | Width = eye-to-eye distance × 1.8 |
| Hat | Forehead top (#10) | Width = face width × 1.2, placed above forehead |
| Mustache | Upper lip center (#13) | Width = mouth width × 1.4 |

Alpha blending formula: `output = fg × alpha + bg × (1 - alpha)`

---

## Gradio UI Specification

```
gr.Blocks():
  gr.Row():
    gr.Column(scale=2):
      webcam = gr.Image(sources=["webcam"], streaming=True, type="numpy", mirror_webcam=False)
    gr.Column(scale=1):
      filter_dd    = gr.Dropdown(["None","Grayscale","Sepia","Blur","Sharpen","Edge"], value="None")
      glasses_cb   = gr.Checkbox(label="Gözlük")
      hat_cb       = gr.Checkbox(label="Şapka")
      mustache_cb  = gr.Checkbox(label="Bıyık")
      swap_cb      = gr.Checkbox(label="Yüz Değiştirme")
      source_img   = gr.Image(label="Kaynak Yüz", type="numpy", visible=False)  # shown when swap_cb=True
      capture_btn  = gr.Button("📸 Fotoğraf Çek")
  gr.Row():
    output_img   = gr.Image(label="Son Çekilen")
    download_btn = gr.DownloadButton(label="⬇ İndir")

webcam.stream(fn=process_frame, inputs=[webcam, filter_dd, glasses_cb, hat_cb, mustache_cb, swap_cb, source_img], outputs=[webcam], stream_every=0.033, time_limit=30)
capture_btn.click(fn=capture_frame, ...)
swap_cb.change(fn=toggle_source_visibility, ...)
```

---

## Installation Plan (uv)

```bash
# 1. Python sürümünü değiştir
echo "3.10" > .python-version
uv python pin 3.10

# 2. Temel bağımlılıklar
uv add opencv-python mediapipe==0.10.33 gradio numpy "pillow>=10" insightface==0.7.3

# 3. ONNX Runtime (CPU — her zaman çalışır)
uv add onnxruntime

# 4. Opsiyonel: GPU (CUDA 12.x için)
# uv add onnxruntime-gpu

# 5. Uygulama çalıştır
uv run python main.py
```

---

## Known Risks & Mitigations

| Risk | Olasılık | Çözüm |
|------|----------|-------|
| InsightFace cp310 wheel kurulum sorunu | Düşük | PyPI'da resmi cp310 wheel var |
| CUDA 13.1'de GPU çalışmama | Yüksek | CPU fallback otomatik devreye girer |
| inswapper_128.onnx indirilmemesi | Orta | Lightweight fallback aktif olur |
| Gradio streaming gecikmesi (CPU+swap) | Yüksek | CPU modunda swap sadece fotoğraf çekiminde |
| MediaPipe yüz bulamama | Düşük | Aksesuar sessizce atlanır, kamera akar |
| PNG aksesuar dosyaları eksik | Düşük | `assets/` klasörüne dahil edilecek |

---

## Out of Scope

- Sıfırdan model eğitimi
- Çoklu yüz tespiti (tek yüz varsayımı)
- Video kaydetme (sadece fotoğraf)
- Mobil / tablet destek
- Authentication veya kullanıcı yönetimi
