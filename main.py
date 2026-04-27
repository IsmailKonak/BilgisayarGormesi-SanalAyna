"""
Sanal Ayna — Virtual Mirror
Çalıştır: uv run python main.py
Yüz değiştirme için: uv run python main.py --source yuz.jpg

Klavye kontrolleri:
  f        → filtre değiştir (None → Grayscale → Sepia → Blur → Sharpen → Edge → ...)
  g        → gözlük aç/kapat
  h        → şapka aç/kapat
  m        → bıyık aç/kapat
  s        → yüz değiştirme aç/kapat (--source ile kaynak yüz gerekli)
  SPACE    → fotoğraf çek (captures/ klasörüne kaydeder)
  q / ESC  → çıkış
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path

from core.pipeline import process_frame
from core.filters import FILTER_NAMES


def parse_args():
    p = argparse.ArgumentParser(description="Sanal Ayna")
    p.add_argument(
        "--source", "-s",
        metavar="DOSYA",
        help="Yüz değiştirme için kaynak yüz fotoğrafı (PNG/JPG)",
    )
    p.add_argument(
        "--camera", "-c",
        type=int,
        default=0,
        help="Kamera indeksi (varsayılan: 0)",
    )
    return p.parse_args()


def draw_controls_overlay(frame: np.ndarray, state: dict) -> np.ndarray:
    """Alt köşeye klavye kısayollarını yaz."""
    h, w = frame.shape[:2]
    lines = [
        f"[f] Filtre: {state['filter']}",
        f"[g] Gozluk: {'ON' if state['glasses'] else 'off'}",
        f"[h] Sapka:  {'ON' if state['hat'] else 'off'}",
        f"[m] Biyik:  {'ON' if state['mustache'] else 'off'}",
        f"[b] BG Blur:{'ON' if state['bg_blur'] else 'off'}",
        f"[s] Swap:   {'ON' if state['swap'] else 'off'}",
        "[SPACE] Fotograf cek   [q] Cikis",
    ]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1
    line_h = 18
    pad = 8
    y_start = h - pad - len(lines) * line_h

    for i, line in enumerate(lines):
        y = y_start + i * line_h
        cv2.putText(frame, line, (pad, y), font, scale, (0, 0, 0), thickness + 1, cv2.LINE_AA)
        cv2.putText(frame, line, (pad, y), font, scale, (200, 255, 200), thickness, cv2.LINE_AA)
    return frame


def main():
    args = parse_args()

    # Kaynak yüz yükle (opsiyonel)
    source_face = None
    if args.source:
        path = Path(args.source)
        if not path.exists():
            print(f"HATA: '{args.source}' bulunamadı.")
            sys.exit(1)
        source_face = cv2.imread(str(path))
        if source_face is None:
            print(f"HATA: '{args.source}' okunamadı.")
            sys.exit(1)
        print(f"Kaynak yüz yüklendi: {args.source}")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        print(f"HATA: Kamera {args.camera} açılamadı.")
        sys.exit(1)

    # İstenen çözünürlük
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    state = {
        "filter":   "None",
        "glasses":  False,
        "hat":      False,
        "mustache": False,
        "swap":     False,
        "bg_blur":  False,
    }
    filter_idx = 0

    print("Sanal Ayna başlatıldı.")
    print("  f=filtre  g=gözlük  h=şapka  m=bıyık  s=swap  SPACE=çek  q=çıkış")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("HATA: Kameradan frame alınamadı.")
            break

        processed, _ = process_frame(
            frame,
            filter_name=state["filter"],
            glasses=state["glasses"],
            hat=state["hat"],
            mustache=state["mustache"],
            swap_enabled=state["swap"],
            source_face=source_face if state["swap"] else None,
            bg_blur=state["bg_blur"],
        )

        draw_controls_overlay(processed, state)
        cv2.imshow("Sanal Ayna  (q=cikis)", processed)

        key = cv2.waitKey(1) & 0xFF

        if key in (ord("q"), 27):   # q veya ESC
            break
        elif key == ord("f"):
            filter_idx = (filter_idx + 1) % len(FILTER_NAMES)
            state["filter"] = FILTER_NAMES[filter_idx]
        elif key == ord("g"):
            state["glasses"] = not state["glasses"]
        elif key == ord("h"):
            state["hat"] = not state["hat"]
        elif key == ord("m"):
            state["mustache"] = not state["mustache"]
        elif key == ord("b"):
            state["bg_blur"] = not state["bg_blur"]
        elif key == ord("s"):
            if source_face is None:
                print("Swap için --source parametresiyle bir yüz fotoğrafı ver.")
            else:
                state["swap"] = not state["swap"]
        elif key == ord(" "):
            _, path = process_frame(
                frame,
                filter_name=state["filter"],
                glasses=state["glasses"],
                hat=state["hat"],
                mustache=state["mustache"],
                swap_enabled=state["swap"],
                source_face=source_face if state["swap"] else None,
                bg_blur=state["bg_blur"],
                capture=True,
            )
            if path:
                print(f"Kaydedildi: {path}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
