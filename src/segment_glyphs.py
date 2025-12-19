# src/segment_glyphs.py
import cv2
from pathlib import Path
import numpy as np
import csv

# ----------------- CONFIG (tune these) -----------------
IMG = Path("dataset/source_images/truth.jpg")
OUT = Path("crops")
OUT.mkdir(exist_ok=True)

MIN_AREA = 1500
PAD = 6
ADAPTIVE_BLOCK = 21
ADAPTIVE_C = 8
MORPH_KERNEL_SIZE = (5,5)
MIN_BOXES_ACCEPT = 12
PREVIEW_MAX_DIM = 1200
# ------------------------------------------------------

def save_preview(img_color, boxes, out_path):
    vis = img_color.copy()
    for i,(x,y,w,h) in enumerate(boxes):
        cv2.rectangle(vis, (x,y), (x+w, y+h), (0,255,0), 2)
        cv2.putText(vis, str(i), (x, y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    cv2.imwrite(str(out_path), vis)

def detect_boxes(gray, method="adaptive"):
    if method == "adaptive":
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        th = cv2.adaptiveThreshold(
            blur, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY_INV,
            ADAPTIVE_BLOCK, ADAPTIVE_C
        )
    elif method == "otsu":
        blur = cv2.GaussianBlur(gray, (5,5), 0)
        _, th = cv2.threshold(
            blur, 0, 255,
            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        raise ValueError("Unknown method")

    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, MORPH_KERNEL_SIZE)
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=2)

    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if w * h < MIN_AREA:
            continue
        boxes.append((x,y,w,h))

    boxes = sorted(boxes, key=lambda b: (b[1]//50, b[0]))
    return boxes, th

def main():
    if not IMG.exists():
        raise SystemExit(f"Image not found: {IMG.resolve()}")

    img = cv2.imread(str(IMG))
    if img is None:
        raise SystemExit(f"Failed to read image (cv2 returned None): {IMG.resolve()}")

    h0,w0 = img.shape[:2]
    scale = PREVIEW_MAX_DIM / max(h0,w0) if max(h0,w0) > PREVIEW_MAX_DIM else 1.0
    if scale < 1.0:
        img = cv2.resize(img, (int(w0*scale), int(h0*scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    boxes, th = detect_boxes(gray, method="adaptive")
    print(f"[adaptive] detected {len(boxes)} boxes")

    if len(boxes) < MIN_BOXES_ACCEPT:
        boxes_otsu, th_otsu = detect_boxes(gray, method="otsu")
        print(f"[otsu fallback] detected {len(boxes_otsu)} boxes")
        if len(boxes_otsu) >= MIN_BOXES_ACCEPT and len(boxes_otsu) > len(boxes):
            boxes = boxes_otsu
            th = th_otsu

    if len(boxes) == 0:
        debug_path = OUT/"threshold_debug.png"
        cv2.imwrite(str(debug_path), th)
        raise SystemExit(f"No boxes detected. Saved threshold to {debug_path}")

    preview_path = OUT/"preview_detected.png"
    save_preview(img, boxes, preview_path)
    print(f"Saved preview with boxes: {preview_path}")

    meta = []
    for i, (x,y,w,h) in enumerate(boxes):
        x0 = max(0, x - PAD)
        y0 = max(0, y - PAD)
        x1 = min(img.shape[1], x + w + PAD)
        y1 = min(img.shape[0], y + h + PAD)
        crop = gray[y0:y1, x0:x1]

        preview_crop = cv2.resize(
            crop,
            (128, max(32, int(128 * crop.shape[0] / max(1,crop.shape[1])))),
            interpolation=cv2.INTER_AREA
        )

        fn = OUT / f"crop_{i:03d}.png"
        cv2.imwrite(str(fn), preview_crop)
        meta.append((i, x, y, w, h, fn.name))

    with open(OUT/"boxes.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["idx","x","y","w","h","file"])
        w.writerows(meta)

    print(f"Saved {len(meta)} crops into {OUT}.")
    print("Boxes (idx, x, y, w, h):")
    for rec in meta:
        print(rec[:5])

if __name__ == "__main__":
    main()