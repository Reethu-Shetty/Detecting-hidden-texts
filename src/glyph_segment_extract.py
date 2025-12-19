# src/glyph_segment_extract.py
import cv2, os, numpy as np
from pathlib import Path

SRC = Path("../dataset/source_images")
OUT = Path("../dataset/crops_raw")
OUT.mkdir(parents=True, exist_ok=True)

min_area = 200   # adjust if glyphs too small
pad = 4

cnt = 0
for p in sorted(SRC.glob(".")):
    img = cv2.imread(str(p))
    if img is None: 
        continue
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # adaptive threshold + morphological to get glyphs
    th = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV,25,10)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))
    th = cv2.morphologyEx(th, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in contours:
        x,y,w,h = cv2.boundingRect(c)
        if w*h < min_area: 
            continue
        x0 = max(0, x-pad); y0 = max(0, y-pad)
        x1 = min(img.shape[1], x+w+pad); y1 = min(img.shape[0], y+h+pad)
        crop = img[y0:y1, x0:x1]
        # save grayscale crop
        outp = OUT / f"crop_{cnt:06d}.png"
        cv2.imwrite(str(outp), cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
        cnt += 1
print("Saved", cnt, "crops to", OUT)