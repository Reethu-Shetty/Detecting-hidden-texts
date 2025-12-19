# src/make_crypto_font_dataset.py
# Auto-generate block-style glyph dataset for A-Z and 0-9

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np
import random
import os

# --- settings ---
LABELS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
SAMPLES_PER_CLASS = 120        # you can increase later
IMG_SIZE = 64                  # final size 64x64

base = Path("dataset/symbols")
base.mkdir(parents=True, exist_ok=True)

# clean old symbols if any
for p in base.glob("*"):
    if p.is_dir():
        for f in p.glob("*.png"):
            f.unlink()

# try to use a nicer font, else fallback
def get_font(size):
    for name in ["arial.ttf", "ARIAL.TTF"]:
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            pass
    return ImageFont.load_default()

font_big = get_font(46)

def make_block_glyph(char: str) -> Image.Image:
    """
    Make one synthetic 3D-ish block glyph like your bird image.
    """
    canvas_size = (96, 96)  # bigger, we will crop and resize to 64x64
    # sky-like background
    bg_color = (
        random.randint(200, 255),
        random.randint(180, 235),
        random.randint(150, 230),
    )
    img = Image.new("RGB", canvas_size, bg_color)
    draw = ImageDraw.Draw(img)

    # colors similar to your example
    face_color = (20, 30, 120)           # dark blue
    side_color = (220, 150, 220)         # pink/purple side
    shadow_color = (30, 20, 80)

    # text size and position
    bbox = draw.textbbox((0, 0), char, font=font_big)
    w = bbox[2] - bbox[0]
    h = bbox[3] - bbox[1]

    x = (canvas_size[0] - w) // 2 + random.randint(-4, 4)
    y = (canvas_size[1] - h) // 2 + random.randint(-4, 4)

    # draw "3D" effect: side + face
    offset = random.randint(4, 7)
    # side
    draw.text((x + offset, y + offset), char, font=font_big, fill=side_color)
    # slight shadow
    if random.random() < 0.4:
        draw.text((x + offset + 1, y + offset + 2), char, font=font_big, fill=shadow_color)
    # main face
    draw.text((x, y), char, font=font_big, fill=face_color)

    # small random rotation to mimic slant
    angle = random.uniform(-20, 20)
    img = img.rotate(angle, resample=Image.BICUBIC, expand=True, fillcolor=bg_color)

    # optional blur/noise to simulate render imperfections
    if random.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.2)))

    # convert to grayscale and crop central part
    gray = img.convert("L")
    # center crop to square and resize
    w, h = gray.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    gray = gray.crop((left, top, left + side, top + side))
    gray = gray.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC)

    return gray

# --- generate data ---
for label in LABELS:
    out_dir = base / label
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating {SAMPLES_PER_CLASS} images for {label}...")
    for i in range(SAMPLES_PER_CLASS):
        img = make_block_glyph(label)
        img.save(out_dir / f"{label}_{i:03d}.png")

print("Done! Synthetic block-font dataset created in dataset/symbols/")