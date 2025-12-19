import os, cv2, numpy as np, random
from pathlib import Path

BASE = Path("dataset/symbols")
OUT = Path("dataset/aug_symbols")
OUT.mkdir(parents=True, exist_ok=True)

def augment(img):
    img = cv2.resize(img, (64,64))
    if random.random() < 0.5:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if random.random() < 0.5:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if random.random() < 0.5:
        img = cv2.flip(img, 1)
    noise = np.random.normal(0, 10, img.shape)
    img = np.clip(img + noise, 0,255).astype('uint8')
    return img

for cls in BASE.iterdir():
    dest = OUT/cls.name
    dest.mkdir(parents=True, exist_ok=True)
    for f in cls.glob("*.png"):
        img = cv2.imread(str(f), cv2.IMREAD_GRAYSCALE)
        cv2.imwrite(str(dest/f.name), img)
        for i in range(5):
            aug = augment(img)
            cv2.imwrite(str(dest/f"aug_{i}_{f.name}"), aug)

print("Augmentation complete")