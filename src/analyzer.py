import numpy as np
import cv2
from PIL import Image

def img_entropy(path):
    img = Image.open(path).convert("L")
    arr = np.array(img).flatten()
    hist = np.bincount(arr, minlength=256)
    prob = hist / np.sum(hist)
    ent = -np.sum(prob * np.log2(prob + 1e-8))
    return ent

def detect_patterns(img_path):
    img = cv2.imread(img_path, 0)
    edges = cv2.Canny(img, 50, 150)
    return edges