# src/pattern_detector.py
import cv2
import numpy as np

def detect_pattern_type(img_path: str) -> str:
    """
    Very simple heuristic classifier:
    - 'dot_grid'   : regular grid of small circles
    - 'stripes'    : strong vertical stripes
    - 'stereogram' : highly textured, repeating horizontal pattern
    - 'none'       : looks like normal image / text
    """
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return "none"

    h, w = img.shape

    # normalize
    img_f = img.astype("float32") / 255.0

    # --- 1) frequency analysis (FFT) ---
    # compute 2D FFT magnitude
    F = np.fft.fftshift(np.fft.fft2(img_f))
    mag = np.log1p(np.abs(F))

    # project spectrum along axes
    vert_profile = mag.sum(axis=0)  # frequencies along x
    horiz_profile = mag.sum(axis=1) # frequencies along y

    # normalize profiles
    vert_profile /= vert_profile.max() + 1e-6
    horiz_profile /= horiz_profile.max() + 1e-6

    # measure how "peaky" they are (periodic patterns)
    vert_peaks = np.sum(vert_profile > 0.6)
    horiz_peaks = np.sum(horiz_profile > 0.6)

    # --- 2) stripes: many vertical peaks, few horizontal ---
    if vert_peaks > 20 and horiz_peaks < 8:
        return "stripes"

    # --- 3) dot grid: peaks both directions and many small blobs ---
    if vert_peaks > 15 and horiz_peaks > 15:
        # quick blob count
        _, th = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV+cv2.THRESH_OTSU)
        cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        # lots of tiny, similar-area blobs => dot grid
        small = [c for c in cnts if 20 < cv2.contourArea(c) < 300]
        if len(small) > 200:
            return "dot_grid"

    # --- 4) stereogram: strong horizontal periodicity ---
    if horiz_peaks > 20 and vert_peaks > 5:
        return "stereogram"

    return "none"