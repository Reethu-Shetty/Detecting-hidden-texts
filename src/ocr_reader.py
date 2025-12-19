# src/ocr_reader.py
import pytesseract
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
import cv2
import pytesseract
import numpy as np

def _preprocess_for_ocr(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    gray = clahe.apply(gray)

    # slight blur to reduce noise
    gray = cv2.GaussianBlur(gray, (3,3), 0)

    # adaptive or Otsu
    _, th = cv2.threshold(gray, 0, 255,
                          cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return th

def ocr_extract(img_path: str):
    img = cv2.imread(img_path)
    if img is None:
        return "", ""

    th = _preprocess_for_ocr(img)

    # you can tune psm; 6 is good for a block of text
    config = "--psm 6"
    text = pytesseract.image_to_string(th, config=config)
    return text, th