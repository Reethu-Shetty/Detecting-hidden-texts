import cv2
import numpy as np

def segment_glyphs(img_path):
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.threshold(gray, 0, 255,
                           cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]

    cnts, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)

    glyphs = []
    for c in cnts:
        x,y,w,h = cv2.boundingRect(c)
        if w > 20 and h > 20:
            crop = thresh[y:y+h, x:x+w]
            crop = cv2.resize(crop, (64,64))
            glyphs.append((crop, (x,y,w,h)))

    return sorted(glyphs, key=lambda x: x[1][0])