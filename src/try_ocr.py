# src/try_ocr.py
import cv2, numpy as np, pytesseract, sys
# If you have easyocr, the script will also try it automatically.
try:
    import easyocr
    has_easy = True
except:
    has_easy = False

img_path = "dataset/source_images/truth.jpg" 

img = cv2.imread(img_path)
if img is None:
    print("Image not found:", img_path); sys.exit(1)

# resize if huge
h,w = img.shape[:2]
scale = 1000/max(h,w)
if scale<1:
    img = cv2.resize(img, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_AREA)

# helper preprocessors to try
def clahe_gray(a):
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    return clahe.apply(g)

def sharpen(a):
    g = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY)
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]])
    return cv2.filter2D(g, -1, kernel)

def channel(ch):
    b,g,r = cv2.split(img)
    return {"b":b,"g":g,"r":r}[ch]

methods = {
    "gray": lambda: cv2.cvtColor(img, cv2.COLOR_BGR2GRAY),
    "clahe": lambda: clahe_gray(img),
    "sharpen": lambda: sharpen(img),
    "r": lambda: channel("r"),
    "g": lambda: channel("g"),
    "b": lambda: channel("b"),
}

print("Running OCR attempts...")

for name,fn in methods.items():
    proc = fn()
    _,th = cv2.threshold(proc,0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    # tesseract
    try:
        txt = pytesseract.image_to_string(th, config="--psm 6")
    except Exception as e:
        txt = f"Tesseract error: {e}"
    print("====", name, "Tesseract ====")
    print(txt.strip()[:400])
    # easyocr
    if has_easy:
        reader = easyocr.Reader(['en'], gpu=False)
        try:
            out = reader.readtext(proc, detail=0)
            print("EasyOCR:", " | ".join(out)[:400])
        except Exception as e:
            print("EasyOCR failed:", e)