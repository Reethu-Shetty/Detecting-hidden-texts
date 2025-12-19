import cv2, os, json
from cnn_decoder import decode_glyph

# pick one training sample, e.g., a 'T'
path = "dataset/symbols/T/T_000.png"  # adjust if needed

img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
idx, conf = decode_glyph(img)

# load mapping
with open("models/symbol_labels.json","r",encoding="utf-8") as f:
    idx2label = json.load(f)

label = idx2label.get(str(idx), "?")
print("Predicted:", label, "confidence:", conf)