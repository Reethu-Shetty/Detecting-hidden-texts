import os, json
import numpy as np
import cv2

try:
    import tensorflow as tf
    TF_OK = True
except Exception as e:
    print("TensorFlow not available:", e)
    TF_OK = False

HERE = os.path.dirname(__file__)
MODEL_PATH = os.path.join(HERE, "..", "models", "cnn_model.h5")
LABEL_PATH = os.path.join(HERE, "..", "models", "symbol_labels.json")

idx_to_label = {}
if os.path.exists(LABEL_PATH):
    with open(LABEL_PATH, "r", encoding="utf-8") as f:
        idx_to_label = json.load(f)

model = None
if TF_OK and os.path.exists(MODEL_PATH):
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
        print("[cnn_decoder] Model loaded.")
    except Exception as e:
        print("[cnn_decoder] Could not load model:", e)
        model = None
else:
    print("[cnn_decoder] Model file not found.")

TARGET_SIZE = (64, 64)

def _prep(crop):
    """
    crop : numpy array (BGR or gray)
    returns : (1,64,64,1) float32
    """
    if crop is None:
        return None
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    else:
        gray = crop
    gray = cv2.resize(gray, TARGET_SIZE, interpolation=cv2.INTER_AREA)
    arr = gray.astype("float32") / 255.0
    arr = np.expand_dims(arr, axis=-1)  # (64,64,1)
    arr = np.expand_dims(arr, axis=0)   # (1,64,64,1)
    return arr

def decode_glyph(crop):
    """
    Returns: (index, confidence)
    index is int matching keys of symbol_labels.json
    """
    if model is None:
        return 0, 0.0
    x = _prep(crop)
    if x is None:
        return 0, 0.0
    preds = model.predict(x)[0]
    idx = int(np.argmax(preds))
    conf = float(preds[idx])
    return idx, conf