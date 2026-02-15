import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from PIL import Image
import cv2

PROJECT_ROOT = Path(__file__).resolve().parents[2]

sys.path.insert(0, str(PROJECT_ROOT))
from src.preprocessing.ela import ela_rgb
from src.preprocessing.noise_map import srm30_residual_rgb
from src.data.dataset_pair_hier import TAMPER_4

IMG_SIZE = (224,224)

def preprocess_one(image_path: str):
    pil = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    rgb = np.array(pil, dtype=np.uint8)
    ela = ela_rgb(pil, jpeg_quality=90)                 # (H,W,3)
    noise = srm30_residual_rgb(rgb)                     # (H,W,3)

    ela = (ela.astype(np.float32) / 255.0)[None, ...]
    noise = (noise.astype(np.float32) / 255.0)[None, ...]
    return {"ela": ela, "noise": noise}

def predict(image_path: str):
    stageA_path = PROJECT_ROOT / "outputs" / "models" / "best_stageA_binary.keras"
    stageB_path = PROJECT_ROOT / "outputs" / "models" / "best_stageB_tamper4.keras"

    mA = tf.keras.models.load_model(stageA_path)
    mB = tf.keras.models.load_model(stageB_path)

    x = preprocess_one(image_path)

    pA = mA.predict(x, verbose=0)[0]   # [auth, tampered]
    predA = int(np.argmax(pA))

    if predA == 0:
        return ("authentic", float(pA[0]), pA)

    # tampered -> run stageB
    pB = mB.predict(x, verbose=0)[0]
    idx = int(np.argmax(pB))
    return (TAMPER_4[idx], float(pB[idx]), pB)

if __name__ == "__main__":
    img = r"PATH_TO_IMAGE.jpg"
    label, conf, probs = predict(img)
    print("Prediction:", label)
    print("Confidence:", conf)
    print("Probs:", probs)