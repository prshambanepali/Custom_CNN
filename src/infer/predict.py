# TODO: single image inference + auto-generate ela/noise
import io
import numpy as np
import cv2
from PIL import Image
import tensorflow as tf
from pathlib import Path
from src.data.dataset_pair import CLASS_NAMES

def generate_ela_from_path(img_path, img_size=(224,224), jpeg_quality=90):
    pil = Image.open(img_path).convert("RGB").resize(img_size)
    original = pil.convert("RGB")

    buf = io.BytesIO()
    original.save(buf, "JPEG", quality=jpeg_quality)
    buf.seek(0)
    compressed = Image.open(buf).convert("RGB")

    diff = np.abs(np.array(original, dtype=np.int16) - np.array(compressed, dtype=np.int16)).astype(np.float32)
    mx = diff.max()
    if mx > 0:
        diff = diff * (255.0 / mx)
    ela = np.clip(diff, 0, 255).astype(np.uint8)
    return ela

def get_srm_kernels():
    k1 = np.array([[0,0,0,0,0],[0,-1,2,-1,0],[0,2,-4,2,0],[0,-1,2,-1,0],[0,0,0,0,0]], np.float32)
    k2 = np.array([[-1,2,-2,2,-1],[2,-6,8,-6,2],[-2,8,-12,8,-2],[2,-6,8,-6,2],[-1,2,-2,2,-1]], np.float32)
    k3 = np.array([[0,0,0,0,0],[0,0,-1,0,0],[0,-1,4,-1,0],[0,0,-1,0,0],[0,0,0,0,0]], np.float32)
    kernels = []
    for k in [k1,k2,k3]:
        denom = np.sum(np.abs(k))
        kernels.append(k/denom if denom != 0 else k)
    return kernels

def generate_noise_from_rgb(rgb_uint8):
    gray = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2GRAY).astype(np.float32)
    responses = []
    for k in get_srm_kernels():
        r = cv2.filter2D(gray, -1, k, borderType=cv2.BORDER_REFLECT)
        responses.append(np.abs(r))
    agg = np.mean(np.stack(responses, axis=0), axis=0)
    lo, hi = np.percentile(agg, 1), np.percentile(agg, 99)
    if hi - lo < 1e-6: hi = lo + 1.0
    norm = np.clip((agg - lo) / (hi - lo), 0, 1)
    return (norm * 255).astype(np.uint8)

def predict_image(model_path, image_path, img_size=(224,224)):
    model = tf.keras.models.load_model(model_path)

    ela = generate_ela_from_path(image_path, img_size=img_size)
    pil = Image.open(image_path).convert("RGB").resize(img_size)
    rgb = np.array(pil, dtype=np.uint8)
    noise = generate_noise_from_rgb(rgb)

    ela = (ela.astype(np.float32) / 255.0)[None, ...]      # (1,H,W,3)
    noise = (noise.astype(np.float32) / 255.0)[None, ..., None]  # (1,H,W,1)

    probs = model.predict({"ela": ela, "noise": noise}, verbose=0)[0]
    idx = int(np.argmax(probs))
    return CLASS_NAMES[idx], float(probs[idx]), probs

if __name__ == "__main__":
    # Example usage:
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    model_path = PROJECT_ROOT / "outputs" / "models" / "best_5class.keras"
    image_path = r"PATH_TO_NEW_IMAGE.jpg"

    pred, conf, probs = predict_image(str(model_path), image_path)
    print("Prediction:", pred)
    print("Confidence:", conf)
    print("All probs:", probs)