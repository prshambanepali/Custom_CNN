# TODO: script entrypoint to run gradcam on image
# run/05inference_gradcam_full.py

import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import os
import numpy as np
import cv2
import tensorflow as tf
from PIL import Image
import matplotlib.pyplot as plt

from src.preprocessing.ela import ela_rgb
from src.preprocessing.noise_map import srm30_residual_rgb

# ======================================================
# CONFIG
# ======================================================
IMG_SIZE = (224, 224)
JPEG_QUALITY = 90

STAGEA_MODEL_PATH = "outputs/models/best_stageA_binary.keras"
STAGEB_MODEL_PATH = "outputs/models/final_stageB_tamper4.keras"

BINARY_CLASSES = ["authentic", "tampered"]
TAMPER_CLASSES = ["copy_move", "enhancement", "removal_inpainting", "splicing"]

# Edges (visual style)
CANNY1 = 60
CANNY2 = 140
EDGE_THICKNESS = 1

# Masking (to highlight only strong suspected regions)
MASK_THRESHOLD = 0.45   # increase for stricter highlight, decrease for more highlight
USE_BBOX = True         # draw bbox on the strongest suspected region

# ======================================================
# LOAD MODELS
# ======================================================
print("Loading models...")
stageA = tf.keras.models.load_model(STAGEA_MODEL_PATH)
stageB = tf.keras.models.load_model(STAGEB_MODEL_PATH)
print("Models loaded successfully.")

# ======================================================
# PREPROCESS
# ======================================================
def preprocess_image(image_path):
    pil = Image.open(image_path).convert("RGB").resize(IMG_SIZE)
    rgb_uint8 = np.array(pil, dtype=np.uint8)

    ela_uint8 = ela_rgb(pil, JPEG_QUALITY)

    # Your noise_map function expects PIL in your earlier scripts.
    # But in your code you called srm30_residual_rgb(rgb).
    # We'll safely support both signatures.
    try:
        noise_uint8 = srm30_residual_rgb(pil)  # preferred (PIL)
    except Exception:
        noise_uint8 = srm30_residual_rgb(rgb_uint8)  # fallback (np array)

    ela = (ela_uint8.astype(np.float32) / 255.0)[None, ...]
    noise = (noise_uint8.astype(np.float32) / 255.0)[None, ...]

    return pil, rgb_uint8, ela, noise, ela_uint8, noise_uint8


# ======================================================
# FIND LAST CONV LAYER (supports nested models)
# ======================================================
def find_last_conv_layer(model: tf.keras.Model):
    candidates = []

    def walk(m):
        for layer in m.layers:
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                candidates.append(layer.name)
            if isinstance(layer, tf.keras.Model):
                walk(layer)

    walk(model)

    if not candidates:
        raise ValueError("No Conv2D/DepthwiseConv2D layer found for Grad-CAM.")
    return candidates[-1]


# ======================================================
# GRADCAM HEATMAP
# ======================================================
def make_gradcam_heatmap(model, ela_input, noise_input, class_index):
    last_conv_layer_name = find_last_conv_layer(model)
    conv_layer = model.get_layer(last_conv_layer_name)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[conv_layer.output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            {"ela": ela_input, "noise": noise_input},
            training=False
        )
        # score for target class
        score = predictions[:, class_index]

    grads = tape.gradient(score, conv_outputs)               # (1, h, w, c)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))     # (c,)

    conv_outputs = conv_outputs[0]                           # (h, w, c)
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)  # (h, w)

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy(), last_conv_layer_name


# ======================================================
# Create a "suspected tamper mask" from heatmap
# ======================================================
def heatmap_to_mask(heatmap, out_hw=(224, 224), thresh=0.45):
    hm = cv2.resize(heatmap, out_hw)
    hm = np.clip(hm, 0, 1)

    mask = (hm >= thresh).astype(np.uint8) * 255

    # clean small noise blobs
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)

    return hm, mask


def draw_bbox_on_rgb(rgb, mask):
    # find largest connected component and draw bbox
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return rgb

    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 60:  # ignore tiny areas
        return rgb

    x, y, w, h = cv2.boundingRect(largest)
    rgb_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(rgb_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)  # green box
    return cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)


# ======================================================
# GRADCAM VISUAL (Heatmap + black edges + strong mask)
# ======================================================
def gradcam_suspect_overlay(original_rgb, heatmap, mask, alpha=0.45):
    H, W = IMG_SIZE
    orig = cv2.resize(original_rgb, (W, H))

    # heatmap color
    heat_uint8 = np.uint8(255 * cv2.resize(heatmap, (W, H)))
    heat_color = cv2.applyColorMap(heat_uint8, cv2.COLORMAP_JET)  # BGR

    # apply mask: only keep color where suspected region exists
    mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    heat_color_masked = cv2.bitwise_and(heat_color, mask3)

    # blend onto original
    orig_bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
    blended = cv2.addWeighted(orig_bgr, 1 - alpha, heat_color_masked, alpha, 0)

    # edges as black (same style as you want)
    gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY1, CANNY2)
    if EDGE_THICKNESS > 1:
        k = np.ones((EDGE_THICKNESS, EDGE_THICKNESS), np.uint8)
        edges = cv2.dilate(edges, k, iterations=1)
    blended[edges > 0] = (0, 0, 0)

    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


# ======================================================
# MAIN
# ======================================================
def predict_image(image_path):
    if not os.path.exists(image_path):
        print("Invalid image path.")
        return

    pil, rgb_uint8, ela, noise, ela_vis, noise_vis = preprocess_image(image_path)

    # -------------------------
    # Stage A (binary)
    # -------------------------
    predA = stageA({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxA = int(np.argmax(predA))
    confA = float(predA[idxA]) * 100.0

    print("\nStage A:", BINARY_CLASSES[idxA], f"{confA:.2f}%")

    # ======================================================
    # IMPORTANT RULE:
    # If authentic -> DO NOT run GradCAM
    # ======================================================
    if idxA == 0:
        # show only original/ELA/noise, no gradcam
        original = np.array(pil)

        plt.figure(figsize=(13, 7))

        plt.subplot(1, 3, 1)
        plt.title("Original")
        plt.imshow(original)
        plt.axis("off")

        plt.subplot(1, 3, 2)
        plt.title("ELA")
        plt.imshow(ela_vis)
        plt.axis("off")

        plt.subplot(1, 3, 3)
        plt.title("SRM Noise")
        plt.imshow(noise_vis)
        plt.axis("off")

        plt.suptitle(f"Prediction: authentic ({confA:.2f}%)  |  Grad-CAM skipped", fontsize=13)
        plt.tight_layout()
        plt.show()
        return

    # -------------------------
    # Stage B (tamper type)
    # -------------------------
    predB = stageB({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxB = int(np.argmax(predB))
    confB = float(predB[idxB]) * 100.0

    final_label = TAMPER_CLASSES[idxB]
    final_conf = confB

    print("Stage B:", final_label, f"{final_conf:.2f}%")

    # -------------------------
    # Grad-CAM ONLY for tampered images
    # Use StageB model and tamper class index
    # -------------------------
    heatmap, used_layer = make_gradcam_heatmap(stageB, ela, noise, idxB)

    # make mask to highlight suspected regions only
    hm_resized, mask = heatmap_to_mask(heatmap, out_hw=IMG_SIZE, thresh=MASK_THRESHOLD)

    original = np.array(pil)
    overlay_img = gradcam_suspect_overlay(original, hm_resized, mask, alpha=0.50)

    # Optional bbox
    bbox_img = draw_bbox_on_rgb(original, mask) if USE_BBOX else original

    # ======================================================
    # DISPLAY ALL
    # ======================================================
    plt.figure(figsize=(15, 9))

    plt.subplot(2, 3, 1)
    plt.title("Original")
    plt.imshow(original)
    plt.axis("off")

    plt.subplot(2, 3, 2)
    plt.title("ELA")
    plt.imshow(ela_vis)
    plt.axis("off")

    plt.subplot(2, 3, 3)
    plt.title("SRM Noise")
    plt.imshow(noise_vis)
    plt.axis("off")

    plt.subplot(2, 3, 4)
    plt.title("Grad-CAM (Suspected Only)")
    plt.imshow(overlay_img)
    plt.axis("off")

    plt.subplot(2, 3, 5)
    plt.title(f"Mask (th={MASK_THRESHOLD})")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 3, 6)
    plt.title("BBox (largest suspected region)")
    plt.imshow(bbox_img)
    plt.axis("off")

    plt.suptitle(
        f"Prediction: {final_label} ({final_conf:.2f}%)  |  Grad-CAM layer: {used_layer}",
        fontsize=13
    )
    plt.tight_layout()
    plt.show()


# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    image_path = r"P:\Minor_Defence\Custom_CNN\image\COCO_DF_E000B01110_00762459.jpg"
    predict_image(image_path)