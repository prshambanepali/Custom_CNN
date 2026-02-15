# run/05inference_gradcam_full_improved_autolayer.py
# ----------------------------------------------------------
# Hierarchical inference + Grad-CAM localization (only if tampered)
# Improvements:
#  1) Auto-select best conv layer PER IMAGE using "faithfulness" scoring:
#     - compute CAM for candidate layers
#     - mask highlighted region in BOTH inputs (ELA + NOISE)
#     - pick layer that causes biggest drop in target-class confidence
#  2) Mask uses top-% hottest pixels (adaptive per image), not fixed threshold
#  3) Show contour + bbox of largest suspected region
#
# Run:
#   python run/05inference_gradcam_full_improved_autolayer.py
# Edit image_path at bottom
# ----------------------------------------------------------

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

# Style
CANNY1 = 60
CANNY2 = 140
EDGE_THICKNESS = 1

# Auto-layer search + masking
MIN_HW = 14              # candidate conv feature map must be >= MIN_HW x MIN_HW (try 28 for sharper)
TOP_K_LAYERS = 12         # test only the last K candidate layers (speed)
KEEP_PERCENT = 10         # keep top hottest % pixels for suspected area (8-15 good)
MIN_COMPONENT_AREA = 80   # ignore tiny blobs

# Visualization toggles
USE_BBOX = True
DRAW_CONTOUR = True
OVERLAY_ALPHA = 0.55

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

    # Support either signature (PIL or np array)
    try:
        noise_uint8 = srm30_residual_rgb(pil)
    except Exception:
        noise_uint8 = srm30_residual_rgb(rgb_uint8)

    ela = (ela_uint8.astype(np.float32) / 255.0)[None, ...]
    noise = (noise_uint8.astype(np.float32) / 255.0)[None, ...]

    return pil, rgb_uint8, ela, noise, ela_uint8, noise_uint8


# ======================================================
# CANDIDATE CONV LAYERS (supports nested models)
# ======================================================
def list_candidate_conv_layers(model: tf.keras.Model, min_hw=14):
    """
    Return conv/depthwise conv layer names whose feature map resolution >= min_hw.
    Includes nested models.
    """
    candidates = []

    def walk(m):
        for layer in m.layers:
            if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                try:
                    sh = layer.output_shape  # (None, h, w, c)
                    if isinstance(sh, (tuple, list)) and len(sh) >= 4:
                        h, w = sh[1], sh[2]
                        if h is not None and w is not None and h >= min_hw and w >= min_hw:
                            candidates.append(layer.name)
                except Exception:
                    pass
            if isinstance(layer, tf.keras.Model):
                walk(layer)

    walk(model)

    # fallback if nothing matched min_hw
    if not candidates:
        def walk_all(m):
            for layer in m.layers:
                if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                    candidates.append(layer.name)
                if isinstance(layer, tf.keras.Model):
                    walk_all(layer)
        candidates.clear()
        walk_all(model)

    # dedupe keep order
    seen = set()
    uniq = []
    for n in candidates:
        if n not in seen:
            uniq.append(n)
            seen.add(n)
    return uniq


# ======================================================
# PREDICT UTILS
# ======================================================
def predict_probs(model, ela, noise):
    return model({"ela": ela, "noise": noise}, training=False).numpy()[0]


# ======================================================
# GRAD-CAM for a specific layer (fast + stable for layer search)
# ======================================================
def make_gradcam_heatmap_for_layer(model, ela_input, noise_input, class_index, conv_layer_name):
    conv_layer = model.get_layer(conv_layer_name)
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])

    with tf.GradientTape() as tape:
        conv_out, preds = grad_model({"ela": ela_input, "noise": noise_input}, training=False)
        score = preds[:, class_index]

    grads = tape.gradient(score, conv_out)                  # (1,h,w,c)
    weights = tf.reduce_mean(grads, axis=(0, 1, 2))         # (c,)
    cam = tf.reduce_sum(conv_out[0] * weights, axis=-1)     # (h,w)

    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + 1e-8)
    return cam.numpy()


# ======================================================
# Mask from CAM: keep top hottest % (adaptive)
# ======================================================
def cam_to_binary_mask(cam01, keep_percent=10, out_hw=(224, 224)):
    cam_r = cv2.resize(cam01, out_hw)
    cam_r = np.clip(cam_r, 0, 1)

    # keep top keep_percent of pixels
    thr = np.percentile(cam_r, 100 - keep_percent)
    mask = (cam_r >= thr).astype(np.uint8) * 255

    # clean mask
    k = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k, iterations=1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=1)
    return cam_r, mask


def keep_largest_component(mask255, min_area=80):
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask255), None

    contours = [c for c in contours if cv2.contourArea(c) >= min_area]
    if not contours:
        return np.zeros_like(mask255), None

    largest = max(contours, key=cv2.contourArea)
    clean = np.zeros_like(mask255)
    cv2.drawContours(clean, [largest], -1, 255, thickness=-1)
    return clean, largest


# ======================================================
# Apply mask to BOTH model inputs (faithfulness scoring)
# ======================================================
def apply_mask_on_inputs(ela, noise, mask255, mode="zero"):
    mask = (mask255.astype(np.float32) / 255.0)[None, ..., None]  # (1,H,W,1)
    if mode == "zero":
        ela_m = ela * (1.0 - mask)
        noise_m = noise * (1.0 - mask)
        return ela_m.astype(np.float32), noise_m.astype(np.float32)

    # optional blur mode
    ela_np = ela[0].copy()
    noise_np = noise[0].copy()
    ela_blur = cv2.GaussianBlur(ela_np, (11, 11), 0)
    noise_blur = cv2.GaussianBlur(noise_np, (11, 11), 0)
    m2 = mask[0]  # (H,W,1)
    ela_np = ela_np * (1 - m2) + ela_blur * m2
    noise_np = noise_np * (1 - m2) + noise_blur * m2
    return ela_np[None, ...].astype(np.float32), noise_np[None, ...].astype(np.float32)


# ======================================================
# AUTO-SELECT BEST CONV LAYER PER IMAGE
# ======================================================
def auto_select_best_layer(model, ela, noise, target_class, min_hw=14, keep_percent=10, top_k=12):
    base_probs = predict_probs(model, ela, noise)
    base = float(base_probs[target_class])

    layers = list_candidate_conv_layers(model, min_hw=min_hw)
    layers_to_test = layers[-top_k:] if len(layers) > top_k else layers

    best = None
    results = []

    for lname in layers_to_test:
        cam = make_gradcam_heatmap_for_layer(model, ela, noise, target_class, lname)
        cam01, mask = cam_to_binary_mask(cam, keep_percent=keep_percent, out_hw=IMG_SIZE)

        ela_m, noise_m = apply_mask_on_inputs(ela, noise, mask, mode="zero")
        masked_probs = predict_probs(model, ela_m, noise_m)
        masked = float(masked_probs[target_class])

        drop = base - masked
        area = float(mask.mean() / 255.0)  # 0..1
        score = drop - 0.10 * area         # prioritize drop, lightly prefer tight masks

        results.append((lname, score, drop, area, cam01, mask))

        if best is None or score > best[1]:
            best = (lname, score, drop, area, cam01, mask)

    results.sort(key=lambda x: x[1], reverse=True)
    return base, base_probs, best, results


# ======================================================
# FINAL OVERLAY (heat only where suspected)
# ======================================================
def overlay_suspected(original_rgb, cam01, mask255, alpha=0.55):
    H, W = IMG_SIZE
    orig = cv2.resize(original_rgb, (W, H))

    heat_u8 = np.uint8(255 * cam01)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)  # BGR

    mask3 = cv2.cvtColor(mask255, cv2.COLOR_GRAY2BGR)
    heat_color = cv2.bitwise_and(heat_color, mask3)

    orig_bgr = cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)
    out = cv2.addWeighted(orig_bgr, 1 - alpha, heat_color, alpha, 0)

    # black edges (your style)
    gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY1, CANNY2)
    if EDGE_THICKNESS > 1:
        k = np.ones((EDGE_THICKNESS, EDGE_THICKNESS), np.uint8)
        edges = cv2.dilate(edges, k, iterations=1)
    out[edges > 0] = (0, 0, 0)

    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def draw_bbox(rgb, contour):
    if contour is None:
        return rgb
    x, y, w, h = cv2.boundingRect(contour)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.rectangle(bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def draw_contour(rgb, contour):
    if contour is None:
        return rgb
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    cv2.drawContours(bgr, [contour], -1, (0, 255, 0), 2)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


# ======================================================
# MAIN
# ======================================================
def predict_image(image_path):
    if not os.path.exists(image_path):
        print("Invalid image path.")
        return

    pil, rgb_uint8, ela, noise, ela_vis, noise_vis = preprocess_image(image_path)

    # -------------------------
    # Stage A: authentic vs tampered
    # -------------------------
    predA = stageA({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxA = int(np.argmax(predA))
    confA = float(predA[idxA]) * 100.0

    print("\nStage A:", BINARY_CLASSES[idxA], f"{confA:.2f}%")

    # If authentic => SKIP gradcam
    if idxA == 0:
        original = np.array(pil)

        plt.figure(figsize=(13, 7))
        plt.subplot(1, 3, 1); plt.title("Original"); plt.imshow(original); plt.axis("off")
        plt.subplot(1, 3, 2); plt.title("ELA"); plt.imshow(ela_vis); plt.axis("off")
        plt.subplot(1, 3, 3); plt.title("SRM Noise"); plt.imshow(noise_vis); plt.axis("off")
        plt.suptitle(f"Prediction: authentic ({confA:.2f}%)  |  Grad-CAM skipped", fontsize=13)
        plt.tight_layout(); plt.show()
        return

    # -------------------------
    # Stage B: tamper type
    # -------------------------
    predB = stageB({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxB = int(np.argmax(predB))
    confB = float(predB[idxB]) * 100.0
    final_label = TAMPER_CLASSES[idxB]

    print("Stage B:", final_label, f"{confB:.2f}%")

    # -------------------------
    # Auto-pick best conv layer for suspected region
    # -------------------------
    base_conf, base_probs, best, results = auto_select_best_layer(
        model=stageB,
        ela=ela,
        noise=noise,
        target_class=idxB,
        min_hw=MIN_HW,
        keep_percent=KEEP_PERCENT,
        top_k=TOP_K_LAYERS
    )

    best_layer, best_score, best_drop, best_area, cam01, raw_mask = best

    print("\n=== Layer search (top 5) ===")
    for r in results[:5]:
        lname, score, drop, area, _, _ = r
        print(f"{lname:35s} score={score:.4f} drop={drop:.4f} area={area:.3f}")

    print(f"\n✅ Selected layer: {best_layer}")
    print(f"   base_conf={base_conf:.4f}  drop={best_drop:.4f}  area={best_area:.3f}")

    # Keep only largest suspected component
    mask, contour = keep_largest_component(raw_mask, min_area=MIN_COMPONENT_AREA)

    # Final overlay
    original = np.array(pil)
    overlay_img = overlay_suspected(original, cam01, mask, alpha=OVERLAY_ALPHA)

    annotated = overlay_img
    if DRAW_CONTOUR:
        annotated = draw_contour(annotated, contour)
    if USE_BBOX:
        annotated = draw_bbox(annotated, contour)

    # ======================================================
    # DISPLAY
    # ======================================================
    plt.figure(figsize=(15, 9))

    plt.subplot(2, 3, 1); plt.title("Original"); plt.imshow(original); plt.axis("off")
    plt.subplot(2, 3, 2); plt.title("ELA"); plt.imshow(ela_vis); plt.axis("off")
    plt.subplot(2, 3, 3); plt.title("SRM Noise"); plt.imshow(noise_vis); plt.axis("off")

    plt.subplot(2, 3, 4); plt.title("Suspected Area (Auto-layer CAM)"); plt.imshow(annotated); plt.axis("off")
    plt.subplot(2, 3, 5); plt.title(f"Mask (top {KEEP_PERCENT}% hotspots)"); plt.imshow(mask, cmap="gray"); plt.axis("off")

    cam_show = (cv2.resize(cam01, IMG_SIZE) * 255).astype(np.uint8)
    plt.subplot(2, 3, 6); plt.title(f"Heatmap ({best_layer})"); plt.imshow(cam_show, cmap="jet"); plt.axis("off")

    plt.suptitle(f"Prediction: {final_label} ({confB:.2f}%)", fontsize=13)
    plt.tight_layout()
    plt.show()


# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    image_path = r"P:\Minor_Defence\Custom_CNN\image\COCO_DF_C110B00000_00519888.jpg"
    predict_image(image_path)