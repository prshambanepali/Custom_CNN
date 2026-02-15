# run/05inference_gradcam_bestmask.py
# ----------------------------------------------------------
# Hierarchical inference + Improved localization (ONLY if tampered)
# - Stage A: authentic vs tampered
# - Stage B: tamper type
#
# Localization improvements:
# 1) Auto-select best conv layer per image (faithfulness scoring)
# 2) Smooth Grad-CAM++ (averaged over noisy inputs)
# 3) Hysteresis mask refinement (high/low thresholds + connectivity)
# 4) Keep best connected components ranked by "heat energy"
#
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

# Visual style
CANNY1 = 60
CANNY2 = 140
EDGE_THICKNESS = 1
OVERLAY_ALPHA = 0.55
DRAW_CONTOUR = True
DRAW_BBOX = True

# ---- Smooth Grad-CAM++ settings (quality) ----
SMOOTH_SAMPLES = 16          # 12–24 good
SMOOTH_NOISE_STD = 0.02      # 0.01–0.04 good

# ---- Auto-layer search settings ----
MIN_HW = 14                  # candidate featuremap >= MIN_HWxMIN_HW (try 28 for even sharper)
TOP_K_LAYERS = 14            # test last K candidate conv layers
KEEP_PERCENT_FOR_SCORING = 10  # mask top hottest % for faithfulness (8–12 good)

# ---- Mask refinement settings ----
HIGH_PERCENTILE = 90         # "sure" pixels
LOW_PERCENTILE  = 75         # "possible" pixels connected to sure
MIN_COMPONENT_AREA = 90      # ignore tiny blobs
MAX_COMPONENTS_TO_KEEP = 2   # keep top N components by energy (1–3)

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

    # support both signatures
    try:
        noise_uint8 = srm30_residual_rgb(pil)
    except Exception:
        noise_uint8 = srm30_residual_rgb(rgb_uint8)

    ela = (ela_uint8.astype(np.float32) / 255.0)[None, ...]
    noise = (noise_uint8.astype(np.float32) / 255.0)[None, ...]

    return pil, rgb_uint8, ela, noise, ela_uint8, noise_uint8

# ======================================================
# MODEL PREDICT
# ======================================================
def predict_probs(model, ela, noise):
    return model({"ela": ela, "noise": noise}, training=False).numpy()[0]

# ======================================================
# LAYER CANDIDATES (nested support)
# ======================================================
def list_candidate_conv_layers(model: tf.keras.Model, min_hw=14):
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

    # fallback if none match min_hw
    if not candidates:
        def walk_all(m):
            for layer in m.layers:
                if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
                    candidates.append(layer.name)
                if isinstance(layer, tf.keras.Model):
                    walk_all(layer)
        candidates.clear()
        walk_all(model)

    # dedupe preserve order
    seen = set()
    out = []
    for n in candidates:
        if n not in seen:
            out.append(n)
            seen.add(n)
    return out

# ======================================================
# GRAD-CAM++ (single pass)
# ======================================================
def gradcampp_heatmap(model, ela_input, noise_input, class_index, conv_layer_name):
    conv_layer = model.get_layer(conv_layer_name)
    grad_model = tf.keras.Model(model.inputs, [conv_layer.output, model.output])

    with tf.GradientTape(persistent=True) as tape2:
        with tf.GradientTape() as tape1:
            conv_out, preds = grad_model({"ela": ela_input, "noise": noise_input}, training=False)
            score = preds[:, class_index]
        grads = tape1.gradient(score, conv_out)
        grads2 = tape2.gradient(grads, conv_out)
        grads3 = tape2.gradient(grads2, conv_out)

    conv_out = conv_out[0]  # (h,w,c)
    grads = grads[0]
    grads2 = grads2[0]
    grads3 = grads3[0]

    eps = 1e-8
    numerator = grads2
    denominator = 2.0 * grads2 + conv_out * grads3
    denominator = tf.where(denominator != 0.0, denominator, tf.ones_like(denominator))
    alphas = numerator / (denominator + eps)

    positive_grads = tf.maximum(grads, 0.0)
    weights = tf.reduce_sum(alphas * positive_grads, axis=(0, 1))  # (c,)

    cam = tf.reduce_sum(conv_out * weights, axis=-1)
    cam = tf.maximum(cam, 0)
    cam = cam / (tf.reduce_max(cam) + eps)
    return cam.numpy()

# ======================================================
# SMOOTH CAM++ (average over noisy inputs)
# ======================================================
def smooth_gradcampp(model, ela, noise, class_index, conv_layer_name, samples=16, noise_std=0.02):
    acc = None
    for _ in range(max(samples, 1)):
        if samples > 1:
            ela_n = np.clip(ela + np.random.normal(0, noise_std, size=ela.shape).astype(np.float32), 0, 1)
            noise_n = np.clip(noise + np.random.normal(0, noise_std, size=noise.shape).astype(np.float32), 0, 1)
        else:
            ela_n, noise_n = ela, noise

        cam = gradcampp_heatmap(model, ela_n, noise_n, class_index, conv_layer_name)
        acc = cam if acc is None else (acc + cam)

    acc = acc / float(max(samples, 1))
    acc = acc / (acc.max() + 1e-8)
    return acc

# ======================================================
# CAM -> mask helpers
# ======================================================
def cam_resize01(cam, out_hw=(224, 224)):
    cam_r = cv2.resize(cam, out_hw)
    cam_r = np.clip(cam_r, 0, 1)
    # normalize (robust)
    mn, mx = cam_r.min(), cam_r.max()
    cam_r = (cam_r - mn) / (mx - mn + 1e-8)
    return cam_r

def mask_top_percent(cam01, keep_percent=10):
    thr = np.percentile(cam01, 100 - keep_percent)
    m = (cam01 >= thr).astype(np.uint8) * 255
    k = np.ones((5, 5), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=1)
    return m

def hysteresis_refine(cam01, high_p=90, low_p=75):
    """
    Hysteresis:
      - sure = cam >= high_thr
      - possible = cam >= low_thr
      - keep only possible pixels connected to sure pixels
    """
    high_thr = np.percentile(cam01, high_p)
    low_thr  = np.percentile(cam01, low_p)

    sure = (cam01 >= high_thr).astype(np.uint8)
    poss = (cam01 >= low_thr).astype(np.uint8)

    # label connected components in poss
    num, labels = cv2.connectedComponents(poss, connectivity=8)

    # keep components that touch sure
    out = np.zeros_like(poss)
    for cid in range(1, num):
        comp = (labels == cid)
        if np.any(comp & (sure == 1)):
            out[comp] = 1

    out = (out * 255).astype(np.uint8)

    # cleanup
    k = np.ones((5, 5), np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_OPEN, k, iterations=1)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, k, iterations=1)
    return out

def keep_top_energy_components(mask255, cam01, min_area=90, max_keep=2):
    """
    Rank components by "energy" = sum(cam01 pixels inside component).
    Keep top max_keep components.
    """
    contours, _ = cv2.findContours(mask255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask255), []

    scored = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        comp_mask = np.zeros_like(mask255)
        cv2.drawContours(comp_mask, [c], -1, 255, thickness=-1)
        energy = float((cam01 * (comp_mask / 255.0)).sum())
        scored.append((energy, c))

    if not scored:
        return np.zeros_like(mask255), []

    scored.sort(key=lambda x: x[0], reverse=True)
    keep = scored[:max_keep]

    out = np.zeros_like(mask255)
    contours_kept = []
    for _, c in keep:
        cv2.drawContours(out, [c], -1, 255, thickness=-1)
        contours_kept.append(c)

    return out, contours_kept

# ======================================================
# Apply mask to BOTH inputs (faithfulness scoring)
# ======================================================
def apply_mask_on_inputs(ela, noise, mask255, mode="blur"):
    """
    mode:
      - "zero": zero-out masked region
      - "blur": blur masked region (often more stable for scoring)
    """
    mask = (mask255.astype(np.float32) / 255.0)[None, ..., None]  # (1,H,W,1)

    if mode == "zero":
        return (ela * (1 - mask)).astype(np.float32), (noise * (1 - mask)).astype(np.float32)

    # blur mode
    ela_np = ela[0].copy()
    noise_np = noise[0].copy()

    ela_blur = cv2.GaussianBlur(ela_np, (13, 13), 0)
    noise_blur = cv2.GaussianBlur(noise_np, (13, 13), 0)

    m = mask[0]  # (H,W,1)
    ela_out = ela_np * (1 - m) + ela_blur * m
    noise_out = noise_np * (1 - m) + noise_blur * m

    return ela_out[None, ...].astype(np.float32), noise_out[None, ...].astype(np.float32)

# ======================================================
# AUTO-SELECT BEST CONV LAYER (faithfulness)
# ======================================================
def auto_select_best_layer(model, ela, noise, target_class, min_hw=14, top_k=14, keep_percent=10):
    base_probs = predict_probs(model, ela, noise)
    base_conf = float(base_probs[target_class])

    layers = list_candidate_conv_layers(model, min_hw=min_hw)
    layers_to_test = layers[-top_k:] if len(layers) > top_k else layers

    best = None
    results = []

    for lname in layers_to_test:
        cam = smooth_gradcampp(model, ela, noise, target_class, lname,
                               samples=SMOOTH_SAMPLES, noise_std=SMOOTH_NOISE_STD)
        cam01 = cam_resize01(cam, out_hw=IMG_SIZE)

        # for scoring, use top hottest region mask
        mask = mask_top_percent(cam01, keep_percent=keep_percent)

        ela_m, noise_m = apply_mask_on_inputs(ela, noise, mask, mode="blur")
        masked_probs = predict_probs(model, ela_m, noise_m)
        masked_conf = float(masked_probs[target_class])

        drop = base_conf - masked_conf
        area = float(mask.mean() / 255.0)

        # Score: prioritize confidence drop; slight penalty for huge areas
        score = drop - 0.15 * area

        results.append((lname, score, drop, area, cam01))
        if best is None or score > best[1]:
            best = (lname, score, drop, area, cam01)

    results.sort(key=lambda x: x[1], reverse=True)
    return base_conf, base_probs, best, results

# ======================================================
# VISUAL OVERLAY
# ======================================================
def overlay_heat_only(original_rgb, cam01, mask255, alpha=0.55):
    H, W = IMG_SIZE
    orig = cv2.resize(original_rgb, (W, H))

    # color heat
    heat_u8 = np.uint8(255 * cam01)
    heat_color = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)  # BGR

    # keep only suspected region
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

def draw_contours_and_bbox(rgb, contours):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    if contours:
        if DRAW_CONTOUR:
            cv2.drawContours(bgr, contours, -1, (0, 255, 0), 2)
        if DRAW_BBOX:
            # bbox around union: take largest contour bbox
            largest = max(contours, key=cv2.contourArea)
            x, y, w, h = cv2.boundingRect(largest)
            cv2.rectangle(bgr, (x, y), (x+w, y+h), (0, 255, 0), 2)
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
    # Stage A
    # -------------------------
    predA = stageA({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxA = int(np.argmax(predA))
    confA = float(predA[idxA]) * 100.0
    print("\nStage A:", BINARY_CLASSES[idxA], f"{confA:.2f}%")

    # If authentic => no CAM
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
    # Stage B
    # -------------------------
    predB = stageB({"ela": ela, "noise": noise}, training=False).numpy()[0]
    idxB = int(np.argmax(predB))
    confB = float(predB[idxB]) * 100.0
    final_label = TAMPER_CLASSES[idxB]
    print("Stage B:", final_label, f"{confB:.2f}%")

    # -------------------------
    # Auto-select best layer
    # -------------------------
    base_conf, base_probs, best, results = auto_select_best_layer(
        model=stageB,
        ela=ela,
        noise=noise,
        target_class=idxB,
        min_hw=MIN_HW,
        top_k=TOP_K_LAYERS,
        keep_percent=KEEP_PERCENT_FOR_SCORING
    )

    best_layer, best_score, best_drop, best_area, cam01 = best

    print("\n=== Best layer selection (top 5) ===")
    for r in results[:5]:
        lname, score, drop, area, _ = r
        print(f"{lname:35s} score={score:.4f} drop={drop:.4f} area={area:.3f}")
    print(f"\n✅ Selected layer: {best_layer} | drop={best_drop:.4f} | area={best_area:.3f}")

    # -------------------------
    # Mask refinement (HYSTERESIS + top energy components)
    # -------------------------
    hyst_mask = hysteresis_refine(cam01, high_p=HIGH_PERCENTILE, low_p=LOW_PERCENTILE)
    refined_mask, kept_contours = keep_top_energy_components(
        hyst_mask, cam01,
        min_area=MIN_COMPONENT_AREA,
        max_keep=MAX_COMPONENTS_TO_KEEP
    )

    # Final overlay
    original = np.array(pil)
    overlay_img = overlay_heat_only(original, cam01, refined_mask, alpha=OVERLAY_ALPHA)
    overlay_annot = draw_contours_and_bbox(overlay_img, kept_contours)

    # -------------------------
    # Display
    # -------------------------
    plt.figure(figsize=(15, 9))

    plt.subplot(2, 3, 1); plt.title("Original"); plt.imshow(original); plt.axis("off")
    plt.subplot(2, 3, 2); plt.title("ELA"); plt.imshow(ela_vis); plt.axis("off")
    plt.subplot(2, 3, 3); plt.title("SRM Noise"); plt.imshow(noise_vis); plt.axis("off")

    plt.subplot(2, 3, 4); plt.title("Suspected Area"); plt.imshow(overlay_annot); plt.axis("off")
    plt.subplot(2, 3, 5); plt.title(f"Refined Mask (H:{HIGH_PERCENTILE}, L:{LOW_PERCENTILE})"); plt.imshow(refined_mask, cmap="gray"); plt.axis("off")

    heat_show = (cam01 * 255).astype(np.uint8)
    plt.subplot(2, 3, 6); plt.title(f"Heatmap ({best_layer})"); plt.imshow(heat_show, cmap="jet"); plt.axis("off")

    plt.suptitle(f"Prediction: {final_label} ({confB:.2f}%)", fontsize=13)
    plt.tight_layout()
    plt.show()


# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    image_path = r"P:\Minor_Defence\Custom_CNN\image\im2.jpg"
    predict_image(image_path)