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

CANNY1 = 60
CANNY2 = 140
EDGE_THICKNESS = 1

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
    rgb = np.array(pil, dtype=np.uint8)

    ela_uint8 = ela_rgb(pil, JPEG_QUALITY)
    noise_uint8 = srm30_residual_rgb(rgb)

    ela = ela_uint8.astype(np.float32) / 255.0
    noise = noise_uint8.astype(np.float32) / 255.0

    ela = np.expand_dims(ela, axis=0)
    noise = np.expand_dims(noise, axis=0)

    return pil, ela, noise, ela_uint8, noise_uint8

# ======================================================
# FIND LAST CONV LAYER
# ======================================================
def find_last_conv_layer(model):
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            return layer.name
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.DepthwiseConv2D):
            return layer.name
    raise ValueError("No Conv layer found.")

# ======================================================
# GRADCAM
# ======================================================
def make_gradcam_heatmap(model, ela_input, noise_input, class_index):

    last_conv_layer_name = find_last_conv_layer(model)

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(
            {"ela": ela_input, "noise": noise_input},
            training=False
        )
        class_channel = predictions[:, class_index]

    grads = tape.gradient(class_channel, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.reduce_max(heatmap) + 1e-8)

    return heatmap.numpy()

# ======================================================
# SAMPLE STYLE GRADCAM (Heatmap + Black Edges)
# ======================================================
def gradcam_like_sample(original_rgb, heatmap):

    H, W = IMG_SIZE

    orig = cv2.resize(original_rgb, (W, H))
    hm = cv2.resize(heatmap, (W, H))
    hm = np.clip(hm, 0, 1)

    heatmap_uint8 = np.uint8(255 * hm)
    heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    gray = cv2.cvtColor(orig, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, CANNY1, CANNY2)

    if EDGE_THICKNESS > 1:
        k = np.ones((EDGE_THICKNESS, EDGE_THICKNESS), np.uint8)
        edges = cv2.dilate(edges, k, iterations=1)

    heatmap_color[edges > 0] = (0, 0, 0)

    return cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)

# ======================================================
# MAIN FUNCTION
# ======================================================
def predict_image(image_path):

    if not os.path.exists(image_path):
        print("Invalid image path.")
        return

    pil, ela, noise, ela_vis, noise_vis = preprocess_image(image_path)

    # -------------------------
    # Stage A
    # -------------------------
    predA = stageA({"ela": ela, "noise": noise}, training=False).numpy()
    idxA = int(np.argmax(predA[0]))
    confA = float(predA[0][idxA]) * 100

    print("\nStage A:", BINARY_CLASSES[idxA], f"{confA:.2f}%")

    if idxA == 0:
        final_label = "authentic"
        final_conf = confA
        model_used = stageA
        class_index = idxA
    else:
        predB = stageB({"ela": ela, "noise": noise}, training=False).numpy()
        idxB = int(np.argmax(predB[0]))
        confB = float(predB[0][idxB]) * 100

        final_label = TAMPER_CLASSES[idxB]
        final_conf = confB
        model_used = stageB
        class_index = idxB

        print("Stage B:", final_label, f"{confB:.2f}%")

    # -------------------------
    # GradCAM
    # -------------------------
    heatmap = make_gradcam_heatmap(model_used, ela, noise, class_index)
    original = np.array(pil)
    gradcam_img = gradcam_like_sample(original, heatmap)

    # ======================================================
    # DISPLAY ALL
    # ======================================================
    plt.figure(figsize=(15, 8))

    plt.subplot(2, 2, 1)
    plt.title("Original")
    plt.imshow(original)
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.title("ELA")
    plt.imshow(ela_vis)
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.title("SRM Noise")
    plt.imshow(noise_vis)
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.title("GradCAM Heatmap")
    plt.imshow(gradcam_img)
    plt.axis("off")

    plt.suptitle(f"Prediction: {final_label} ({final_conf:.2f}%)", fontsize=14)
    plt.tight_layout()
    plt.show()

# ======================================================
# RUN
# ======================================================
if __name__ == "__main__":
    image_path = r"P:\Minor_Defence\Custom_CNN\image\au3.jpg"
    predict_image(image_path)