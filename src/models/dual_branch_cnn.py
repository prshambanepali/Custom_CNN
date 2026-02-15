# TODO: dual-branch CNN (Figure-like)
import tensorflow as tf
from tensorflow.keras import layers, models

def _conv_block(x, filters):
    x = layers.Conv2D(filters, (3,3), padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_dual_branch_cnn(img_size=(224,224), num_classes=5, dropout=0.25):
    # Inputs
    ela_in = layers.Input(shape=(img_size[0], img_size[1], 3), name="ela")
    noise_in = layers.Input(shape=(img_size[0], img_size[1], 1), name="noise")

    # ---- ELA branch ----
    x1 = _conv_block(ela_in, 32)
    x1 = _conv_block(x1, 32)
    x1 = layers.MaxPooling2D()(x1)

    x1 = _conv_block(x1, 64)
    x1 = _conv_block(x1, 64)
    x1 = layers.MaxPooling2D()(x1)

    x1 = _conv_block(x1, 128)
    x1 = layers.MaxPooling2D()(x1)

    # ---- Noise branch ----
    x2 = _conv_block(noise_in, 32)
    x2 = _conv_block(x2, 32)
    x2 = layers.MaxPooling2D()(x2)

    x2 = _conv_block(x2, 64)
    x2 = _conv_block(x2, 64)
    x2 = layers.MaxPooling2D()(x2)

    x2 = _conv_block(x2, 128)
    x2 = layers.MaxPooling2D()(x2)

    # ---- Merge ----
    x = layers.Concatenate(name="concat")([x1, x2])
    x = layers.GlobalAveragePooling2D()(x)

    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)

    out = layers.Dense(num_classes, activation="softmax", name="softmax")(x)

    model = models.Model(inputs={"ela": ela_in, "noise": noise_in}, outputs=out, name="dual_branch_cnn")
    return model