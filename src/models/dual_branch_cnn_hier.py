from tensorflow.keras import layers, models

def _conv_block(x, f):
    x = layers.Conv2D(f, 3, padding="same")(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x

def build_dual_branch(img_size=(224,224), num_classes=2, dropout=0.25):
    ela_in = layers.Input((img_size[0], img_size[1], 3), name="ela")
    noise_in = layers.Input((img_size[0], img_size[1], 3), name="noise")  # ✅ 3-channel

    # ELA branch
    x1 = _conv_block(ela_in, 32); x1 = _conv_block(x1, 32); x1 = layers.MaxPool2D()(x1)
    x1 = _conv_block(x1, 64);    x1 = _conv_block(x1, 64); x1 = layers.MaxPool2D()(x1)
    x1 = _conv_block(x1, 128);   x1 = layers.MaxPool2D()(x1)

    # Noise branch
    x2 = _conv_block(noise_in, 32); x2 = _conv_block(x2, 32); x2 = layers.MaxPool2D()(x2)
    x2 = _conv_block(x2, 64);      x2 = _conv_block(x2, 64); x2 = layers.MaxPool2D()(x2)
    x2 = _conv_block(x2, 128);     x2 = layers.MaxPool2D()(x2)

    x = layers.Concatenate()([x1, x2])
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs={"ela": ela_in, "noise": noise_in}, outputs=out)