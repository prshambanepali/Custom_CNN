# TODO: paired dataset loader (ela, noise, label)
import os
from pathlib import Path
import tensorflow as tf

CLASS_NAMES = ["authentic", "copy_move", "enhancement", "removal_inpainting", "splicing"]

def _list_files(root_dir: Path):
    # root_dir: data/processed/train
    ela_root = root_dir / "ela"
    noise_root = root_dir / "noise"

    pairs = []
    labels = []

    for label, cls in enumerate(CLASS_NAMES):
        ela_cls = ela_root / cls
        noise_cls = noise_root / cls
        if not ela_cls.exists() or not noise_cls.exists():
            continue

        ela_files = sorted([p for p in ela_cls.glob("*.png")])
        for epath in ela_files:
            npath = noise_cls / epath.name
            if npath.exists():
                pairs.append((str(epath), str(npath)))
                labels.append(label)

    return pairs, labels

def _decode_image(path, img_size, channels):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=channels, expand_animations=False)
    img = tf.image.resize(img, img_size, method="bilinear")
    img = tf.cast(img, tf.float32) / 255.0
    return img

def make_paired_dataset(
    processed_split_dir: str,
    img_size=(224, 224),
    batch_size=16,
    shuffle=True,
    seed=42,
):
    root_dir = Path(processed_split_dir)
    pairs, labels = _list_files(root_dir)

    ela_paths = [p[0] for p in pairs]
    noise_paths = [p[1] for p in pairs]
    y = tf.constant(labels, dtype=tf.int32)

    ds = tf.data.Dataset.from_tensor_slices((ela_paths, noise_paths, y))

    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=seed, reshuffle_each_iteration=True)

    def _map(epath, npath, label):
        ela = _decode_image(epath, img_size, channels=3)     # ELA: RGB
        noise = _decode_image(npath, img_size, channels=1)   # Noise: grayscale
        label_onehot = tf.one_hot(label, depth=len(CLASS_NAMES))
        return {"ela": ela, "noise": noise}, label_onehot

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, len(labels)