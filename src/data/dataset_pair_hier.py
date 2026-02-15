from pathlib import Path
import tensorflow as tf

CLASSES_5 = ["authentic", "copy_move", "enhancement", "removal_inpainting", "splicing"]
TAMPER_4 = ["copy_move", "enhancement", "removal_inpainting", "splicing"]

def _decode(path, img_size, channels):
    img = tf.io.read_file(path)
    img = tf.image.decode_image(img, channels=channels, expand_animations=False)
    img = tf.image.resize(img, img_size)
    img = tf.cast(img, tf.float32) / 255.0
    return img

def make_dataset(split_dir: str, mode: str, img_size=(224,224), batch_size=16, shuffle=True, seed=42):
    """
    mode:
      - "binary": authentic vs tampered
      - "tamper4": copy_move/enhancement/removal_inpainting/splicing (authentic excluded)
    """
    root = Path(split_dir)
    ela_root = root / "ela"
    noise_root = root / "noise"

    pairs = []
    labels = []

    if mode == "binary":
        # authentic -> 0, any tampered -> 1
        for cls in CLASSES_5:
            e_dir = ela_root / cls
            n_dir = noise_root / cls
            if not e_dir.exists() or not n_dir.exists():
                continue
            for epath in sorted(e_dir.glob("*.png")):
                npath = n_dir / epath.name
                if npath.exists():
                    pairs.append((str(epath), str(npath)))
                    labels.append(0 if cls == "authentic" else 1)

        num_classes = 2

    elif mode == "tamper4":
        # only tampered classes, mapped 0..3
        for idx, cls in enumerate(TAMPER_4):
            e_dir = ela_root / cls
            n_dir = noise_root / cls
            if not e_dir.exists() or not n_dir.exists():
                continue
            for epath in sorted(e_dir.glob("*.png")):
                npath = n_dir / epath.name
                if npath.exists():
                    pairs.append((str(epath), str(npath)))
                    labels.append(idx)

        num_classes = 4
    else:
        raise ValueError("mode must be 'binary' or 'tamper4'")

    ela_paths = [p[0] for p in pairs]
    noise_paths = [p[1] for p in pairs]
    y = tf.constant(labels, dtype=tf.int32)

    ds = tf.data.Dataset.from_tensor_slices((ela_paths, noise_paths, y))
    if shuffle:
        ds = ds.shuffle(buffer_size=len(labels), seed=seed, reshuffle_each_iteration=True)

    def _map(epath, npath, label):
        ela = _decode(epath, img_size, channels=3)       # ELA RGB
        noise = _decode(npath, img_size, channels=3)     # ✅ NOISE RGB (3-channel)
        y_oh = tf.one_hot(label, depth=num_classes)
        return {"ela": ela, "noise": noise}, y_oh

    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    return ds, len(labels), num_classes