import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_pair_hier import make_dataset, TAMPER_4

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_A = PROJECT_ROOT / "outputs" / "models" / "best_stageA_binary.keras"
MODEL_B = PROJECT_ROOT / "outputs" / "models" / "best_stageB_tamper4.keras"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CLASS_5 = ["authentic"] + TAMPER_4  # [auth, copy_move, enhancement, removal_inpainting, splicing]

def main():
    print("StageA:", MODEL_A)
    print("StageB:", MODEL_B)

    # Build 5-class truth dataset from "binary" mode but keep class membership by reading folders:
    # Easiest: use existing processed folder structure directly.
    # We'll create y_true5 from folder mode by using make_dataset twice:
    #  - binary gives auth/tampered truth
    #  - tamper4 gives tamper type truth for tampered only
    #
    # For end-to-end: we iterate through the full processed/test structure ourselves.

    test_root = DATA_DIR / "test"
    ela_root = test_root / "ela"
    noise_root = test_root / "noise"

    # Collect all 5-class pairs
    pairs = []
    y_true5 = []
    for idx, cls in enumerate(CLASS_5):
        e_dir = ela_root / cls
        n_dir = noise_root / cls
        if not e_dir.exists() or not n_dir.exists():
            continue
        for epath in sorted(e_dir.glob("*.png")):
            npath = n_dir / epath.name
            if npath.exists():
                pairs.append((str(epath), str(npath)))
                y_true5.append(idx)

    print("Total test pairs (5-class):", len(pairs))

    # Make tf.data for inference
    def _decode(path, img_size=(224,224), channels=3):
        img = tf.io.read_file(path)
        img = tf.image.decode_image(img, channels=channels, expand_animations=False)
        img = tf.image.resize(img, img_size)
        img = tf.cast(img, tf.float32) / 255.0
        return img

    ela_paths = tf.constant([p[0] for p in pairs])
    noise_paths = tf.constant([p[1] for p in pairs])
    y_true5 = np.array(y_true5, dtype=np.int32)

    ds = tf.data.Dataset.from_tensor_slices((ela_paths, noise_paths))
    def _map(ep, npth):
        ela = _decode(ep, channels=3)
        noise = _decode(npth, channels=3)
        return {"ela": ela, "noise": noise}
    ds = ds.map(_map, num_parallel_calls=tf.data.AUTOTUNE).batch(16).prefetch(tf.data.AUTOTUNE)

    mA = tf.keras.models.load_model(MODEL_A)
    mB = tf.keras.models.load_model(MODEL_B)

    # Hierarchical prediction
    y_pred5 = []
    for batch in ds:
        pA = mA.predict(batch, verbose=0)            # (B,2)
        is_tampered = np.argmax(pA, axis=1)          # 0=auth, 1=tamp

        # default = authentic
        pred = np.zeros((len(is_tampered),), dtype=np.int32)

        # for tampered rows -> run stageB
        idxs = np.where(is_tampered == 1)[0]
        if len(idxs) > 0:
            sub = {"ela": tf.gather(batch["ela"], idxs),
                   "noise": tf.gather(batch["noise"], idxs)}
            pB = mB.predict(sub, verbose=0)          # (k,4)
            t = np.argmax(pB, axis=1) + 1            # +1 to map into 5-class (auth=0)
            pred[idxs] = t

        y_pred5.extend(pred.tolist())

    y_pred5 = np.array(y_pred5, dtype=np.int32)

    acc5 = accuracy_score(y_true5, y_pred5)
    print("\n=== Hierarchical 5-class TEST ===")
    print("Accuracy:", round(float(acc5), 4))

    rep = classification_report(y_true5, y_pred5, target_names=CLASS_5, digits=4)
    print(rep)
    (REPORT_DIR / "hierarchical_5class_report.txt").write_text(rep, encoding="utf-8")

    cm = confusion_matrix(y_true5, y_pred5)
    plt.figure(figsize=(9, 7))
    plt.imshow(cm)
    plt.title("Hierarchical 5-class Confusion Matrix (TEST)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(CLASS_5)), CLASS_5, rotation=45, ha="right")
    plt.yticks(range(len(CLASS_5)), CLASS_5)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    out_path = REPORT_DIR / "hierarchical_5class_confusion_matrix.png"
    plt.savefig(out_path, dpi=200)
    print("✅ Saved:", out_path)

if __name__ == "__main__":
    main()