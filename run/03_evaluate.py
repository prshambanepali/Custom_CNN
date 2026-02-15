import sys
from pathlib import Path

# ✅ FIX: Add project root to Python path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from src.data.dataset_pair import make_paired_dataset, CLASS_NAMES

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_5class.keras"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

def main():
    print("MODEL_PATH:", MODEL_PATH)
    print("DATA_DIR:", DATA_DIR)
    print()

    test_ds, n_test = make_paired_dataset(
        str(DATA_DIR / "test"),
        IMG_SIZE,
        BATCH_SIZE,
        shuffle=False
    )

    print("n_test:", n_test)
    if n_test == 0:
        raise RuntimeError("No test samples found.")

    model = tf.keras.models.load_model(MODEL_PATH)

    print("\nRunning predictions...")
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    # Extract true labels
    y_true = []
    for _, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
    y_true = np.array(y_true)

    # Classification report
    report = classification_report(
        y_true,
        y_pred,
        target_names=CLASS_NAMES,
        digits=4
    )

    print("\nClassification Report:\n")
    print(report)

    (REPORT_DIR / "classification_report.txt").write_text(
        report,
        encoding="utf-8"
    )

    # Confusion Matrix
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8,6))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(CLASS_NAMES)), CLASS_NAMES, rotation=45, ha="right")
    plt.yticks(range(len(CLASS_NAMES)), CLASS_NAMES)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=200)

    print("\n✅ Saved report + confusion matrix to:", REPORT_DIR)

if __name__ == "__main__":
    main()