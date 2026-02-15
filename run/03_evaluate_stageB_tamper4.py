import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, f1_score
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_pair_hier import make_dataset, TAMPER_4

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_stageB_tamper4.keras"
REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

def main():
    print("Stage B model:", MODEL_PATH)
    test_ds, n_test, _ = make_dataset(str(DATA_DIR / "test"), mode="tamper4", shuffle=False)
    print("n_test:", n_test)

    model = tf.keras.models.load_model(MODEL_PATH)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    y_true = []
    for _, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
    y_true = np.array(y_true)

    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print("\n=== Stage B (Tamper4) TEST REPORT ===")
    rep = classification_report(y_true, y_pred, target_names=TAMPER_4, digits=4)
    print(rep)
    print("Macro F1:", round(float(macro_f1), 4))

    (REPORT_DIR / "stageB_tamper4_classification_report.txt").write_text(rep, encoding="utf-8")
    (REPORT_DIR / "stageB_tamper4_macro_f1.txt").write_text(str(macro_f1), encoding="utf-8")

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    plt.imshow(cm)
    plt.title("Stage B Tamper4 - Confusion Matrix (TEST)")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.xticks(range(len(TAMPER_4)), TAMPER_4, rotation=45, ha="right")
    plt.yticks(range(len(TAMPER_4)), TAMPER_4)

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    out_path = REPORT_DIR / "stageB_tamper4_confusion_matrix.png"
    plt.savefig(out_path, dpi=200)
    print("\n✅ Saved:", out_path)

if __name__ == "__main__":
    main()