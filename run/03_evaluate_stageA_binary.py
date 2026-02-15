import sys
from pathlib import Path
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_pair_hier import make_dataset

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_PATH = PROJECT_ROOT / "outputs" / "models" / "best_stageA_binary.keras"

def main():
    print("Stage A model:", MODEL_PATH)
    test_ds, n_test, _ = make_dataset(str(DATA_DIR / "test"), mode="binary", shuffle=False)
    print("n_test:", n_test)

    model = tf.keras.models.load_model(MODEL_PATH)
    probs = model.predict(test_ds, verbose=1)
    y_pred = np.argmax(probs, axis=1)

    y_true = []
    for _, y in test_ds:
        y_true.extend(np.argmax(y.numpy(), axis=1))
    y_true = np.array(y_true)

    print("\n=== Stage A (Binary) TEST REPORT ===")
    print(classification_report(y_true, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(y_true, y_pred))

if __name__ == "__main__":
    main()