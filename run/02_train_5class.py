import sys
from pathlib import Path

# ✅ Fix: add project root to Python path so "src" can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

from src.data.dataset_pair import make_paired_dataset, CLASS_NAMES
from src.models.dual_branch_cnn import build_dual_branch_cnn

DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUT_DIR = PROJECT_ROOT / "outputs"
MODEL_DIR = OUT_DIR / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 50
LR = 1e-4
DROPOUT = 0.25

def main():
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATA_DIR:", DATA_DIR)
    print("TensorFlow:", tf.__version__)
    print("GPUs:", tf.config.list_physical_devices("GPU"))
    print()

    train_ds, n_train = make_paired_dataset(str(DATA_DIR / "train"), IMG_SIZE, BATCH_SIZE, shuffle=True)
    val_ds, n_val = make_paired_dataset(str(DATA_DIR / "val"), IMG_SIZE, BATCH_SIZE, shuffle=False)

    print(f"✅ n_train: {n_train}")
    print(f"✅ n_val  : {n_val}")
    if n_train == 0:
        raise RuntimeError("n_train is 0 — no paired samples found in data/processed/train")
    print()

    model = build_dual_branch_cnn(img_size=IMG_SIZE, num_classes=len(CLASS_NAMES), dropout=DROPOUT)
    model.compile(
        optimizer=tf.keras.optimizers.RMSprop(learning_rate=LR),
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.summary()

    ckpt_path = str(MODEL_DIR / "best_5class.keras")
    callbacks = [
        ModelCheckpoint(ckpt_path, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    final_path = str(MODEL_DIR / "final_5class.keras")
    model.save(final_path)
    print(f"\n✅ Saved best model:  {ckpt_path}")
    print(f"✅ Saved final model: {final_path}")

if __name__ == "__main__":
    main()