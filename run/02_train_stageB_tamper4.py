import sys
from pathlib import Path
import tensorflow as tf
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset_pair_hier import make_dataset, TAMPER_4
from src.models.dual_branch_cnn_hier import build_dual_branch

DATA_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "outputs" / "models"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224,224)
BATCH = 16
EPOCHS = 40
LR = 1e-4

def main():
    train_ds, n_train, num_classes = make_dataset(str(DATA_DIR/"train"), mode="tamper4", img_size=IMG_SIZE, batch_size=BATCH, shuffle=True)
    val_ds, n_val, _ = make_dataset(str(DATA_DIR/"val"), mode="tamper4", img_size=IMG_SIZE, batch_size=BATCH, shuffle=False)

    print("StageB Tamper4 | n_train:", n_train, "n_val:", n_val, "classes:", TAMPER_4)

    model = build_dual_branch(img_size=IMG_SIZE, num_classes=4, dropout=0.25)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(LR),
        loss="categorical_crossentropy", 
        metrics=["accuracy"]
    )

    ckpt = str(MODEL_DIR / "best_stageB_tamper4.keras")
    callbacks = [
        ModelCheckpoint(ckpt, monitor="val_accuracy", save_best_only=True, verbose=1),
        EarlyStopping(monitor="val_accuracy", patience=8, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
    ]

    model.fit(train_ds, validation_data=val_ds, epochs=EPOCHS, callbacks=callbacks, verbose=1)
    model.save(str(MODEL_DIR / "final_stageB_tamper4.keras"))
    print("✅ Saved:", ckpt)

if __name__ == "__main__":
    main()