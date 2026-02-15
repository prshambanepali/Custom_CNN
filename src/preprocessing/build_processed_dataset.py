import random
from pathlib import Path
from PIL import Image
import numpy as np
import cv2
from tqdm import tqdm

from .ela import ela_rgb
from .noise_map import srm30_residual_rgb

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

IMG_SIZE = (224, 224)
JPEG_QUALITY = 90

TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
SEED = 42
random.seed(SEED)

CLASSES_5 = ["authentic", "copy_move", "enhancement", "removal_inpainting", "splicing"]

def _is_image(p: Path):
    return p.suffix.lower() in [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]

def process_dataset():
    for cls in CLASSES_5:
        in_dir = RAW_DIR / cls
        if not in_dir.exists():
            print(f"⚠️ Missing: {in_dir}")
            continue

        files = [p for p in in_dir.rglob("*") if p.is_file() and _is_image(p)]
        random.shuffle(files)

        n = len(files)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)

        splits = {
            "train": files[:n_train],
            "val": files[n_train:n_train + n_val],
            "test": files[n_train + n_val:],
        }

        for split, split_files in splits.items():
            print(f"\n[{split}] {cls}: {len(split_files)}")

            ela_out_dir = PROCESSED_DIR / split / "ela" / cls
            noise_out_dir = PROCESSED_DIR / split / "noise" / cls
            ela_out_dir.mkdir(parents=True, exist_ok=True)
            noise_out_dir.mkdir(parents=True, exist_ok=True)

            for img_path in tqdm(split_files, desc=f"{split}/{cls}", unit="img"):
                try:
                    pil = Image.open(img_path).convert("RGB").resize(IMG_SIZE)
                    rgb = np.array(pil, dtype=np.uint8)

                    ela = ela_rgb(pil, JPEG_QUALITY)                 # (H,W,3) uint8
                    noise_rgb = srm30_residual_rgb(rgb)             # (H,W,3) uint8

                    name = img_path.stem + ".png"

                    cv2.imwrite(str(ela_out_dir / name), cv2.cvtColor(ela, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(noise_out_dir / name), cv2.cvtColor(noise_rgb, cv2.COLOR_RGB2BGR))

                except Exception as e:
                    print(f"❌ {img_path}: {e}")

    print("\n✅ Done. Saved to:", PROCESSED_DIR)

if __name__ == "__main__":
    process_dataset()