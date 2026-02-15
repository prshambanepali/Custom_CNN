from pathlib import Path
from PIL import Image

# Project root (adjust if needed)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
NOISE_DIR = PROJECT_ROOT / "data" / "processed" / "train" / "noise"

def main():
    print("Checking noise maps inside:", NOISE_DIR)
    print()

    if not NOISE_DIR.exists():
        print("❌ Noise directory does not exist.")
        return

    checked = 0

    for class_dir in NOISE_DIR.iterdir():
        if not class_dir.is_dir():
            continue

        files = list(class_dir.glob("*.png"))
        if not files:
            continue

        sample = files[0]
        img = Image.open(sample)

        print(f"Class: {class_dir.name}")
        print(f"Sample file: {sample.name}")
        print(f"Mode: {img.mode}")
        print(f"Size: {img.size}")
        print("-" * 40)

        checked += 1

    if checked == 0:
        print("⚠️ No PNG files found in noise directory.")
    else:
        print("✅ Check complete.")

if __name__ == "__main__":
    main()