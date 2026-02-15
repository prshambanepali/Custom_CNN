from pathlib import Path
from collections import defaultdict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data" / "processed"

CLASSES = ["authentic", "copy_move", "enhancement", "removal_inpainting", "splicing"]
SPLITS = ["train", "val", "test"]

def main():
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATA_DIR:", DATA_DIR)
    print()

    for split in SPLITS:
        print(f"=== {split.upper()} ===")
        total_pairs = 0
        per_class = defaultdict(int)

        for cls in CLASSES:
            ela_dir = DATA_DIR / split / "ela" / cls
            noise_dir = DATA_DIR / split / "noise" / cls

            ela_files = set([p.name for p in ela_dir.glob("*.png")]) if ela_dir.exists() else set()
            noise_files = set([p.name for p in noise_dir.glob("*.png")]) if noise_dir.exists() else set()
            pairs = ela_files.intersection(noise_files)

            per_class[cls] = len(pairs)
            total_pairs += len(pairs)

        for cls in CLASSES:
            print(f"{cls:20s}: {per_class[cls]} pairs")

        print("TOTAL pairs:", total_pairs)
        print()

if __name__ == "__main__":
    main()