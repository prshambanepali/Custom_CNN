import os
from pathlib import Path
from datetime import datetime

PROJECT_NAME = "tampered-image-forensics"

# ============
# FOLDERS
# ============
FOLDERS = [
    "config",
    "data/raw/authentic",
    "data/raw/copy_move",
    "data/raw/enhancement",
    "data/raw/removal_inpainting",
    "data/raw/splicing",
    "data/processed/train/ela/authentic",
    "data/processed/train/ela/copy_move",
    "data/processed/train/ela/enhancement",
    "data/processed/train/ela/removal_inpainting",
    "data/processed/train/ela/splicing",
    "data/processed/train/noise/authentic",
    "data/processed/train/noise/copy_move",
    "data/processed/train/noise/enhancement",
    "data/processed/train/noise/removal_inpainting",
    "data/processed/train/noise/splicing",
    "data/processed/val/ela/authentic",
    "data/processed/val/ela/copy_move",
    "data/processed/val/ela/enhancement",
    "data/processed/val/ela/removal_inpainting",
    "data/processed/val/ela/splicing",
    "data/processed/val/noise/authentic",
    "data/processed/val/noise/copy_move",
    "data/processed/val/noise/enhancement",
    "data/processed/val/noise/removal_inpainting",
    "data/processed/val/noise/splicing",
    "data/processed/test/ela/authentic",
    "data/processed/test/ela/copy_move",
    "data/processed/test/ela/enhancement",
    "data/processed/test/ela/removal_inpainting",
    "data/processed/test/ela/splicing",
    "data/processed/test/noise/authentic",
    "data/processed/test/noise/copy_move",
    "data/processed/test/noise/enhancement",
    "data/processed/test/noise/removal_inpainting",
    "data/processed/test/noise/splicing",
    "data/splits",
    "notebooks",
    "src/utils",
    "src/preprocessing",
    "src/data",
    "src/models",
    "src/train",
    "src/explain",
    "src/infer",
    "outputs/models",
    "outputs/logs",
    "outputs/reports",
    "outputs/gradcam_results",
    "run",
]

# ============
# FILES (placeholders)
# ============
FILES = {
    ".gitignore": """# Python
__pycache__/
*.pyc
*.pyo
*.pyd

# Envs
.venv/
venv/
env/

# IDE
.vscode/
.idea/

# OS
.DS_Store
Thumbs.db

# Outputs
outputs/
data/processed/
""",
    "README.md": f"""# {PROJECT_NAME}

Project scaffold created on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Goal
Authentic vs Tampered (Copy-Move, Enhancement, Removal/Inpainting, Splicing)
using dual-branch CNN with ELA + Noise residual maps + Grad-CAM localization.

## Folders
- `data/raw/` : your original dataset by class
- `data/processed/` : generated ELA + noise maps split into train/val/test
- `src/` : code modules
- `run/` : runnable scripts
- `outputs/` : models, reports, Grad-CAM results
""",
    "requirements.txt": """numpy
opencv-python
Pillow
tqdm
scikit-learn
matplotlib
tensorflow
pyyaml
""",
    "config/config.yaml": """# Example config
project: tampered-image-forensics
img_size: [224, 224]
batch_size: 16
epochs: 50
lr: 0.0001
dropout: 0.25
seed: 42

paths:
  raw_data: data/raw
  processed_data: data/processed
  outputs: outputs
""",
    "config/labels.json": """{
  "0": "authentic",
  "1": "copy_move",
  "2": "enhancement",
  "3": "removal_inpainting",
  "4": "splicing"
}
""",
    "src/__init__.py": "",
    "src/utils/io_utils.py": "# TODO: file I/O helpers\n",
    "src/utils/seed.py": "# TODO: reproducibility seed setter\n",
    "src/utils/metrics.py": "# TODO: metrics (acc, f1, auc, confusion matrix)\n",
    "src/utils/viz.py": "# TODO: plotting utilities\n",
    "src/preprocessing/ela.py": "# TODO: ELA generation code\n",
    "src/preprocessing/srm_filters.py": "# TODO: SRM filter kernels\n",
    "src/preprocessing/noise_map.py": "# TODO: noise residual map generation\n",
    "src/preprocessing/build_processed_dataset.py": "# TODO: convert raw -> processed (ela + noise)\n",
    "src/data/dataset_pair.py": "# TODO: paired dataset loader (ela, noise, label)\n",
    "src/data/augmentations.py": "# TODO: augmentations\n",
    "src/models/dual_branch_cnn.py": "# TODO: dual-branch CNN (Figure-like)\n",
    "src/models/efficient_dual_branch.py": "# TODO: optional EfficientNetV2 dual-branch\n",
    "src/train/trainer.py": "# TODO: training pipeline\n",
    "src/train/callbacks.py": "# TODO: callbacks (EarlyStopping, ReduceLR, Checkpoint)\n",
    "src/explain/gradcam.py": "# TODO: Grad-CAM for 2-input Keras model\n",
    "src/explain/fuse_heatmaps.py": "# TODO: fuse ELA + noise Grad-CAM heatmaps\n",
    "src/infer/predict.py": "# TODO: single image inference + auto-generate ela/noise\n",
    "src/infer/batch_predict.py": "# TODO: batch inference -> CSV\n",
    "run/01_build_processed_dataset.py": "# TODO: script entrypoint to build processed dataset\n",
    "run/02_train_5class.py": "# TODO: script entrypoint to train 5-class model\n",
    "run/03_evaluate.py": "# TODO: script entrypoint to evaluate model\n",
    "run/04_gradcam_on_image.py": "# TODO: script entrypoint to run gradcam on image\n",
}

def safe_write_file(path: Path, content: str):
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")

def main():
    root = Path(PROJECT_NAME)
    root.mkdir(parents=True, exist_ok=True)

    # Create folders
    for folder in FOLDERS:
        (root / folder).mkdir(parents=True, exist_ok=True)

    # Create files
    for rel_path, content in FILES.items():
        safe_write_file(root / rel_path, content)

    print(f"✅ Project structure created: {root.resolve()}")
    print("Next:")
    print("1) Put dataset into data/raw/<class>/")
    print("2) Implement preprocessing in src/preprocessing/")
    print("3) Run scripts inside run/ when ready")

if __name__ == "__main__":
    main()