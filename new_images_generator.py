import os
import random
import shutil

# =========================
# CONFIG — EDIT THESE
# =========================
SOURCE_FOLDER = r"P:\Tampered Image\Dataset\All dataset downloaded\Kaggle_tampered\DF2023_V15_train\COCO_V15"
TXT_FILE = r"P:\Tampered Image\Dataset\Practice\Dataset_used_file_name_ALL\Tampered_used.txt"
DEST_FOLDER = r"P:\Minor_Defence\Custom_CNN\image"
NUM_FILES = 20

# =========================
# CREATE DEST FOLDER
# =========================
os.makedirs(DEST_FOLDER, exist_ok=True)

# =========================
# READ TXT FILE
# =========================
with open(TXT_FILE, "r") as f:
    excluded_files = set(line.strip() for line in f if line.strip())

print(f"Files listed in txt: {len(excluded_files)}")

# =========================
# GET ALL FILES FROM SOURCE
# =========================
all_files = [
    f for f in os.listdir(SOURCE_FOLDER)
    if os.path.isfile(os.path.join(SOURCE_FOLDER, f))
]

print(f"Total files in source: {len(all_files)}")

# =========================
# FILTER FILES NOT IN TXT
# =========================
available_files = [f for f in all_files if f not in excluded_files]

print(f"Available files not in txt: {len(available_files)}")

# =========================
# CHECK ENOUGH FILES
# =========================
if len(available_files) < NUM_FILES:
    raise ValueError("Not enough files available to copy!")

# =========================
# RANDOM SELECT
# =========================
selected = random.sample(available_files, NUM_FILES)

# =========================
# COPY FILES
# =========================
for file in selected:
    src = os.path.join(SOURCE_FOLDER, file)
    dst = os.path.join(DEST_FOLDER, file)
    shutil.copy2(src, dst)

print(f"\n✅ Successfully copied {NUM_FILES} random files.")