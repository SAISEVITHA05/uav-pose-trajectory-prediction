"""
Colab Training Script for YOLOv8 Drone Detector
================================================
Run this in Google Colab (with free T4 GPU) if CPU training on the laptop
is constrained or if you wish to train on the full Seraphim dataset.

Instructions:
1. Open Google Colab (https://colab.research.google.com).
2. Runtime -> Change runtime type -> Hardware accelerator: T4 GPU.
3. Paste and run the following cells.
"""

# Cell 1: Install packages
# !pip install ultralytics huggingface_hub pyyaml

# Cell 2: Download dataset and train
"""
import os
import zipfile
import yaml
from huggingface_hub import snapshot_download
from ultralytics import YOLO

# 1. Download Seraphim Dataset
DATA_DIR = "seraphim-drone-dataset"
if not os.path.exists(DATA_DIR):
    print("Downloading Seraphim dataset from HuggingFace...")
    snapshot_download(
        repo_id="lgrzybowski/seraphim-drone-detection-dataset",
        repo_type="dataset",
        local_dir=DATA_DIR
    )

# 2. Extract batch_001
os.makedirs("data/train/images", exist_ok=True)
os.makedirs("data/train/labels", exist_ok=True)
os.makedirs("data/val/images", exist_ok=True)
os.makedirs("data/val/labels", exist_ok=True)

with zipfile.ZipFile(f"{DATA_DIR}/train/images/batch_001.zip") as z:
    z.extractall("data/train/images")
with zipfile.ZipFile(f"{DATA_DIR}/train/labels/batch_001.zip") as z:
    z.extractall("data/train/labels")
with zipfile.ZipFile(f"{DATA_DIR}/test/images/batch_001.zip") as z:
    z.extractall("data/val/images")
with zipfile.ZipFile(f"{DATA_DIR}/test/labels/batch_001.zip") as z:
    z.extractall("data/val/labels")

# 3. Create data.yaml
data_yaml = {
    'path': os.path.abspath('data'),
    'train': 'train/images',
    'val': 'val/images',
    'names': {0: 'drone'}
}
with open('data/data.yaml', 'w') as f:
    yaml.dump(data_yaml, f)

# 4. Train YOLOv8n on GPU
model = YOLO('yolov8n.pt')
results = model.train(
    data='data/data.yaml',
    epochs=20,
    imgsz=640,
    batch=32,
    device=0, # GPU
    project='drone_yolo',
    name='seraphim_gpu'
)

# 5. Evaluate
metrics = model.val()
print("Precision:", metrics.results_dict['metrics/precision(B)'])
print("Recall:   ", metrics.results_dict['metrics/recall(B)'])
print("mAP50:    ", metrics.results_dict['metrics/mAP50(B)'])
"""
