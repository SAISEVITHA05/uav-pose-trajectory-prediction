"""
Quick UAV Detection Demo using YOLOv8
---------------------------------------
Fine-tunes a pretrained YOLOv8 model briefly on the Seraphim drone detection
dataset, then runs it on a test image to show a detected bounding box.
This is a FAST demo script (few epochs, small data) just to show the
detection pipeline working - not a final, fully trained detector.

HOW TO USE:
1. pip install ultralytics huggingface_hub
2. Run: python3 yolo_uav_quickstart.py
3. Check the output image it saves - it will have a box drawn on any
   detected drone.
"""

import os
from huggingface_hub import snapshot_download
from ultralytics import YOLO

# ----------------------------
# 1. Download the dataset (if not already present)
# ----------------------------
DATA_DIR = "seraphim-drone-dataset"

if not os.path.exists(DATA_DIR):
    print("Downloading Seraphim drone detection dataset...")
    snapshot_download(
        repo_id="lgrzybowski/seraphim-drone-detection-dataset",
        repo_type="dataset",
        local_dir=DATA_DIR,
    )
    print("Download complete.")
else:
    print(f"Found existing dataset folder: {DATA_DIR}")

# NOTE: After downloading, check the folder structure in VS Code.
# You need a data.yaml file (or you create one) that points to:
#   train: path/to/train/images
#   val: path/to/val/images
#   names: ['drone']
# If the dataset doesn't already include a data.yaml, create one next
# to this script - see 'seraphim_data.yaml' example below, edit the
# paths to match what you see inside DATA_DIR after downloading.

# ----------------------------
# 2. Load a pretrained YOLOv8 model and fine-tune briefly
# ----------------------------
print("\nLoading pretrained YOLOv8n model...")
model = YOLO("yolov8n.pt")  # small, fast pretrained model (auto-downloads)

# Point this to your dataset's yaml config file once you've checked the
# folder structure and confirmed the path below is correct.
DATA_YAML = "seraphim_data.yaml"

if os.path.exists(DATA_YAML):
    print(f"\nFine-tuning briefly on {DATA_YAML} (quick demo run: 5 epochs)...")
    model.train(data=DATA_YAML, epochs=5, imgsz=640, batch=8, name="uav_quickstart")
    print("Fine-tuning complete. Best weights saved under runs/detect/uav_quickstart/weights/best.pt")
else:
    print(f"\n[!] {DATA_YAML} not found yet.")
    print("Create this file (see instructions in this script) pointing to your")
    print("downloaded dataset's train/val image folders, then re-run this script.")
    print("For now, skipping fine-tuning and just testing the base pretrained model.")

# ----------------------------
# 3. Test on a sample image and save the result with boxes drawn
# ----------------------------
# Change this to point at any one image from your downloaded dataset
# (pick any image file inside the dataset folder to test on).
TEST_IMAGE = None  # <-- set this to a real image path before running, e.g.
                     #     "seraphim-drone-dataset/images/some_image.jpg"

if TEST_IMAGE and os.path.exists(TEST_IMAGE):
    print(f"\nRunning detection on {TEST_IMAGE}...")
    results = model(TEST_IMAGE)
    results[0].save(filename="uav_detection_result.jpg")
    print("Saved result to uav_detection_result.jpg - open it to see the detected box.")
else:
    print("\n[!] Set TEST_IMAGE to a real image path from your dataset to see a result.")
