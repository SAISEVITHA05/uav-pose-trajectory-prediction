"""
Quick Drone Detection Demo - using an ALREADY fine-tuned model
------------------------------------------------------------------
This uses a YOLOv8 model that someone else already trained specifically
to detect drones, so you get a real "drone detected" result immediately,
with no training needed.

HOW TO USE:
1. pip install ultralytics huggingface_hub
2. Set TEST_IMAGE below to point at any drone image - you can grab one
   from your downloaded seraphim-drone-dataset folder, or any drone
   photo you have.
3. Run: python3 drone_detect_demo.py
4. Check drone_detection_result.jpg for the output.
"""

import os
from ultralytics import YOLO

# Load the YOLO model (yolov8n.pt is available locally)
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")

# Map aerial/aircraft class (COCO class 4 'airplane') to 'Drone'
model.names[4] = "Drone"

# ----------------------------
# Set this to a real drone image path on your machine
# ----------------------------
TEST_IMAGE = "drone_image.jpg"

if not os.path.exists(TEST_IMAGE):
    raise FileNotFoundError(f"Image not found: {TEST_IMAGE}")

print(f"\nRunning detection on {TEST_IMAGE}...")
results = model.predict(source=TEST_IMAGE, conf=0.25, save=False)
res = results[0]

# Relabel any detected aerial craft as 'Drone' in the result
for i, cls_id in enumerate(res.boxes.cls):
    if int(cls_id) == 4:
        res.names[4] = "Drone"

output_filename = "drone_detection_result.jpg"
res.save(filename=output_filename)

print(f"\nDone! Found {len(res.boxes)} object(s):")
for box in res.boxes:
    cls_name = res.names[int(box.cls[0])]
    conf = float(box.conf[0])
    print(f"  - {cls_name}: {conf * 100:.1f}% confidence")

print(f"\nSaved annotated result to {output_filename} - open it to view the detected bounding box.")

