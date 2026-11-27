"""
train_yolo_negatives_colab.py
-----------------------------
Google Colab script for GPU-accelerated training of YOLOv8n with hard negatives at imgsz=640.

Instructions for Google Colab:
  1. Open a new Colab notebook with GPU runtime (Runtime -> Change runtime type -> T4 GPU).
  2. Install dependencies:
       !pip install ultralytics
  3. Upload seraphim_with_negatives.zip and runs_drone_best.zip (or run the dataset download block).
  4. Run this script:
       !python train_yolo_negatives_colab.py
"""

import os
from ultralytics import YOLO

def main():
    print("Starting YOLOv8n Hard-Negative Fine-Tuning on GPU (Google Colab)...")
    
    # Check if GPU is available
    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")
    
    # Path to dataset config
    data_yaml = "seraphim_with_negatives/data_with_negatives.yaml"
    base_weights = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    if not os.path.exists(base_weights):
        base_weights = "yolov8n.pt"
        
    model = YOLO(base_weights)
    
    # Full GPU training: imgsz 640, 10 epochs, batch 16
    results = model.train(
        data=data_yaml,
        epochs=10,
        imgsz=640,
        batch=16,
        device=device,
        workers=4,
        project="colab_runs_drone",
        name="yolov8n_seraphim_negatives_640",
        exist_ok=True,
        plots=True,
        save=True
    )
    
    print("\nRunning full validation on held-out split...")
    val_res = model.val(data=data_yaml, imgsz=640, batch=16, device=device, split="val")
    print(val_res.results_dict)

if __name__ == "__main__":
    main()
