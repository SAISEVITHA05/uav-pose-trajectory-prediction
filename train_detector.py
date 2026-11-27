import os
import sys
import time
from ultralytics import YOLO

def main():
    print("Initializing YOLOv8n fine-tuning on Seraphim subset...")
    data_yaml = os.path.abspath("seraphim_subset/data.yaml")
    
    # Load pretrained YOLOv8n
    model = YOLO("yolov8n.pt")
    
    # Train settings: imgsz 320, batch 8, CPU training, cap at small epochs / time
    # User requested: "fine-tune yolov8n.pt on a SUBSET of Seraphim (about 1500 train images, imgsz 416 or 320, batch 8).
    # Use ultralytics time= (hours) or a small epoch count so it finishes in about 40 min."
    start_time = time.time()
    
    results = model.train(
        data=data_yaml,
        epochs=5,             # 5 epochs keeps training under the 40-min cap on CPU
        time=0.5,             # Or cap at 0.5 hours (30 min) maximum
        imgsz=320,
        batch=8,
        device="cpu",
        workers=2,
        project="runs_drone",
        name="yolov8n_seraphim",
        exist_ok=True,
        plots=True,
        save=True
    )
    
    elapsed = time.time() - start_time
    print(f"Training completed in {elapsed:.1f}s ({elapsed/60:.2f} mins).")
    
    # Validate on held-out split
    print("\nRunning validation on held-out split...")
    val_results = model.val(data=data_yaml, imgsz=320, batch=8, device="cpu", split="val")
    
    # Print metrics
    p = val_results.results_dict.get('metrics/precision(B)', 0.0)
    r = val_results.results_dict.get('metrics/recall(B)', 0.0)
    map50 = val_results.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = val_results.results_dict.get('metrics/mAP50-95(B)', 0.0)
    
    print("\n" + "="*50)
    print("FINAL VALIDATION METRICS (HELD-OUT SET):")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"mAP50:     {map50:.4f}")
    print(f"mAP50-95:  {map50_95:.4f}")
    print("="*50)

if __name__ == "__main__":
    main()
