import os
from ultralytics import YOLO

def evaluate():
    model_path = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    data_yaml = "seraphim_subset/data.yaml"
    
    print(f"Loading best model from {model_path}...")
    model = YOLO(model_path)
    
    print("Running evaluation on held-out split with plots=True...")
    metrics = model.val(
        data=data_yaml,
        imgsz=320,
        batch=16,
        device="cpu",
        plots=True,
        project="runs_eval",
        name="drone_val",
        exist_ok=True
    )
    
    p = metrics.results_dict.get('metrics/precision(B)', 0.0)
    r = metrics.results_dict.get('metrics/recall(B)', 0.0)
    map50 = metrics.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = metrics.results_dict.get('metrics/mAP50-95(B)', 0.0)
    
    print("\n" + "="*50)
    print("EVALUATION ON HELD-OUT SPLIT:")
    print(f"Precision: {p:.4f}")
    print(f"Recall:    {r:.4f}")
    print(f"mAP50:     {map50:.4f}")
    print(f"mAP50-95:  {map50_95:.4f}")
    print("="*50)

if __name__ == "__main__":
    evaluate()
