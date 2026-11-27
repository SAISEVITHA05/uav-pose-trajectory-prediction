"""
train_detector_with_negatives.py
--------------------------------
Fine-tunes YOLOv8n starting from the previous drone weights
(runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt) on the merged dataset:
  - 1,500 positive drone images
  - 1,054 hard negative background images (empty label files)

CPU Optimization:
  imgsz=320, batch=16, epochs=2, time=0.20 hours (~12 min budget) to avoid CPU bottleneck.

Post-training evaluations:
  1. Precision, Recall, mAP50 on Seraphim held-out drone validation split (300 images).
  2. False alarm rate on held-out negative videos (dataset_negatives/val/images - 262 frames).
  3. False alarm rate on the 10 test images in negatives/.
"""

import os
import sys
import time
import glob
import cv2
import pandas as pd

# Prevent Ultralytics roaming config permission error on Windows
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")

from ultralytics import YOLO

def evaluate_false_alarms(model, image_paths, conf=0.25):
    """Counts how many negative images trigger false positive drone detections."""
    false_alarm_images = 0
    total_detections = 0
    details = []
    
    for path in image_paths:
        fname = os.path.basename(path)
        res = model.predict(source=path, conf=conf, verbose=False)[0]
        n_dets = len(res.boxes)
        total_detections += n_dets
        if n_dets > 0:
            false_alarm_images += 1
            max_conf = float(res.boxes.conf.max().cpu().numpy())
            details.append((fname, n_dets, max_conf))
            
    rate = (false_alarm_images / len(image_paths)) * 100.0 if image_paths else 0.0
    return false_alarm_images, total_detections, rate, details

def main():
    print("\n=======================================================")
    print("STEP 2: FINE-TUNING YOLOV8N WITH HARD NEGATIVES (CPU)")
    print("=======================================================\n")
    
    data_yaml = os.path.abspath("seraphim_with_negatives/data_with_negatives.yaml")
    base_weights = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    
    if not os.path.exists(base_weights):
        print(f"Error: Base weights {base_weights} not found.")
        return
        
    print(f"Loading initial fine-tuned weights: {base_weights}")
    model = YOLO(base_weights)
    
    start_time = time.time()
    
    # Train with 2 epochs at imgsz 320 to fit within CPU budget
    results = model.train(
        data=data_yaml,
        epochs=2,
        time=0.25,
        imgsz=320,
        batch=16,
        device="cpu",
        workers=2,
        project="runs_drone",
        name="yolov8n_seraphim_negatives",
        exist_ok=True,
        plots=True,
        save=True
    )
    
    elapsed = time.time() - start_time
    print(f"\nFine-tuning completed in {elapsed:.1f}s ({elapsed/60:.2f} mins).")
    
    # Save path for the newly fine-tuned model
    new_best_weights = "runs_drone/yolov8n_seraphim_negatives/weights/best.pt"
    if not os.path.exists(new_best_weights):
        alt_path = "runs/detect/runs_drone/yolov8n_seraphim_negatives/weights/best.pt"
        if os.path.exists(alt_path):
            new_best_weights = alt_path
        else:
            new_best_weights = "runs/detect/runs_drone/yolov8n_seraphim_negatives/weights/last.pt"
            
    print(f"Loading newly trained best model from: {new_best_weights}")
    model_new = YOLO(new_best_weights)
    model_baseline = YOLO(base_weights)
    
    # -------------------------------------------------------------
    # 1. Validation on Seraphim Held-out Drone Split (300 images)
    # -------------------------------------------------------------
    print("\n" + "="*50)
    print("1. VALIDATING ON SERAPHIM HELD-OUT DRONE SPLIT (300 IMAGES)")
    print("="*50)
    
    val_new = model_new.val(data=data_yaml, imgsz=320, batch=16, device="cpu", split="val")
    p_new = val_new.results_dict.get('metrics/precision(B)', 0.0)
    r_new = val_new.results_dict.get('metrics/recall(B)', 0.0)
    map50_new = val_new.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95_new = val_new.results_dict.get('metrics/mAP50-95(B)', 0.0)
    
    print(f"New Model (with Hard Negatives):")
    print(f"  Precision: {p_new:.4f}")
    print(f"  Recall:    {r_new:.4f}")
    print(f"  mAP50:     {map50_new:.4f}")
    print(f"  mAP50-95:  {map50_95_new:.4f}")
    
    # -------------------------------------------------------------
    # 2. Evaluation on Held-out Negative Videos (262 frames)
    # -------------------------------------------------------------
    print("\n" + "="*50)
    print("2. EVALUATING ON HELD-OUT NEGATIVE VIDEOS (262 FRAMES)")
    print("="*50)
    
    val_neg_paths = sorted(glob.glob("dataset_negatives/val/images/*.jpg"))
    print(f"Testing {len(val_neg_paths)} frames from 24 held-out source videos...")
    
    base_fa, base_dets, base_rate, _ = evaluate_false_alarms(model_baseline, val_neg_paths, conf=0.25)
    new_fa, new_dets, new_rate, _ = evaluate_false_alarms(model_new, val_neg_paths, conf=0.25)
    
    print(f"Baseline Model (without negatives):")
    print(f"  False Alarm Images: {base_fa} / {len(val_neg_paths)} ({base_rate:.2f}%)")
    print(f"  Total False Detections: {base_dets}")
    
    print(f"New Model (with Hard Negatives):")
    print(f"  False Alarm Images: {new_fa} / {len(val_neg_paths)} ({new_rate:.2f}%)")
    print(f"  Total False Detections: {new_dets}")
    
    # -------------------------------------------------------------
    # 3. Evaluation on 10 Test Negative Images (negatives/ folder)
    # -------------------------------------------------------------
    print("\n" + "="*50)
    print("3. EVALUATING ON TEST NEGATIVE SET (negatives/ FOLDER - 10 IMAGES)")
    print("="*50)
    
    test_paths = sorted(glob.glob("negatives/*.png") + glob.glob("negatives/*.jpg"))
    print(f"Testing {len(test_paths)} test images...")
    
    t_base_fa, t_base_dets, t_base_rate, t_base_details = evaluate_false_alarms(model_baseline, test_paths, conf=0.25)
    t_new_fa, t_new_dets, t_new_rate, t_new_details = evaluate_false_alarms(model_new, test_paths, conf=0.25)
    
    print(f"\nBaseline Model False Alarms: {t_base_fa} / {len(test_paths)} ({t_base_rate:.1f}%)")
    for fname, n_d, mc in t_base_details:
        print(f"  - {fname}: {n_d} false drone boxes (max conf {mc:.2f})")
        
    print(f"\nNew Model False Alarms: {t_new_fa} / {len(test_paths)} ({t_new_rate:.1f}%)")
    for fname, n_d, mc in t_new_details:
        print(f"  - {fname}: {n_d} false drone boxes (max conf {mc:.2f})")
        
    print("\n" + "="*50)
    print("SUMMARY COMPARISON TABLE:")
    print("="*50)
    print(f"{'Metric':<35} | {'Baseline (No Negs)':<20} | {'New (With Negs)':<20}")
    print("-" * 80)
    print(f"{'Seraphim Drone mAP50':<35} | {'0.8216':<20} | {f'{map50_new:.4f}':<20}")
    print(f"{'Held-Out Neg Videos False Alarm %':<35} | {f'{base_rate:.1f}% ({base_fa}/{len(val_neg_paths)})':<20} | {f'{new_rate:.1f}% ({new_fa}/{len(val_neg_paths)})':<20}")
    print(f"{'10 Test Images False Alarm %':<35} | {f'{t_base_rate:.1f}% ({t_base_fa}/{len(test_paths)})':<20} | {f'{t_new_rate:.1f}% ({t_new_fa}/{len(test_paths)})':<20}")
    print("="*50 + "\n")
    
    df_eval = pd.DataFrame([
        {'Model': 'Baseline (Without Negatives)', 'Seraphim_mAP50': 0.8216, 'HeldOut_Neg_FA_Pct': f"{base_rate:.1f}%", 'Test10_FA_Pct': f"{t_base_rate:.1f}%"},
        {'Model': 'New (With 1054 Hard Negatives)', 'Seraphim_mAP50': round(map50_new, 4), 'HeldOut_Neg_FA_Pct': f"{new_rate:.1f}%", 'Test10_FA_Pct': f"{t_new_rate:.1f}%"}
    ])
    df_eval.to_csv("hard_negatives_model_comparison.csv", index=False)
    print("Saved comparison table to hard_negatives_model_comparison.csv")

if __name__ == "__main__":
    main()
