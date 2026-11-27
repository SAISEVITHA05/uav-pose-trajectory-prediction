"""
eval_negatives.py
-----------------
Runs the multi-object detector (detect_all.py) on all bird / airplane images
stored in the 'negatives/' directory.

Evaluates:
  1. Does the system recognise birds/airplanes as birds/airplanes?
  2. Does the system falsely classify any bird/airplane as a 'drone'?
  3. Saves visual inspection images to negatives_annotated/
"""

import os
import glob
import cv2
import pandas as pd

# Avoid Ultralytics config permission error on Windows
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")

from detect_all import MultiObjectDetector

def evaluate_negatives(negatives_dir="negatives", output_dir="negatives_annotated"):
    print(f"\n=======================================================")
    print(f"EVALUATING NEGATIVE SAMPLES (BIRDS / AIRPLANES)")
    print(f"Folder: {negatives_dir}")
    print(f"=======================================================\n")
    
    if not os.path.exists(negatives_dir):
        print(f"Notice: The folder '{negatives_dir}' does not exist.")
        return
        
    valid_exts = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp")
    image_paths = []
    for ext in valid_exts:
        image_paths.extend(glob.glob(os.path.join(negatives_dir, ext)))
        
    image_paths = sorted(image_paths)
    
    if len(image_paths) == 0:
        print(f"The folder '{negatives_dir}' is EMPTY (no images found).")
        print("Please place bird/airplane images in 'negatives/' to evaluate false positives.")
        return
        
    print(f"Found {len(image_paths)} images in '{negatives_dir}'.")
    os.makedirs(output_dir, exist_ok=True)
    
    detector = MultiObjectDetector(
        drone_model_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
        coco_model_path="yolov8n.pt",
        drone_conf=0.25,
        coco_conf=0.25
    )
    
    results = []
    drone_false_positives = 0
    total_detections = 0
    
    for img_path in image_paths:
        fname = os.path.basename(img_path)
        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Could not read {fname}, skipping.")
            continue
            
        dets = detector.detect(img)
        total_detections += len(dets)
        
        has_drone = False
        det_summaries = []
        
        for d in dets:
            cls = d['class']
            conf = d['conf']
            box = [round(v, 1) for v in d['box']]
            det_summaries.append(f"{cls} ({conf:.2f})")
            
            if cls.lower() == 'drone':
                has_drone = True
                drone_false_positives += 1
                color = (0, 0, 255) # Red for false alarm
            else:
                color = (0, 255, 0) # Green for correct non-drone
                
            x1, y1, x2, y2 = [int(v) for v in box]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img, f"{cls} {conf:.2f}", (x1, max(20, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
                        
        out_path = os.path.join(output_dir, f"annotated_{fname}")
        cv2.imwrite(out_path, img)
        
        summary_str = ", ".join(det_summaries) if det_summaries else "None detected"
        print(f"[{fname}] Detections: {summary_str} | Called Drone: {'YES (FALSE POSITIVE!)' if has_drone else 'NO'}")
        
        results.append({
            'filename': fname,
            'detections': summary_str,
            'num_detections': len(dets),
            'called_drone': has_drone,
            'annotated_image': out_path
        })
        
    df_res = pd.DataFrame(results)
    csv_report = os.path.join(output_dir, "negatives_report.csv")
    df_res.to_csv(csv_report, index=False)
    
    print("\n-------------------------------------------------------")
    print(f"NEGATIVE EVALUATION SUMMARY:")
    print(f"Total images evaluated:          {len(image_paths)}")
    print(f"Total objects detected:          {total_detections}")
    print(f"Images with FALSE DRONE ALARM:   {sum(df_res['called_drone'])} / {len(image_paths)} ({(sum(df_res['called_drone'])/len(image_paths))*100:.1f}%)")
    print(f"Total FALSE DRONE detections:    {drone_false_positives}")
    print(f"Annotated images saved to:       {output_dir}/")
    print(f"Detailed CSV report saved to:    {csv_report}")
    print("-------------------------------------------------------\n")
    return df_res

if __name__ == "__main__":
    evaluate_negatives()
