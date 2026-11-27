"""
arbitration_benchmark.py
------------------------
Implements and benchmarks 3 arbitration rule variants against the baseline rule:

Rule Definitions:
  - Baseline: Current detect_all.py rule (Drone overrides airplane at conf >= 0.25; drone overrides bird if conf >= bird conf).
  - Variant 1 (High-Confidence Margin & Bird Prior):
      * If COCO detects airplane: COCO wins if conf_coco >= 0.80 OR (conf_coco > conf_drone + 0.20). Else Drone wins.
      * If COCO detects bird: COCO wins if conf_coco >= 0.50 and conf_coco > conf_drone. Else Drone wins.
  - Variant 2 (Physical Scale-Aware Prior + Margin):
      * If box area > 25% of image (macro airliner/aircraft) and COCO airplane >= 0.50: COCO airplane wins.
      * For normal boxes: COCO airplane wins if conf_coco >= 0.80 and conf_coco > conf_drone + 0.10.
      * For birds: COCO bird wins if conf_coco >= 0.50.
  - Variant 3 (Strict Multi-Class Thresholding):
      * For airplane: Drone wins only if box area < 25% and conf_drone >= conf_coco - 0.10.
      * For bird: Drone wins only if conf_drone > conf_coco + 0.15.

Evaluated on:
  1. 50 held-out negative frames from thesis dataset (dataset_negatives/val/images).
  2. 10 test images (negatives/).
  3. Positive drone test image (drone_image.jpg).
  4. Video sample (drone_video.mp4 - 50 frames).
"""

import os
import glob
import cv2
import numpy as np
import pandas as pd

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO

def compute_iou(box1, box2):
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    b1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    b2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = b1_area + b2_area - inter
    return inter / union if union > 0 else 0.0

class MultiRuleDetector:
    def __init__(self, drone_model_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
                 coco_model_path="yolov8n.pt", drone_conf=0.25, coco_conf=0.25):
        self.drone_model = YOLO(drone_model_path)
        self.coco_model = YOLO(coco_model_path)
        self.drone_conf = drone_conf
        self.coco_conf = coco_conf

    def get_raw_detections(self, img):
        raw = []
        res_d = self.drone_model.predict(source=img, conf=self.drone_conf, verbose=False)[0]
        for box in res_d.boxes:
            b = box.xyxy[0].cpu().numpy().tolist()
            c = float(box.conf[0].cpu().numpy())
            raw.append({'box': b, 'class': 'drone', 'conf': c, 'source': 'drone_model'})
            
        res_c = self.coco_model.predict(source=img, conf=self.coco_conf, verbose=False)[0]
        for box in res_c.boxes:
            b = box.xyxy[0].cpu().numpy().tolist()
            c = float(box.conf[0].cpu().numpy())
            cls_name = res_c.names[int(box.cls[0].cpu().numpy())]
            raw.append({'box': b, 'class': cls_name, 'conf': c, 'source': 'coco'})
        return raw

    def arbitrate_cluster(self, cluster, variant, img_shape):
        drone_dets = [d for d in cluster if d['class'] == 'drone']
        coco_dets = [d for d in cluster if d['source'] == 'coco']
        
        if not drone_dets:
            return max(coco_dets, key=lambda x: x['conf'])
        if not coco_dets:
            return max(drone_dets, key=lambda x: x['conf'])
            
        d_best = max(drone_dets, key=lambda x: x['conf'])
        c_best = max(coco_dets, key=lambda x: x['conf'])
        
        cd_conf = d_best['conf']
        cc_conf = c_best['conf']
        cc_cls = c_best['class']
        
        # Ground classes: person, car, bus, etc.
        if cc_cls in ['person', 'bus', 'car', 'truck', 'bicycle', 'motorcycle']:
            if cc_conf >= 0.35:
                return c_best
            return d_best if cd_conf > cc_conf + 0.2 else c_best
            
        # Aerial conflicting classes: airplane and bird
        if cc_cls in ['airplane', 'bird']:
            box = c_best['box']
            w = box[2] - box[0]
            h = box[3] - box[1]
            area_ratio = (w * h) / (img_shape[0] * img_shape[1])
            
            if variant == 'baseline':
                if cc_cls == 'airplane':
                    return d_best if cd_conf >= 0.25 else c_best
                else: # bird
                    return d_best if cd_conf >= cc_conf else c_best
                    
            elif variant == 'variant1': # High-Confidence Margin & Bird Prior
                if cc_cls == 'airplane':
                    if cc_conf >= 0.80 or cc_conf > cd_conf + 0.20:
                        return c_best
                    return d_best
                else: # bird
                    if cc_conf >= 0.50 and cc_conf > cd_conf:
                        return c_best
                    return d_best
                    
            elif variant == 'variant2': # Physical Scale Prior + Margin
                if cc_cls == 'airplane':
                    if area_ratio > 0.25 and cc_conf >= 0.50:
                        return c_best # Airliner guard
                    if cc_conf >= 0.80 and cc_conf > cd_conf + 0.10:
                        return c_best
                    return d_best
                else: # bird
                    if cc_conf >= 0.50:
                        return c_best
                    return d_best if cd_conf > cc_conf else c_best
                    
            elif variant == 'variant3': # Strict Multi-Class Thresholding
                if cc_cls == 'airplane':
                    if area_ratio < 0.25 and cd_conf >= cc_conf - 0.10:
                        return d_best
                    return c_best
                else: # bird
                    if cd_conf > cc_conf + 0.15:
                        return d_best
                    return c_best
                    
        return d_best if cd_conf >= cc_conf else c_best

    def detect(self, img, variant='baseline', iou_thresh=0.25):
        raw = self.get_raw_detections(img)
        if not raw:
            return []
            
        indices = sorted(range(len(raw)), key=lambda k: raw[k]['conf'], reverse=True)
        merged = []
        used = [False] * len(raw)
        
        for i in indices:
            if used[i]:
                continue
            det_i = raw[i]
            cluster = [det_i]
            for j in indices:
                if i != j and not used[j]:
                    det_j = raw[j]
                    if compute_iou(det_i['box'], det_j['box']) >= iou_thresh:
                        cluster.append(det_j)
                        used[j] = True
            used[i] = True
            winner = self.arbitrate_cluster(cluster, variant, img.shape[:2])
            merged.append(winner)
        return merged

def benchmark_arbitration():
    print("\n=======================================================")
    print("STEP 3: ARBITRATION RULE BENCHMARK ACROSS VARIANTS")
    print("=======================================================\n")
    
    detector = MultiRuleDetector()
    variants = ['baseline', 'variant1', 'variant2', 'variant3']
    
    val_negs = sorted(glob.glob("dataset_negatives/val/images/*.jpg"))[:50]
    test_negs = sorted(glob.glob("negatives/*.png") + glob.glob("negatives/*.jpg"))
    drone_img_path = "drone_image.jpg"
    
    cap = cv2.VideoCapture("drone_video.mp4")
    total_vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_indices = np.linspace(0, total_vid_frames - 1, 50, dtype=int)
    vid_frames = []
    idx = 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if idx in sample_indices:
            vid_frames.append(f)
        idx += 1
    cap.release()
    
    summary_results = []
    
    for var in variants:
        print(f"--- Evaluating Arbitration: {var.upper()} ---")
        
        # 1. Held-out negatives
        ho_fa = 0
        for p in val_negs:
            im = cv2.imread(p)
            dets = detector.detect(im, variant=var)
            if any(d['class'] == 'drone' for d in dets):
                ho_fa += 1
                
        # 2. 10 Test images
        test_fa = 0
        test_details = []
        for p in test_negs:
            im = cv2.imread(p)
            dets = detector.detect(im, variant=var)
            d_boxes = [d for d in dets if d['class'] == 'drone']
            if len(d_boxes) > 0:
                test_fa += 1
                test_details.append(os.path.basename(p))
                
        # 3. drone_image.jpg
        drone_correct = False
        if os.path.exists(drone_img_path):
            im = cv2.imread(drone_img_path)
            dets = detector.detect(im, variant=var)
            drone_correct = any(d['class'] == 'drone' for d in dets)
            
        # 4. Video drone detections
        vid_drone_frames = 0
        vid_total_boxes = 0
        for f in vid_frames:
            dets = detector.detect(f, variant=var)
            d_boxes = [d for d in dets if d['class'] == 'drone']
            if len(d_boxes) > 0:
                vid_drone_frames += 1
                vid_total_boxes += len(d_boxes)
                
        summary_results.append({
            'Variant': var,
            'HeldOut_Neg_FA': f"{(ho_fa/len(val_negs))*100:.1f}% ({ho_fa}/{len(val_negs)})",
            'Test_10_FA': f"{(test_fa/len(test_negs))*100:.1f}% ({test_fa}/{len(test_negs)})",
            'False_Alarm_Test_Images': ", ".join(test_details) if test_details else "None",
            'drone_image_Detected': 'YES' if drone_correct else 'NO',
            'Video_Drone_Coverage': f"{(vid_drone_frames/len(vid_frames))*100:.1f}% ({vid_drone_frames}/{len(vid_frames)})",
            'Video_Avg_Boxes': f"{vid_total_boxes/len(vid_frames):.2f}"
        })
        
    df_summary = pd.DataFrame(summary_results)
    print("\n" + "="*95)
    print("ARBITRATION BENCHMARK EVALUATION RESULTS:")
    print("="*95)
    print(df_summary.to_string(index=False))
    print("="*95 + "\n")
    
    df_summary.to_csv("arbitration_benchmark_results.csv", index=False)
    print("Saved results to arbitration_benchmark_results.csv\n")
    return df_summary

if __name__ == "__main__":
    benchmark_arbitration()
