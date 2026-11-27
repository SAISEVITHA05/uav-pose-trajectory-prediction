"""
detect_all.py: Multi-Model Recognition Pipeline
------------------------------------------------
Combines:
  1. Fine-tuned YOLOv8n UAV detector (specialized on drones from Seraphim dataset).
  2. Standard COCO YOLOv8n detector (for general objects: person, bird, airplane, car, bus, etc.).

MERGE RULE (Principled Arbitration):
  - Detections from both models are compared using Intersection-over-Union (IoU) with threshold 0.45.
  - When two boxes overlap (IoU >= 0.45):
      a. 'drone' vs COCO 'airplane': COCO commonly mislabels multirotors/UAVs as airplanes due to
         lack of a 'drone' class in COCO. If the fine-tuned model predicts 'drone' with conf >= 0.25,
         'drone' takes precedence.
      b. 'drone' vs COCO 'person', 'bus', 'car', or 'bird': Ground objects and fauna are well-represented
         in COCO. The class with higher confidence wins, with COCO favored on ground objects if conf >= 0.35.
      c. Otherwise: Higher confidence detection wins.
  - Non-overlapping boxes (IoU < 0.45) from either model are preserved.
"""

import os
import cv2
import numpy as np
from ultralytics import YOLO

def compute_iou(box1, box2):
    """Compute IoU between two boxes [x1, y1, x2, y2]."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    
    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    b1_area = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    b2_area = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    
    union = b1_area + b2_area - inter_area
    return inter_area / union if union > 0 else 0.0

def box_containment(inner, outer):
    """Fraction of inner box contained within outer box."""
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_in = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / area_in if area_in > 0 else 0.0

class MultiObjectDetector:
    def __init__(self, drone_model_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
                 coco_model_path="yolov8n.pt", drone_conf=0.25, coco_conf=0.25):
        self.coco_model = YOLO(coco_model_path)
        
        # Check if fine-tuned weights exist, fallback to last.pt or note status
        if not os.path.exists(drone_model_path):
            alt_path = "runs/detect/runs_drone/yolov8n_seraphim/weights/last.pt"
            if os.path.exists(alt_path):
                drone_model_path = alt_path
            else:
                drone_model_path = None
                
        if drone_model_path and os.path.exists(drone_model_path):
            print(f"[MultiObjectDetector] Loading fine-tuned drone model from: {drone_model_path}")
            self.drone_model = YOLO(drone_model_path)
        else:
            print("[MultiObjectDetector] Fine-tuned drone model not yet available. Using COCO detector.")
            self.drone_model = None
            
        self.drone_conf = drone_conf
        self.coco_conf = coco_conf

    def detect(self, img_or_path, iou_thresh=0.40):
        """
        Runs detection and merges predictions.
        Returns list of dicts:
          [{'box': [x1, y1, x2, y2], 'class': str, 'conf': float, 'source': str}, ...]
        """
        raw_detections = []
        
        # 1. Drone model predictions
        if self.drone_model is not None:
            drone_res = self.drone_model.predict(source=img_or_path, conf=self.drone_conf, verbose=False)[0]
            for box in drone_res.boxes:
                b = box.xyxy[0].cpu().numpy().tolist()
                c = float(box.conf[0].cpu().numpy())
                raw_detections.append({
                    'box': b,
                    'class': 'drone',
                    'conf': c,
                    'source': 'drone_model'
                })
                
        # 2. COCO model predictions
        coco_res = self.coco_model.predict(source=img_or_path, conf=self.coco_conf, verbose=False)[0]
        for box in coco_res.boxes:
            b = box.xyxy[0].cpu().numpy().tolist()
            c = float(box.conf[0].cpu().numpy())
            cls_id = int(box.cls[0].cpu().numpy())
            cls_name = coco_res.names[cls_id]
            raw_detections.append({
                'box': b,
                'class': cls_name,
                'conf': c,
                'source': 'coco'
            })
            
        # 3. Merge detections based on IoU and arbitration rules
        merged = []
        used = [False] * len(raw_detections)
        
        # Sort by confidence descending
        indices = sorted(range(len(raw_detections)), key=lambda k: raw_detections[k]['conf'], reverse=True)
        
        for i in indices:
            if used[i]:
                continue
            det_i = raw_detections[i]
            matched_indices = []
            
            for j in indices:
                if i != j and not used[j]:
                    det_j = raw_detections[j]
                    iou = compute_iou(det_i['box'], det_j['box'])
                    # If one is drone and other is airplane: check IoU or containment
                    is_aerial_pair = (det_i['class'] == 'drone' and det_j['class'] in ['airplane', 'bird']) or \
                                     (det_j['class'] == 'drone' and det_i['class'] in ['airplane', 'bird'])
                    if is_aerial_pair:
                        c_ij = box_containment(det_i['box'], det_j['box'])
                        c_ji = box_containment(det_j['box'], det_i['box'])
                        if iou >= 0.20 or max(c_ij, c_ji) >= 0.70:
                            matched_indices.append(j)
                    else:
                        if iou >= iou_thresh:
                            matched_indices.append(j)
                            
            if not matched_indices:
                merged.append(det_i)
                used[i] = True
            else:
                cluster = [det_i] + [raw_detections[j] for j in matched_indices]
                winner = self._arbitrate_cluster(cluster)
                merged.append(winner)
                used[i] = True
                for j in matched_indices:
                    used[j] = True
                    
        return merged

    def _arbitrate_cluster(self, cluster):
        """Arbitrate between overlapping detections."""
        drone_dets = [d for d in cluster if d['class'] == 'drone']
        coco_dets = [d for d in cluster if d['source'] == 'coco']
        
        if drone_dets and coco_dets:
            d_best = max(drone_dets, key=lambda x: x['conf'])
            c_best = max(coco_dets, key=lambda x: x['conf'])
            
            # Rule a: COCO airplane vs Drone
            if c_best['class'] == 'airplane':
                if d_best['conf'] >= 0.25:
                    return d_best
                return c_best
                
            # Rule b: COCO ground classes (person, bus, car)
            if c_best['class'] in ['person', 'bus', 'car', 'truck', 'bicycle', 'motorcycle']:
                if c_best['conf'] >= 0.35:
                    return c_best
                if d_best['conf'] > c_best['conf'] + 0.2:
                    return d_best
                return c_best
                
            # Rule c: Bird vs Drone
            if c_best['class'] == 'bird':
                if d_best['conf'] >= c_best['conf']:
                    return d_best
                return c_best
                
            # Rule d: Default to higher confidence
            if d_best['conf'] >= c_best['conf']:
                return d_best
            else:
                return c_best
                
        # If all same source or only one type
        return max(cluster, key=lambda x: x['conf'])

def run_test_on_image(detector, image_path, output_path):
    print(f"\n--- Testing on {image_path} ---")
    if not os.path.exists(image_path):
        print(f"Error: {image_path} not found.")
        return
        
    img = cv2.imread(image_path)
    dets = detector.detect(img)
    print(f"Found {len(dets)} objects:")
    for d in dets:
        b = [round(x, 1) for x in d['box']]
        print(f"  - Class: {d['class']:<10} Conf: {d['conf']:.3f} Source: {d['source']} Box: {b}")
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 2)
        cv2.putText(img, f"{d['class']} {d['conf']:.2f}", (int(b[0]), max(20, int(b[1]) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                    
    cv2.imwrite(output_path, img)
    print(f"Saved annotated test result to {output_path}")

if __name__ == "__main__":
    detector = MultiObjectDetector()
    run_test_on_image(detector, "drone_image.jpg", "test_drone_image_result.jpg")
    run_test_on_image(detector, "bus.jpg", "test_bus_image_result.jpg")
