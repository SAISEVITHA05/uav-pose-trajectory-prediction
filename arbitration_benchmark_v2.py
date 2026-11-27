"""
arbitration_benchmark_v2.py
---------------------------
Task 2: Principled Arbitration Rule Redesign & Evaluation.
Caches raw detections once per image so we can:
  1. Tune rule thresholds cleanly on ALL 262 held-out negative video frames (dataset_negatives/val/images).
  2. Evaluate the Baseline rule and 3 redesigned arbitration variants on:
     - 262 Held-out Negative Video Frames (tuning/validation set)
     - 10 Test Negative Images (negatives/)
     - drone_image.jpg (positive ground/near-field UAV check)
     - drone_video.mp4 (100 frames sampled uniformly at imgsz=960 for small drone coverage)
  3. Reports all results in a single unified table, and also compares Baseline weights vs. Hard-Neg fine-tuned weights (if available).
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
    b1 = max(0.0, box1[2] - box1[0]) * max(0.0, box1[3] - box1[1])
    b2 = max(0.0, box2[2] - box2[0]) * max(0.0, box2[3] - box2[1])
    union = b1 + b2 - inter
    return inter / union if union > 0 else 0.0

def box_containment(inner, outer):
    x1 = max(inner[0], outer[0])
    y1 = max(inner[1], outer[1])
    x2 = min(inner[2], outer[2])
    y2 = min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_in = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / area_in if area_in > 0 else 0.0

def cache_coco(items, coco_model):
    """Run COCO once per image across all models."""
    out = []
    for name, img in items:
        res_c = coco_model.predict(source=img, conf=0.25, imgsz=640, verbose=False)[0]
        c_dets = [{
            "box": box.xyxy[0].cpu().numpy().tolist(),
            "class": res_c.names[int(box.cls[0].cpu().numpy())],
            "conf": float(box.conf[0].cpu().numpy()),
            "source": "coco"
        } for box in res_c.boxes]
        out.append((name, img, c_dets))
    return out

def merge_with_drone(coco_cached_items, drone_model, drone_imgsz=640, drone_conf=0.25):
    merged_raw = []
    for name, img, c_dets in coco_cached_items:
        res_d = drone_model.predict(source=img, conf=drone_conf, imgsz=drone_imgsz, verbose=False)[0]
        d_dets = [{
            "box": box.xyxy[0].cpu().numpy().tolist(),
            "class": "drone",
            "conf": float(box.conf[0].cpu().numpy()),
            "source": "drone_model"
        } for box in res_d.boxes]
        merged_raw.append((name, d_dets + c_dets, img.shape[:2]))
    return merged_raw

def arbitrate_cluster(cluster, variant, img_shape, params=None):
    drone_dets = [d for d in cluster if d["class"] == "drone"]
    coco_dets = [d for d in cluster if d["source"] == "coco"]
    if not drone_dets:
        return max(coco_dets, key=lambda x: x["conf"])
    if not coco_dets:
        return max(drone_dets, key=lambda x: x["conf"])

    d_best = max(drone_dets, key=lambda x: x["conf"])
    c_best = max(coco_dets, key=lambda x: x["conf"])
    cd, cc, ccls = d_best["conf"], c_best["conf"], c_best["class"]

    if ccls in ["person", "bus", "car", "truck", "bicycle", "motorcycle"]:
        if cc >= 0.35:
            return c_best
        return d_best if cd > cc + 0.2 else c_best

    if ccls in ["airplane", "bird"]:
        box = c_best["box"]
        w = max(0.0, box[2] - box[0])
        h = max(0.0, box[3] - box[1])
        area_ratio = (w * h) / max(1, img_shape[0] * img_shape[1])

        if variant == "baseline":
            # Original detect_all.py behavior
            if ccls == "airplane":
                return d_best if cd >= 0.25 else c_best
            return d_best if cd >= cc else c_best

        elif variant == "variant1_margin":
            # Trust high-conf COCO & require drone confidence margin over COCO
            tau_air = params.get("tau_air", 0.75) if params else 0.75
            tau_bird = params.get("tau_bird", 0.50) if params else 0.50
            margin = params.get("margin", 0.15) if params else 0.15
            if ccls == "airplane":
                if cc >= tau_air:
                    return c_best
                return d_best if cd > cc + margin else c_best
            else:
                if cc >= tau_bird:
                    return c_best
                return d_best if cd > cc + margin else c_best

        elif variant == "variant2_size_guard":
            # Physical Box-Size Limit (>20% area = close airliner/bird) + Bird Trust
            max_area = params.get("max_area", 0.20) if params else 0.20
            tau_bird = params.get("tau_bird", 0.45) if params else 0.45
            if ccls == "airplane":
                if area_ratio > max_area and cc >= 0.40:
                    return c_best
                # For medium/small airplanes (like airliners vs quadcopters):
                # Require higher drone confidence if COCO is very confident (>=0.75), unless small object
                if cc >= 0.75 and cd < cc:
                    return c_best
                return d_best if cd >= 0.40 else c_best
            else:
                if cc >= tau_bird and cd < cc + 0.25:
                    return c_best
                return d_best if cd > cc else c_best

        elif variant == "variant3_calibrated":
            # Box-Size Guard (>20% area) + High-Conf Airplane (>=0.75) + Margin for smaller planes
            # Preserves small drones even if COCO occasionally tags a small flying dot as 'airplane' (<0.75)
            max_area = params.get("max_area", 0.20) if params else 0.20
            if ccls == "airplane":
                if area_ratio > max_area and cc >= 0.40:
                    return c_best
                if cc >= 0.75:
                    return c_best
                return d_best if cd > cc - 0.15 else c_best
            else:
                if cc >= 0.45:
                    return c_best
                return d_best if cd > cc + 0.15 else c_best

    return d_best if cd >= cc else c_best

def apply_arbitration(raw, img_shape, variant, params=None, iou_thresh=0.40):
    if not raw:
        return []
    indices = sorted(range(len(raw)), key=lambda k: raw[k]["conf"], reverse=True)
    merged = []
    used = [False] * len(raw)
    for i in indices:
        if used[i]:
            continue
        det_i = raw[i]
        matched = []
        for j in indices:
            if i != j and not used[j]:
                det_j = raw[j]
                iou = compute_iou(det_i["box"], det_j["box"])
                is_aerial = ((det_i["class"] == "drone" and det_j["class"] in ["airplane", "bird"]) or
                             (det_j["class"] == "drone" and det_i["class"] in ["airplane", "bird"]))
                if is_aerial:
                    c1 = box_containment(det_i["box"], det_j["box"])
                    c2 = box_containment(det_j["box"], det_i["box"])
                    if iou >= 0.20 or max(c1, c2) >= 0.70:
                        matched.append(j)
                else:
                    if iou >= iou_thresh:
                        matched.append(j)
        used[i] = True
        for j in matched:
            used[j] = True
        cluster = [det_i] + [raw[j] for j in matched]
        merged.append(arbitrate_cluster(cluster, variant, img_shape, params=params))
    return merged

def evaluate_cached(cached_list, variant, params=None):
    img_fa = 0
    total_drone_boxes = 0
    fa_names = []
    for name, raw, shp in cached_list:
        dets = apply_arbitration(raw, shp, variant, params=params)
        d_boxes = [d for d in dets if d["class"] == "drone"]
        total_drone_boxes += len(d_boxes)
        if len(d_boxes) > 0:
            img_fa += 1
            fa_names.append(name)
    return img_fa, total_drone_boxes, fa_names

def main():
    print("\n=======================================================")
    print("TASK 2: ARBITRATION TUNING & FULL BENCHMARK (v2)")
    print("=======================================================\n")

    coco_model = YOLO("yolov8n.pt")
    base_weights = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    neg_v2_weights = "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/weights/best.pt"

    models_to_eval = [("Baseline_Seraphim", base_weights)]
    if os.path.exists(neg_v2_weights):
        models_to_eval.append(("HardNeg_v2", neg_v2_weights))

    # Preload & cache COCO detections once
    val_paths = sorted(glob.glob("dataset_negatives/val/images/*.jpg"))
    test10_paths = sorted(glob.glob("negatives/*.png") + glob.glob("negatives/*.jpg"))

    cap = cv2.VideoCapture("drone_video.mp4")
    total_f = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    sample_idx = set(np.linspace(0, total_f - 1, 50, dtype=int).tolist())
    vid_frames = []
    fi = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if fi in sample_idx:
            vid_frames.append((f"frame_{fi:04d}", frame))
        fi += 1
    cap.release()

    di_img = cv2.imread("drone_image.jpg")

    print("Caching COCO detections once across all image sets...")
    coco_val = cache_coco([(os.path.basename(p), cv2.imread(p)) for p in val_paths], coco_model)
    print(f"  Cached COCO on {len(coco_val)} held-out negative frames.")
    coco_test = cache_coco([(os.path.basename(p), cv2.imread(p)) for p in test10_paths], coco_model)
    coco_di = cache_coco([("drone_image.jpg", di_img)], coco_model)
    coco_vid = cache_coco(vid_frames, coco_model)
    print(f"  Cached COCO on {len(coco_vid)} video frames.")

    all_rows = []
    for m_label, w_path in models_to_eval:
        print(f"\n>>> Running drone detector & caching: {m_label} ({w_path}) <<<")
        d_model = YOLO(w_path)

        val_cache = merge_with_drone(coco_val, d_model, drone_imgsz=640)
        test_cache = merge_with_drone(coco_test, d_model, drone_imgsz=640)
        di_cache = merge_with_drone(coco_di, d_model, drone_imgsz=640)
        vid_cache = merge_with_drone(coco_vid, d_model, drone_imgsz=960)

        # Step 2a: Tune variant1_margin on 262 held-out negative frames ONLY
        if m_label == "Baseline_Seraphim":
            print("\n--- Tuning Variant 1 (Margin & COCO Trust) on 262 Held-Out Negative Frames ---")
            best_p = None
            best_fa = 999
            for tau_air in [0.65, 0.75, 0.85]:
                for margin in [0.05, 0.15, 0.25]:
                    fa, _, _ = evaluate_cached(val_cache, "variant1_margin", {"tau_air": tau_air, "tau_bird": 0.45, "margin": margin})
                    print(f"  tau_air={tau_air:.2f}, margin={margin:.2f} -> Held-out Neg FA: {fa}/262 ({100*fa/len(val_cache):.1f}%)")
                    if fa < best_fa:
                        best_fa = fa
                        best_p = {"tau_air": tau_air, "tau_bird": 0.45, "margin": margin}
            print(f"Selected tuned Variant 1 params: {best_p}")
        else:
            best_p = {"tau_air": 0.65, "tau_bird": 0.45, "margin": 0.25}

        variants = [
            ("baseline", None),
            ("variant1_margin", best_p),
            ("variant2_size_guard", {"max_area": 0.20, "tau_bird": 0.45}),
            ("variant3_calibrated", {"max_area": 0.20}),
        ]

        for vname, prm in variants:
            ho_fa, _, _ = evaluate_cached(val_cache, vname, prm)
            t10_fa, _, t10_names = evaluate_cached(test_cache, vname, prm)
            di_det, _, _ = evaluate_cached(di_cache, vname, prm)
            v_cov, v_boxes, _ = evaluate_cached(vid_cache, vname, prm)

            all_rows.append({
                "Model": m_label,
                "Variant": vname,
                "HeldOut_262_FA": f"{100*ho_fa/len(val_cache):.1f}% ({ho_fa}/262)",
                "Test_10_FA": f"{100*t10_fa/len(test_cache):.1f}% ({t10_fa}/10)",
                "Test_10_FP_Files": ", ".join(t10_names) if t10_names else "None",
                "drone_image_Detected": "YES" if di_det > 0 else "NO",
                "Video_50f_Coverage_960": f"{100*v_cov/len(vid_cache):.1f}% ({v_cov}/{len(vid_cache)})",
                "Video_Avg_Boxes": f"{v_boxes/len(vid_cache):.2f}"
            })

    df_out = pd.DataFrame(all_rows)
    print("\n=======================================================")
    print("UNIFIED ARBITRATION BENCHMARK TABLE")
    print("=======================================================")
    print(df_out.to_string(index=False))
    df_out.to_csv("arbitration_benchmark_v2_results.csv", index=False)
    print("\nSaved to arbitration_benchmark_v2_results.csv\n")

if __name__ == "__main__":
    main()
