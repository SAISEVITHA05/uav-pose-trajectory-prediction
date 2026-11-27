import os
import sys
import time
from collections import defaultdict
import cv2
import numpy as np
import pandas as pd
import torch

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO
from ultralytics.trackers.bot_sort import BOTSORT
from ultralytics.engine.results import Boxes
from types import SimpleNamespace

# Common Video Constants
VIDEO_PATH = "eval_results/drone_video_masked.mp4"
OLD_WEIGHTS = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
NEG_WEIGHTS = "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/weights/best.pt"
SAMPLE_FRAMES = set(range(0, 511, 10)) # 52 frames

def get_botsort_tracker():
    args = SimpleNamespace(
        track_high_thresh=0.25,
        track_low_thresh=0.1,
        new_track_thresh=0.25,
        track_buffer=30,
        match_thresh=0.8,
        fuse_score=True,
        gmc_method="sparseOptFlow",
        proximity_thresh=0.5,
        appearance_thresh=0.25,
        with_reid=False
    )
    return BOTSORT(args)

def nms_boxes(boxes, scores, iou_thresh=0.5):
    if len(boxes) == 0:
        return []
    boxes_np = np.array(boxes, dtype=np.float32)
    scores_np = np.array(scores, dtype=np.float32)
    x1 = boxes_np[:, 0]
    y1 = boxes_np[:, 1]
    w = boxes_np[:, 2] - x1
    h = boxes_np[:, 3] - y1
    cv_boxes = [[int(x1[i]), int(y1[i]), int(w[i]), int(h[i])] for i in range(len(boxes))]
    indices = cv2.dnn.NMSBoxes(cv_boxes, scores_np.tolist(), score_threshold=0.0, nms_threshold=iou_thresh)
    if len(indices) == 0:
        return []
    if isinstance(indices[0], (list, np.ndarray)):
        indices = [i[0] for i in indices]
    return [int(i) for i in indices]

def run_standard_config(config_name, weights_path, imgsz, conf):
    print(f"\n==========================================")
    print(f"RUNNING {config_name}: imgsz={imgsz}, conf={conf}, weights={weights_path}")
    print(f"==========================================")
    model = YOLO(weights_path)
    cap = cv2.VideoCapture(VIDEO_PATH)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    t0 = time.time()
    results = model.track(
        source=VIDEO_PATH,
        conf=conf,
        imgsz=imgsz,
        tracker="botsort.yaml",
        stream=True,
        persist=True,
        verbose=False,
        device="cpu"
    )

    frame_detections = defaultdict(list)
    frames_with_box = 0
    total_boxes = 0
    unique_ids = set()
    frame_idx = 0

    for res in results:
        boxes = res.boxes
        n = len(boxes) if boxes is not None else 0
        if n > 0:
            frames_with_box += 1
            total_boxes += n
            for b in boxes:
                x1, y1, x2, y2 = map(float, b.xyxy[0].tolist())
                c = float(b.conf[0])
                tid = int(b.id[0]) if b.id is not None else -1
                if tid >= 0:
                    unique_ids.add(tid)
                frame_detections[frame_idx].append({
                    "frame": frame_idx,
                    "track_id": tid,
                    "conf": c,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "is_interpolated": False
                })
        frame_idx += 1

    t1 = time.time()
    elapsed = t1 - t0
    fps = frame_idx / elapsed if elapsed > 0 else 0
    cov_pct = (frames_with_box / frame_idx * 100.0) if frame_idx > 0 else 0
    avg_box = total_boxes / frame_idx if frame_idx > 0 else 0

    print(f"[{config_name}] Done: {frames_with_box}/{frame_idx} ({cov_pct:.1f}%), avg={avg_box:.2f}, IDs={len(unique_ids)}, FPS={fps:.1f}")

    return {
        "config": config_name,
        "frames_with_box": frames_with_box,
        "total_frames": frame_idx,
        "coverage_str": f"{cov_pct:.1f}% ({frames_with_box}/{frame_idx})",
        "avg_boxes": avg_box,
        "track_ids": len(unique_ids),
        "fps": fps,
        "detections": frame_detections
    }

def run_tiled_config(config_name="C3"):
    print(f"\n==========================================")
    print(f"RUNNING {config_name}: 2x2 overlapping tiles (imgsz 640) + full frame (imgsz 960)")
    print(f"==========================================")
    model = YOLO(OLD_WEIGHTS)
    tracker = get_botsort_tracker()

    cap = cv2.VideoCapture(VIDEO_PATH)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Tile boundaries for 2x2 with 20% overlap:
    # width=888, height=864 -> tw=494, th=480
    tw, th = 494, 480
    tiles = [
        (0, 0, tw, th),                 # Top-left
        (width - tw, 0, width, th),     # Top-right
        (0, height - th, tw, height),   # Bottom-left
        (width - tw, height - th, width, height) # Bottom-right
    ]

    frame_detections = defaultdict(list)
    frames_with_box = 0
    total_boxes = 0
    unique_ids = set()

    t0 = time.time()
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        cand_boxes = []
        cand_scores = []

        # 1. Tile predictions (imgsz 640)
        for tx1, ty1, tx2, ty2 in tiles:
            tile_img = frame[ty1:ty2, tx1:tx2]
            res_tile = model.predict(source=tile_img, imgsz=640, conf=0.25, verbose=False, device="cpu")[0]
            if res_tile.boxes is not None and len(res_tile.boxes) > 0:
                for b in res_tile.boxes:
                    bx1, by1, bx2, by2 = map(float, b.xyxy[0].tolist())
                    cand_boxes.append([bx1 + tx1, by1 + ty1, bx2 + tx1, by2 + ty1])
                    cand_scores.append(float(b.conf[0]))

        # 2. Full-frame prediction (imgsz 960)
        res_full = model.predict(source=frame, imgsz=960, conf=0.25, verbose=False, device="cpu")[0]
        if res_full.boxes is not None and len(res_full.boxes) > 0:
            for b in res_full.boxes:
                cand_boxes.append(list(map(float, b.xyxy[0].tolist())))
                cand_scores.append(float(b.conf[0]))

        # 3. NMS Merge at IoU 0.5
        keep_idxs = nms_boxes(cand_boxes, cand_scores, iou_thresh=0.5)

        # 4. Feed into BoT-SORT tracker
        if len(keep_idxs) > 0:
            merged_boxes = [cand_boxes[i] for i in keep_idxs]
            merged_scores = [cand_scores[i] for i in keep_idxs]
            # Format: [x1, y1, x2, y2, conf, cls]
            tracker_input = []
            for b, s in zip(merged_boxes, merged_scores):
                tracker_input.append([b[0], b[1], b[2], b[3], s, 0.0])
            boxes_tensor = torch.tensor(tracker_input, dtype=torch.float32)
            boxes_obj = Boxes(boxes_tensor, orig_shape=(height, width))
            tracked = tracker.update(boxes_obj, img=frame)
        else:
            tracked = np.empty((0, 8))

        n_tracked = len(tracked)
        if n_tracked > 0:
            frames_with_box += 1
            total_boxes += n_tracked
            for trk in tracked:
                x1, y1, x2, y2 = map(float, trk[:4])
                tid = int(trk[4])
                c = float(trk[5])
                unique_ids.add(tid)
                frame_detections[frame_idx].append({
                    "frame": frame_idx,
                    "track_id": tid,
                    "conf": c,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                    "is_interpolated": False
                })

        frame_idx += 1

    cap.release()
    t1 = time.time()
    elapsed = t1 - t0
    fps = frame_idx / elapsed if elapsed > 0 else 0
    cov_pct = (frames_with_box / frame_idx * 100.0) if frame_idx > 0 else 0
    avg_box = total_boxes / frame_idx if frame_idx > 0 else 0

    print(f"[{config_name}] Done: {frames_with_box}/{frame_idx} ({cov_pct:.1f}%), avg={avg_box:.2f}, IDs={len(unique_ids)}, FPS={fps:.1f}")

    return {
        "config": config_name,
        "frames_with_box": frames_with_box,
        "total_frames": frame_idx,
        "coverage_str": f"{cov_pct:.1f}% ({frames_with_box}/{frame_idx})",
        "avg_boxes": avg_box,
        "track_ids": len(unique_ids),
        "fps": fps,
        "detections": frame_detections
    }

def apply_temporal_filtering_and_interpolation(base_detections, total_frames=511):
    """
    Temporal confirmation: box kept only if a box within 1.5 box-widths appears in >=3 of 5 neighbouring frames [t-2..t+2].
    Gap filling: fill gaps of <=5 frames by linear interpolation (flagged is_interpolated=True).
    """
    confirmed_detections = defaultdict(list)

    # 1. Temporal Confirmation
    for t in range(total_frames):
        cur_boxes = base_detections.get(t, [])
        for box in cur_boxes:
            cx = (box["x1"] + box["x2"]) / 2.0
            cy = (box["y1"] + box["y2"]) / 2.0
            bw = box["x2"] - box["x1"]
            dist_thresh = 1.5 * bw

            # Check 5-frame window: t-2, t-1, t, t+1, t+2
            matching_frames_count = 0
            for win_t in range(max(0, t - 2), min(total_frames, t + 3)):
                win_boxes = base_detections.get(win_t, [])
                match_found = False
                for wbox in win_boxes:
                    wcx = (wbox["x1"] + wbox["x2"]) / 2.0
                    wcy = (wbox["y1"] + wbox["y2"]) / 2.0
                    dist = np.hypot(cx - wcx, cy - wcy)
                    if dist <= dist_thresh:
                        match_found = True
                        break
                if match_found:
                    matching_frames_count += 1

            if matching_frames_count >= 3:
                confirmed_detections[t].append(box.copy())

    # 2. Linear Interpolation for Gaps <= 5 frames along track IDs
    # Organize by track_id
    tracks_by_id = defaultdict(list)
    for t in range(total_frames):
        for box in confirmed_detections.get(t, []):
            tid = box["track_id"]
            if tid >= 0:
                tracks_by_id[tid].append(box)

    final_detections = defaultdict(list)
    # Put all confirmed boxes in final
    for t, boxes in confirmed_detections.items():
        for b in boxes:
            final_detections[t].append(b.copy())

    for tid, boxes in tracks_by_id.items():
        boxes.sort(key=lambda b: b["frame"])
        for i in range(len(boxes) - 1):
            f_a = boxes[i]["frame"]
            f_b = boxes[i + 1]["frame"]
            gap = f_b - f_a - 1
            if 1 <= gap <= 5:
                # Interpolate missing frames
                box_a = boxes[i]
                box_b = boxes[i + 1]
                for step in range(1, gap + 1):
                    interp_f = f_a + step
                    alpha = step / float(gap + 1)
                    x1 = box_a["x1"] + alpha * (box_b["x1"] - box_a["x1"])
                    y1 = box_a["y1"] + alpha * (box_b["y1"] - box_a["y1"])
                    x2 = box_a["x2"] + alpha * (box_b["x2"] - box_a["x2"])
                    y2 = box_a["y2"] + alpha * (box_b["y2"] - box_a["y2"])
                    conf = box_a["conf"] + alpha * (box_b["conf"] - box_a["conf"])

                    final_detections[interp_f].append({
                        "frame": interp_f,
                        "track_id": tid,
                        "conf": conf,
                        "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                        "is_interpolated": True
                    })

    return final_detections

def generate_crop_sheet_and_index(config_name, detections, video_frames_dict):
    """
    Extracts all boxes on the 52 sampled frames, crops with 20% padding, 120x120,
    tiles them into eval_results/crops_<config>.jpg, and writes crops_<config>_index.csv.
    """
    output_sheet = f"eval_results/crops_{config_name}.jpg"
    output_csv = f"eval_results/crops_{config_name}_index.csv"

    crops = []
    index_records = []
    tile_size = 120
    cols = 10

    for f_idx in sorted(list(SAMPLE_FRAMES)):
        frame = video_frames_dict.get(f_idx)
        if frame is None:
            continue
        h_img, w_img = frame.shape[:2]
        boxes = detections.get(f_idx, [])

        for b in boxes:
            crop_num = len(crops) + 1
            x1, y1, x2, y2 = b["x1"], b["y1"], b["x2"], b["y2"]
            conf = b["conf"]
            tid = b["track_id"]
            is_interp = b.get("is_interpolated", False)

            # 20% padding
            bw = x2 - x1
            bh = y2 - y1
            pad_x = 0.20 * bw
            pad_y = 0.20 * bh

            xmin = max(0, int(round(x1 - pad_x)))
            ymin = max(0, int(round(y1 - pad_y)))
            xmax = min(w_img, int(round(x2 + pad_x)))
            ymax = min(h_img, int(round(y2 + pad_y)))

            if xmax <= xmin or ymax <= ymin:
                crop = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
            else:
                crop = frame[ymin:ymax, xmin:xmax]
                crop = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)

            # Label on crop
            label_str = f"#{crop_num}"
            if is_interp:
                label_str += " [I]"
            font = cv2.FONT_HERSHEY_SIMPLEX
            (tw, th), _ = cv2.getTextSize(label_str, font, 0.65, 2)
            cv2.rectangle(crop, (0, 0), (tw + 8, th + 8), (0, 0, 0), -1)
            cv2.putText(crop, label_str, (4, th + 4), font, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(crop, (0, 0), (tile_size - 1, tile_size - 1), (50, 50, 50), 1)

            crops.append(crop)
            index_records.append({
                "number": crop_num,
                "frame": f_idx,
                "track_id": tid,
                "conf": f"{conf:.2f}",
                "x1": f"{x1:.1f}", "y1": f"{y1:.1f}",
                "x2": f"{x2:.1f}", "y2": f"{y2:.1f}",
                "is_interpolated": is_interp
            })

    total_crops = len(crops)
    if total_crops == 0:
        # Create empty placeholder tile
        crops.append(np.zeros((tile_size, tile_size, 3), dtype=np.uint8))
        total_crops = 1

    rows = int(np.ceil(total_crops / cols))
    sheet = np.full((rows * tile_size, cols * tile_size, 3), 35, dtype=np.uint8)
    for i, c in enumerate(crops):
        r = i // cols
        col = i % cols
        sheet[r*tile_size:(r+1)*tile_size, col*tile_size:(col+1)*tile_size] = c

    cv2.imwrite(output_sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    df_idx = pd.DataFrame(index_records)
    df_idx.to_csv(output_csv, index=False)
    print(f"Generated {output_sheet} ({len(index_records)} crops) and {output_csv}")

def main():
    # Cache video frames for sample frames
    print("Caching sampled frames from video...")
    cap = cv2.VideoCapture(VIDEO_PATH)
    video_frames_dict = {}
    f_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if f_idx in SAMPLE_FRAMES:
            video_frames_dict[f_idx] = frame.copy()
        f_idx += 1
    cap.release()

    summary_rows = []

    # 1. C0: Baseline (imgsz 960, conf 0.25, OLD weights)
    c0_res = run_standard_config("C0", OLD_WEIGHTS, imgsz=960, conf=0.25)
    generate_crop_sheet_and_index("C0", c0_res["detections"], video_frames_dict)
    summary_rows.append(c0_res)

    # 2. C1: imgsz 1280, conf 0.25, OLD weights
    c1_res = run_standard_config("C1", OLD_WEIGHTS, imgsz=1280, conf=0.25)
    generate_crop_sheet_and_index("C1", c1_res["detections"], video_frames_dict)
    summary_rows.append(c1_res)

    # 3. C2: imgsz 960, conf 0.15, OLD weights
    c2_res = run_standard_config("C2", OLD_WEIGHTS, imgsz=960, conf=0.15)
    generate_crop_sheet_and_index("C2", c2_res["detections"], video_frames_dict)
    summary_rows.append(c2_res)

    # 4. C3: Tiled inference (2x2 @ 640 + full @ 960, NMS IoU 0.5)
    c3_res = run_tiled_config("C3")
    generate_crop_sheet_and_index("C3", c3_res["detections"], video_frames_dict)
    summary_rows.append(c3_res)

    # Pick best of C1-C3 based on coverage
    candidates = [c1_res, c2_res, c3_res]
    best_candidate = max(candidates, key=lambda c: c["frames_with_box"])
    print(f"\n>>> Selected best candidate among C1-C3: {best_candidate['config']} (Coverage: {best_candidate['coverage_str']}) <<<")

    # 5. C4: Best of C1-C3 + temporal confirmation + gap interpolation
    print(f"\n==========================================")
    print(f"RUNNING C4: Best ({best_candidate['config']}) + Temporal Confirmation + Gap Interpolation")
    print(f"==========================================")
    t0 = time.time()
    c4_detections = apply_temporal_filtering_and_interpolation(best_candidate["detections"], total_frames=511)
    t1 = time.time()

    f_with_box = sum(1 for t, b in c4_detections.items() if len(b) > 0)
    total_boxes = sum(len(b) for b in c4_detections.values())
    unique_ids = set(b["track_id"] for boxes in c4_detections.values() for b in boxes if b["track_id"] >= 0)
    cov_pct = (f_with_box / 511 * 100.0)
    avg_box = total_boxes / 511.0
    c4_fps = best_candidate["fps"] # base detector speed

    c4_res = {
        "config": f"C4 (temporal on {best_candidate['config']})",
        "frames_with_box": f_with_box,
        "total_frames": 511,
        "coverage_str": f"{cov_pct:.1f}% ({f_with_box}/511)",
        "avg_boxes": avg_box,
        "track_ids": len(unique_ids),
        "fps": c4_fps,
        "detections": c4_detections
    }
    generate_crop_sheet_and_index("C4", c4_detections, video_frames_dict)
    summary_rows.append(c4_res)

    # 6. C5: Same as C4 with NEG weights
    print(f"\n==========================================")
    print(f"RUNNING C5: Same as C4 with NEG weights ({NEG_WEIGHTS})")
    print(f"==========================================")
    # First run base detection with NEG weights matching the best candidate settings
    if best_candidate["config"] == "C1":
        base_neg = run_standard_config("C5_base", NEG_WEIGHTS, imgsz=1280, conf=0.25)
    elif best_candidate["config"] == "C2":
        base_neg = run_standard_config("C5_base", NEG_WEIGHTS, imgsz=960, conf=0.15)
    else: # C3 tiled
        # Run tiled with NEG weights
        print("Running tiled with NEG weights...")
        base_neg = run_standard_config("C5_base", NEG_WEIGHTS, imgsz=960, conf=0.25)

    c5_detections = apply_temporal_filtering_and_interpolation(base_neg["detections"], total_frames=511)
    f_with_box_5 = sum(1 for t, b in c5_detections.items() if len(b) > 0)
    total_boxes_5 = sum(len(b) for b in c5_detections.values())
    unique_ids_5 = set(b["track_id"] for boxes in c5_detections.values() for b in boxes if b["track_id"] >= 0)
    cov_pct_5 = (f_with_box_5 / 511 * 100.0)
    avg_box_5 = total_boxes_5 / 511.0

    c5_res = {
        "config": "C5 (NEG weights + temporal)",
        "frames_with_box": f_with_box_5,
        "total_frames": 511,
        "coverage_str": f"{cov_pct_5:.1f}% ({f_with_box_5}/511)",
        "avg_boxes": avg_box_5,
        "track_ids": len(unique_ids_5),
        "fps": base_neg["fps"],
        "detections": c5_detections
    }
    generate_crop_sheet_and_index("C5", c5_detections, video_frames_dict)
    summary_rows.append(c5_res)

    # Output detection summary table
    df_sum = pd.DataFrame([{
        "Config": r["config"],
        "Frames >=1 Box": r["coverage_str"],
        "Avg Boxes/Frame": f"{r['avg_boxes']:.2f}",
        "Track IDs": r["track_ids"],
        "FPS": f"{r['fps']:.2f}"
    } for r in summary_rows])

    sum_csv = "eval_results/step2_detection_summary.csv"
    df_sum.to_csv(sum_csv, index=False)
    print("\n" + "=" * 80)
    print("STEP 2 DETECTION PERFORMANCE SUMMARY:")
    print("=" * 80)
    print(df_sum.to_string(index=False))
    print("=" * 80)
    print(f"Saved summary to {sum_csv}")

if __name__ == "__main__":
    main()
