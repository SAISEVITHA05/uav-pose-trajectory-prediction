"""
track_multi.py
--------------
Multi-drone tracking on drone_video.mp4 using fine-tuned UAV detector + BoT-SORT
with camera-motion compensation (gmc_method: sparseOptFlow) and no ReID.

Outputs:
  - tracks_multi.csv: (frame, time, track_id, class, conf, x1, y1, x2, y2, cx, cy, w, h)
Reports:
  - Number of tracks
  - Length (duration) of each track
  - ID-switch candidates (track ending within 1.5 box-widths of a new track starting within 5 frames)
"""

import os
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
import sys
import time
import math
import csv
import cv2
import pandas as pd
from collections import defaultdict
from ultralytics import YOLO

def run_tracking(video_path="drone_video.mp4",
                 model_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
                 output_csv="tracks_multi.csv",
                 imgsz=960,
                 conf=0.25,
                 max_frames=None):
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video {video_path} not found.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model {model_path} not found.")
        
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    if max_frames:
        total_frames = min(total_frames, max_frames)
        
    print(f"\n=======================================================")
    print(f"RUNNING MULTI-DRONE BOT-SORT TRACKING (imgsz={imgsz}, conf={conf})")
    print(f"Video: {video_path} ({total_frames} frames to process)")
    print(f"Tracker: botsort.yaml (gmc_method=sparseOptFlow, with_reid=False)")
    print(f"=======================================================\n")
    
    model = YOLO(model_path)
    
    csv_rows = []
    # Columns: frame, time, track_id, class, conf, x1, y1, x2, y2, cx, cy, w, h
    
    # Track statistics
    track_history = defaultdict(list)
    # track_id -> list of dicts: {'frame': f, 'cx': cx, 'cy': cy, 'w': w, 'h': h, 'conf': conf}
    
    start_time = time.time()
    frame_idx = 0
    
    track_stream = model.track(
        source=video_path,
        tracker="botsort.yaml",
        imgsz=imgsz,
        conf=conf,
        device="cpu",
        stream=True,
        persist=True,
        verbose=False
    )
    
    for result in track_stream:
        frame_time = frame_idx / fps
        boxes = result.boxes
        
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                # Bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                w = x2 - x1
                h = y2 - y1
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                c = float(box.conf[0].cpu().numpy())
                
                # Track ID
                if box.id is not None:
                    track_id = int(box.id[0].cpu().numpy())
                else:
                    track_id = -1
                    
                cls_name = "drone"
                
                csv_rows.append([
                    frame_idx, round(frame_time, 4), track_id, cls_name,
                    round(c, 4), round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2),
                    round(cx, 2), round(cy, 2), round(w, 2), round(h, 2)
                ])
                
                if track_id != -1:
                    track_history[track_id].append({
                        'frame': frame_idx,
                        'time': frame_time,
                        'cx': cx,
                        'cy': cy,
                        'w': w,
                        'h': h,
                        'conf': c
                    })
                    
        frame_idx += 1
        if max_frames and frame_idx >= max_frames:
            break
            
    elapsed = time.time() - start_time
    fps_proc = frame_idx / elapsed if elapsed > 0 else 0
    
    # Save CSV
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time', 'track_id', 'class', 'conf', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy', 'w', 'h'])
        writer.writerows(csv_rows)
        
    print(f"Tracking complete: {frame_idx} frames processed in {elapsed:.1f}s ({fps_proc:.2f} FPS).")
    print(f"Saved {len(csv_rows)} detection records to {output_csv}.\n")
    
    # Track statistics
    print("="*65)
    print("TRACK STATISTICS SUMMARY:")
    print("="*65)
    print(f"Total distinct tracks identified: {len(track_history)}")
    
    track_summary = []
    for tid, pts in sorted(track_history.items(), key=lambda x: len(x[1]), reverse=True):
        start_f = pts[0]['frame']
        end_f = pts[-1]['frame']
        length = len(pts)
        avg_w = sum(p['w'] for p in pts) / length
        avg_h = sum(p['h'] for p in pts) / length
        avg_conf = sum(p['conf'] for p in pts) / length
        track_summary.append({
            'track_id': tid,
            'length_frames': length,
            'duration_sec': round(length / fps, 2),
            'start_frame': start_f,
            'end_frame': end_f,
            'avg_box_w': round(avg_w, 1),
            'avg_box_h': round(avg_h, 1),
            'avg_conf': round(avg_conf, 3)
        })
        print(f"  Track ID {tid:>2}: {length:>3} frames ({length/fps:4.2f}s) | Frames [{start_f:>3} - {end_f:>3}] | Avg Box: {avg_w:5.1f}x{avg_h:5.1f} px | Avg Conf: {avg_conf:.3f}")
        
    # ID-Switch Candidate Detection:
    # "a track that ends within ~1.5 box-widths of where a new track starts within 5 frames"
    print("\n" + "="*65)
    print("ID-SWITCH CANDIDATE ANALYSIS:")
    print("="*65)
    id_switch_candidates = []
    
    for t_a, pts_a in track_history.items():
        end_a = pts_a[-1]
        for t_b, pts_b in track_history.items():
            if t_a == t_b:
                continue
            start_b = pts_b[0]
            
            frame_gap = start_b['frame'] - end_a['frame']
            if 0 < frame_gap <= 5:
                dist = math.hypot(start_b['cx'] - end_a['cx'], start_b['cy'] - end_a['cy'])
                avg_width = (end_a['w'] + start_b['w']) / 2.0
                dist_thresh = 1.5 * avg_width
                
                if dist <= dist_thresh:
                    cand = {
                        'track_from': t_a,
                        'track_to': t_b,
                        'frame_gap': frame_gap,
                        'last_frame_a': end_a['frame'],
                        'first_frame_b': start_b['frame'],
                        'distance_px': round(dist, 1),
                        'threshold_px': round(dist_thresh, 1),
                        'ratio_to_width': round(dist / avg_width, 2)
                    }
                    id_switch_candidates.append(cand)
                    print(f"  Candidate: Track {t_a} -> Track {t_b}")
                    print(f"    Gap: {frame_gap} frames (Frame {end_a['frame']} to {start_b['frame']})")
                    print(f"    Distance: {dist:.1f} px (Threshold: 1.5x width = {dist_thresh:.1f} px, ratio = {dist/avg_width:.2f}w)")
                    
    if not id_switch_candidates:
        print("  No ID-switch candidates detected (no new track started within 1.5 box-widths and 5 frames of an ending track).")
        
    print("="*65 + "\n")
    return track_summary, id_switch_candidates

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    max_frames = 30 if smoke else None
    run_tracking(max_frames=max_frames)
