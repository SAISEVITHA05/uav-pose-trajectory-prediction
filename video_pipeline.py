"""
video_pipeline.py: Video Detection & Tracking Pipeline
-------------------------------------------------------
Processes drone_video.mp4 using fine-tuned YOLOv8n UAV detector + ByteTrack.
Outputs:
  1. tracks.csv: (frame, time, track_id, class, conf, x1, y1, x2, y2, cx, cy)
  2. annotated_output.mp4: Video with bounding boxes, labels, confidences, and motion trails.
  3. manual_check/: 50 sampled annotated frames + verification_template.csv
  4. Proxy metrics: frames processed, % detection frames, track count, avg length, CPU FPS.
"""

import os
import sys
import time
import random
import csv
import cv2
import numpy as np
from collections import defaultdict
from ultralytics import YOLO

def run_pipeline(video_path="drone_video.mp4",
                 model_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
                 output_video="annotated_output.mp4",
                 output_csv="tracks.csv",
                 manual_check_dir="manual_check",
                 num_manual_samples=50,
                 conf_thresh=0.25):
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")
        
    if not os.path.exists(model_path):
        alt_path = "yolov8n.pt"
        print(f"Warning: {model_path} not found. Falling back to {alt_path}.")
        model_path = alt_path

    print(f"[Video Pipeline] Loading model: {model_path}")
    model = YOLO(model_path)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    
    print(f"[Video Pipeline] Source video: {width}x{height} @ {fps:.2f} FPS ({total_frames} total frames)")
    
    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Data tracking
    csv_rows = []
    # Columns: frame, time, track_id, class, conf, x1, y1, x2, y2, cx, cy
    
    trails = defaultdict(list)  # track_id -> list of (cx, cy)
    frames_with_detection = 0
    track_lengths = defaultdict(int)
    
    # Select random frame indices to export for manual check
    random.seed(42)
    sample_indices = set(random.sample(range(total_frames), min(num_manual_samples, total_frames)))
    os.makedirs(manual_check_dir, exist_ok=True)
    
    start_time = time.time()
    frame_idx = 0
    
    # Run tracking using ByteTrack
    print("[Video Pipeline] Running ByteTrack tracker...")
    track_stream = model.track(
        source=video_path,
        tracker="bytetrack.yaml",
        stream=True,
        persist=True,
        conf=conf_thresh,
        verbose=False
    )
    
    annotated_frames_for_manual = {}
    
    for result in track_stream:
        frame_time = frame_idx / fps
        orig_img = result.orig_img.copy()
        boxes = result.boxes
        
        has_detection = False
        
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                # Bounding box
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
                cx = (x1 + x2) / 2.0
                cy = (y1 + y2) / 2.0
                conf = float(box.conf[0].cpu().numpy())
                
                # Class name
                cls_id = int(box.cls[0].cpu().numpy())
                cls_name = model.names.get(cls_id, 'drone')
                if 'seraphim' in model_path.lower():
                    cls_name = 'drone'
                    
                # Track ID
                if box.id is not None:
                    track_id = int(box.id[0].cpu().numpy())
                else:
                    track_id = -1
                    
                has_detection = True
                if track_id != -1:
                    track_lengths[track_id] += 1
                    trails[track_id].append((int(cx), int(cy)))
                    if len(trails[track_id]) > 60:
                        trails[track_id].pop(0)
                        
                csv_rows.append([
                    frame_idx, round(frame_time, 4), track_id, cls_name,
                    round(conf, 4), round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2),
                    round(cx, 2), round(cy, 2)
                ])
                
                # Draw on frame
                color = (0, 255, 0) if track_id != -1 else (0, 165, 255)
                cv2.rectangle(orig_img, (int(x1), int(y1)), (int(x2), int(y2)), color, 3)
                
                label = f"ID {track_id} {cls_name} {conf:.2f}" if track_id != -1 else f"{cls_name} {conf:.2f}"
                cv2.putText(orig_img, label, (int(x1), max(30, int(y1) - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2)
                            
        if has_detection:
            frames_with_detection += 1
            
        # Draw motion trails
        for tid, points in trails.items():
            for p_idx in range(1, len(points)):
                cv2.line(orig_img, points[p_idx - 1], points[p_idx], (0, 255, 255), 2)
                
        # Draw telemetry info
        cv2.putText(orig_img, f"Frame: {frame_idx}/{total_frames} | Time: {frame_time:.2f}s",
                    (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
                    
        out_writer.write(orig_img)
        
        # Save sample frame for manual inspection if selected
        if frame_idx in sample_indices:
            sample_filename = f"frame_{frame_idx:04d}.jpg"
            sample_filepath = os.path.join(manual_check_dir, sample_filename)
            cv2.imwrite(sample_filepath, orig_img)
            annotated_frames_for_manual[frame_idx] = sample_filename
            
        frame_idx += 1

    out_writer.release()
    total_time = time.time() - start_time
    cpu_fps = frame_idx / total_time if total_time > 0 else 0.0
    
    # Write tracks.csv
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'time', 'track_id', 'class', 'conf', 'x1', 'y1', 'x2', 'y2', 'cx', 'cy'])
        writer.writerows(csv_rows)
        
    print(f"[Video Pipeline] Saved tracks to {output_csv} ({len(csv_rows)} detection entries).")
    print(f"[Video Pipeline] Saved annotated video to {output_video}.")

    # Generate manual check template CSV
    template_path = os.path.join(manual_check_dir, "verification_template.csv")
    with open(template_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['frame', 'image_file', 'track_id', 'class', 'conf', 'is_correct(1/0)', 'notes'])
        # Find detection info for sampled frames
        frame_to_dets = defaultdict(list)
        for r in csv_rows:
            f_id = r[0]
            if f_id in sample_indices:
                frame_to_dets[f_id].append(r)
                
        for s_f in sorted(list(sample_indices)):
            img_file = annotated_frames_for_manual.get(s_f, f"frame_{s_f:04d}.jpg")
            dets = frame_to_dets.get(s_f, [])
            if dets:
                for d in dets:
                    writer.writerow([s_f, img_file, d[2], d[3], d[4], "", ""])
            else:
                writer.writerow([s_f, img_file, "None", "No detection", "", "", ""])
                
    print(f"[Video Pipeline] Saved {len(annotated_frames_for_manual)} manual verification frames and template to {template_path}")

    # Compute PROXY metrics
    pct_detected = (frames_with_detection / frame_idx * 100.0) if frame_idx > 0 else 0.0
    distinct_tracks = len(track_lengths)
    avg_track_len = (sum(track_lengths.values()) / distinct_tracks) if distinct_tracks > 0 else 0.0
    
    print("\n" + "="*55)
    print("VIDEO PROCESSING PROXY METRICS (NOT TRUE ACCURACY):")
    print(f"  Frames processed:          {frame_idx} / {total_frames}")
    print(f"  Frames with detection:     {frames_with_detection} ({pct_detected:.1f}%) [PROXY]")
    print(f"  Distinct tracks identified: {distinct_tracks} [PROXY]")
    print(f"  Average track length:      {avg_track_len:.1f} frames [PROXY]")
    print(f"  Processing speed:          {cpu_fps:.2f} FPS (CPU)")
    print("="*55 + "\n")
    
    return {
        'frames_processed': frame_idx,
        'frames_with_detection': frames_with_detection,
        'pct_detected': pct_detected,
        'distinct_tracks': distinct_tracks,
        'avg_track_len': avg_track_len,
        'cpu_fps': cpu_fps
    }

if __name__ == "__main__":
    run_pipeline()
