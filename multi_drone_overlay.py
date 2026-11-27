"""
multi_drone_overlay.py
-----------------------
Renders multi_drone_overlay.mp4:
  - Each track rendered in a distinct color
  - Displays track ID, class, confidence, and box dimensions
  - Past motion trails
  - Heading arrows (direction of current motion)
  - Predicted 10-step future trajectory
Also exports 60 random frames to manual_check_multi/ with verification_template.csv.
"""

import os
import math
import random
import csv
import cv2
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy.signal import savgol_filter

def get_distinct_colors(num_colors=200):
    np.random.seed(42)
    colors = {}
    palette = [
        (0, 255, 0),    # Neon Green
        (255, 255, 0),  # Cyan
        (0, 165, 255),  # Orange
        (255, 0, 255),  # Magenta
        (0, 255, 255),  # Yellow
        (255, 128, 0),  # Blue-ish
        (128, 0, 255),  # Purple
        (0, 215, 255),  # Gold
        (50, 205, 50),  # Lime
        (238, 130, 238) # Violet
    ]
    for i in range(num_colors):
        if i < len(palette):
            colors[i] = palette[i]
        else:
            colors[i] = (int(np.random.randint(50, 255)),
                         int(np.random.randint(50, 255)),
                         int(np.random.randint(50, 255)))
    return colors

def render_overlay(video_path="drone_video.mp4",
                   tracks_csv="tracks_stabilized.csv",
                   output_video="multi_drone_overlay.mp4",
                   manual_check_dir="manual_check_multi",
                   num_manual_samples=60,
                   pred_steps=10):
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"{video_path} not found.")
    if not os.path.exists(tracks_csv):
        raise FileNotFoundError(f"{tracks_csv} not found.")
        
    df = pd.read_csv(tracks_csv)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n=======================================================")
    print(f"RENDERING MULTI-DRONE OVERLAY VIDEO")
    print(f"Video: {video_path} ({width}x{height}, {total_frames} frames)")
    print(f"Output Video: {output_video}")
    print(f"Manual Check Dir: {manual_check_dir} ({num_manual_samples} samples)")
    print(f"=======================================================\n")
    
    # Pre-index tracks by frame
    tracks_by_frame = defaultdict(list)
    for idx, row in df.iterrows():
        tracks_by_frame[int(row['frame'])].append(row.to_dict())
        
    # Setup Video Writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_writer = cv2.VideoWriter(output_video, fourcc, fps, (width, height))
    
    # Motion trails per track (in screen pixels)
    trails = defaultdict(list)
    colors = get_distinct_colors(max(df['track_id'].max() + 10, 250))
    
    # Random sampling for manual verification
    random.seed(42)
    sample_indices = set(random.sample(range(total_frames), min(num_manual_samples, total_frames)))
    os.makedirs(manual_check_dir, exist_ok=True)
    
    manual_rows = []
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        cur_tracks = tracks_by_frame.get(frame_idx, [])
        
        for det in cur_tracks:
            tid = int(det['track_id'])
            x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
            cx, cy = int(det['cx']), int(det['cy'])
            w, h = det['w'], det['h']
            conf = det['conf']
            
            color = colors.get(tid, (0, 255, 0))
            
            # 1. Bounding box
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)
            
            # Label
            label = f"ID {tid} drone {conf:.2f} [{w:.0f}x{h:.0f}]"
            cv2.putText(frame, label, (x1, max(30, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
                        
            # 2. Motion Trail
            trails[tid].append((cx, cy))
            if len(trails[tid]) > 45:
                trails[tid].pop(0)
                
            pts = trails[tid]
            for p in range(1, len(pts)):
                cv2.line(frame, pts[p - 1], pts[p], color, 2)
                
            # 3. Heading arrow
            if len(pts) >= 4:
                p_old = pts[-4]
                dx, dy = cx - p_old[0], cy - p_old[1]
                mag = math.hypot(dx, dy)
                if mag > 3:
                    # Arrow endpoint
                    arrow_len = 35
                    ax = int(cx + (dx / mag) * arrow_len)
                    ay = int(cy + (dy / mag) * arrow_len)
                    cv2.arrowedLine(frame, (cx, cy), (ax, ay), (0, 0, 255), 3, tipLength=0.35)
                    
            # 4. Predicted 10-step trajectory (Constant Velocity in screen space)
            if len(pts) >= 3:
                vx = cx - pts[-3][0]
                vy = cy - pts[-3][1]
                pred_pts = []
                for k in range(1, pred_steps + 1):
                    px = int(cx + (vx / 2.0) * k)
                    py = int(cy + (vy / 2.0) * k)
                    pred_pts.append((px, py))
                    
                for k in range(len(pred_pts) - 1):
                    cv2.line(frame, pred_pts[k], pred_pts[k + 1], (255, 255, 255), 2)
                    cv2.circle(frame, pred_pts[k + 1], 4, (0, 255, 255), -1)
                    
            # Log for manual check template if selected
            if frame_idx in sample_indices:
                manual_rows.append({
                    'frame': frame_idx,
                    'track_id': tid,
                    'box_is_a_drone (1/0)': '',
                    'id_is_same_drone_as_before (1/0)': '',
                    'notes': f"conf={conf:.2f}, size={w:.0f}x{h:.0f}"
                })
                
        # Telemetry header
        cv2.putText(frame, f"Frame: {frame_idx:03d}/{total_frames} | Active Drones: {len(cur_tracks)}",
                    (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 255, 255), 3)
                    
        out_writer.write(frame)
        
        if frame_idx in sample_indices:
            sample_img_path = os.path.join(manual_check_dir, f"frame_{frame_idx:04d}.jpg")
            cv2.imwrite(sample_img_path, frame)
            if not cur_tracks:
                manual_rows.append({
                    'frame': frame_idx,
                    'track_id': 'None',
                    'box_is_a_drone (1/0)': '',
                    'id_is_same_drone_as_before (1/0)': '',
                    'notes': 'No detection in this frame'
                })
                
        frame_idx += 1
        
    cap.release()
    out_writer.release()
    print(f"Overlay video saved to {output_video} ({frame_idx} frames).")
    
    # Save manual check CSV template
    template_path = os.path.join(manual_check_dir, "verification_template.csv")
    df_manual = pd.DataFrame(manual_rows)
    df_manual.to_csv(template_path, index=False)
    print(f"Saved {len(sample_indices)} random frames and template to {template_path}.\n")

if __name__ == "__main__":
    render_overlay()
