"""
stabilize.py: Camera Motion Compensation & Trajectory Stabilization
-------------------------------------------------------------------
Estimates camera motion across drone_video.mp4 using background feature tracking:
  1. Masks out detected drone bounding boxes (dilated) to avoid tracking UAV features.
  2. Detects background features with goodFeaturesToTrack.
  3. Tracks features frame-to-frame with Lucas-Kanade optical flow.
  4. Estimates frame-to-frame affine transform M_{t -> t-1} with RANSAC.
  5. Accumulates transforms to map all coordinates into the Frame 0 reference frame:
       T_{t -> 0} = T_{t-1 -> 0} @ M_{t -> t-1}
  6. Handles low-confidence frames (e.g. plain sky where inliers < 10) by reusing last
     valid transform and explicitly flagging is_low_conf = True.
  7. Maps drone centers (cx, cy) -> (cx_stab, cy_stab) and camera optical center -> (cam_x, cam_y).
  8. Generates camera_and_drone_paths.png and tracks_stabilized.csv.
"""

import os
import sys
import math
import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def compute_stabilization(video_path="drone_video.mp4",
                          tracks_csv="tracks_multi.csv",
                          output_csv="tracks_stabilized.csv",
                          output_plot="camera_and_drone_paths.png",
                          inlier_thresh=10,
                          max_frames=None):
    
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video {video_path} not found.")
    if not os.path.exists(tracks_csv):
        raise FileNotFoundError(f"Tracks CSV {tracks_csv} not found.")
        
    df_tracks = pd.read_csv(tracks_csv)
    
    cap = cv2.VideoCapture(video_path)
    total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    if max_frames:
        total_video_frames = min(total_video_frames, max_frames)
        
    print(f"\n=======================================================")
    print(f"RUNNING CAMERA-MOTION COMPENSATION & STABILIZATION")
    print(f"Video: {video_path} ({width}x{height}, {total_video_frames} frames)")
    print(f"Input tracks: {tracks_csv} ({len(df_tracks)} rows)")
    print(f"Min inliers threshold: {inlier_thresh}")
    print(f"=======================================================\n")
    
    # Pre-index drone bounding boxes by frame for fast masking
    boxes_by_frame = {}
    for f_id, group in df_tracks.groupby('frame'):
        boxes_by_frame[f_id] = group[['x1', 'y1', 'x2', 'y2']].to_numpy()
        
    # Accumulated transform T_{t -> 0} (3x3 homogeneous matrix)
    T_accum = np.eye(3, dtype=np.float64)
    transforms_t_to_0 = {0: T_accum.copy()}
    
    # Frame stats
    frame_stats = []
    
    # Feature tracking parameters
    feature_params = dict(maxCorners=400, qualityLevel=0.01, minDistance=15, blockSize=7)
    lk_params = dict(winSize=(21, 21), maxLevel=3,
                     criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
                     
    ret, prev_frame = cap.read()
    if not ret:
        raise RuntimeError("Failed to read frame 0.")
    prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
    
    # Helper to create mask excluding drone boxes with dilation
    def get_bg_mask(h, w, bboxes, margin=25):
        mask = np.full((h, w), 255, dtype=np.uint8)
        # Exclude border 10px
        mask[:10, :] = 0
        mask[-10:, :] = 0
        mask[:, :10] = 0
        mask[:, -10:] = 0
        if bboxes is not None and len(bboxes) > 0:
            for b in bboxes:
                x1 = max(0, int(b[0]) - margin)
                y1 = max(0, int(b[1]) - margin)
                x2 = min(w, int(b[2]) + margin)
                y2 = min(h, int(b[3]) + margin)
                mask[y1:y2, x1:x2] = 0
        return mask
        
    # Detect initial features on frame 0 background
    mask_0 = get_bg_mask(height, width, boxes_by_frame.get(0, None))
    prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=mask_0, **feature_params)
    
    frame_stats.append({
        'frame': 0,
        'inliers': len(prev_pts) if prev_pts is not None else 0,
        'is_low_conf': False,
        'cam_x_stab': width / 2.0,
        'cam_y_stab': height / 2.0
    })
    
    last_valid_M = np.array([[1.0, 0.0, 0.0],
                             [0.0, 1.0, 0.0]], dtype=np.float64)
                             
    for f_idx in range(1, total_video_frames):
        ret, curr_frame = cap.read()
        if not ret:
            break
        curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
        curr_mask = get_bg_mask(height, width, boxes_by_frame.get(f_idx, None))
        
        # Ensure we have enough points to track
        if prev_pts is None or len(prev_pts) < 50:
            prev_pts = cv2.goodFeaturesToTrack(prev_gray, mask=get_bg_mask(height, width, boxes_by_frame.get(f_idx - 1, None)), **feature_params)
            
        is_low_conf = False
        inlier_count = 0
        M_curr_to_prev = None
        
        if prev_pts is not None and len(prev_pts) >= 4:
            # Track from prev to curr
            curr_pts, status, err = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None, **lk_params)
            
            good_prev = []
            good_curr = []
            if curr_pts is not None and status is not None:
                for p_prev, p_curr, s in zip(prev_pts, curr_pts, status):
                    if s == 1:
                        px, py = int(p_curr[0][0]), int(p_curr[0][1])
                        # Must fall within valid image & background
                        if 0 <= px < width and 0 <= py < height and curr_mask[py, px] == 255:
                            good_prev.append(p_prev[0])
                            good_curr.append(p_curr[0])
                            
            if len(good_prev) >= 4:
                good_prev = np.array(good_prev, dtype=np.float32)
                good_curr = np.array(good_curr, dtype=np.float32)
                
                # Estimate transformation M that maps point in curr to prev: p_{prev} = M @ p_{curr}
                # Affine partial 2D (rotation + translation + scale)
                M, inliers = cv2.estimateAffinePartial2D(good_curr, good_prev, method=cv2.RANSAC,
                                                        ransacReprojThreshold=3.0, maxIters=2000)
                if M is not None and inliers is not None:
                    inlier_count = int(inliers.sum())
                    if inlier_count >= inlier_thresh:
                        M_curr_to_prev = M
                        last_valid_M = M.copy()
                        # Update tracking points to inliers for next iteration
                        inlier_curr = good_curr[inliers.ravel() == 1]
                        prev_pts = inlier_curr.reshape(-1, 1, 2)
                    else:
                        is_low_conf = True
                else:
                    is_low_conf = True
            else:
                is_low_conf = True
        else:
            is_low_conf = True
            
        if is_low_conf or M_curr_to_prev is None:
            is_low_conf = True
            M_curr_to_prev = last_valid_M.copy()
            # Try to redetect features for subsequent frames
            prev_pts = cv2.goodFeaturesToTrack(curr_gray, mask=curr_mask, **feature_params)
            
        # Accumulate: T_{t -> 0} = T_{t-1 -> 0} @ [M_{t -> t-1}; 0 0 1]
        M_3x3 = np.eye(3, dtype=np.float64)
        M_3x3[:2, :] = M_curr_to_prev
        T_accum = T_accum @ M_3x3
        transforms_t_to_0[f_idx] = T_accum.copy()
        
        # Camera optical center in frame 0 reference
        cam_center_h = np.array([width / 2.0, height / 2.0, 1.0], dtype=np.float64)
        cam_stab = T_accum @ cam_center_h
        
        frame_stats.append({
            'frame': f_idx,
            'inliers': inlier_count,
            'is_low_conf': is_low_conf,
            'cam_x_stab': cam_stab[0],
            'cam_y_stab': cam_stab[1]
        })
        
        prev_gray = curr_gray
        
    cap.release()
    
    df_stats = pd.DataFrame(frame_stats)
    low_conf_frames = df_stats[df_stats['is_low_conf'] == True]['frame'].tolist()
    print(f"Stabilization completed across {len(df_stats)} frames.")
    print(f"  Average inlier count: {df_stats['inliers'].mean():.1f} points/frame")
    print(f"  Low-confidence frames (< {inlier_thresh} inliers): {len(low_conf_frames)} frames ({len(low_conf_frames)/len(df_stats)*100:.1f}%)")
    if low_conf_frames:
        print(f"  Low-confidence frame IDs: {low_conf_frames[:15]} ... (total {len(low_conf_frames)})")
        
    # Map drone coordinates to frame 0 reference
    print("\nMapping drone track coordinates to Frame 0 reference...")
    stab_rows = []
    for idx, row in df_tracks.iterrows():
        f = int(row['frame'])
        if f not in transforms_t_to_0:
            continue
        T = transforms_t_to_0[f]
        cx, cy = row['cx'], row['cy']
        pt_h = np.array([cx, cy, 1.0], dtype=np.float64)
        stab_pt = T @ pt_h
        
        stat = df_stats.loc[df_stats['frame'] == f].iloc[0]
        
        row_dict = row.to_dict()
        row_dict['cx_stab'] = round(float(stab_pt[0]), 2)
        row_dict['cy_stab'] = round(float(stab_pt[1]), 2)
        row_dict['inliers'] = int(stat['inliers'])
        row_dict['is_low_conf'] = bool(stat['is_low_conf'])
        stab_rows.append(row_dict)
        
    df_stab = pd.DataFrame(stab_rows)
    df_stab.to_csv(output_csv, index=False)
    print(f"Saved stabilized tracks to {output_csv} ({len(df_stab)} records).\n")
    
    # Plot Camera and Drone Paths (Before vs After)
    print(f"Generating diagnostic plot {output_plot}...")
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # 1. Camera Path in Frame 0 reference
    ax1 = axes[0, 0]
    high_conf = df_stats[df_stats['is_low_conf'] == False]
    low_conf = df_stats[df_stats['is_low_conf'] == True]
    
    ax1.plot(df_stats['cam_x_stab'], df_stats['cam_y_stab'], 'k-', alpha=0.5, label='Camera Path')
    ax1.scatter(high_conf['cam_x_stab'], high_conf['cam_y_stab'], c='teal', s=12, label='Normal frames')
    if len(low_conf) > 0:
        ax1.scatter(low_conf['cam_x_stab'], low_conf['cam_y_stab'], c='crimson', s=25, marker='x', label=f'Low-conf ({len(low_conf)} frames)')
    ax1.set_title("Camera Center Path (in Frame 0 Coordinates)", fontsize=13, fontweight='bold')
    ax1.set_xlabel("X (pixels in Frame 0)")
    ax1.set_ylabel("Y (pixels in Frame 0, downward)")
    ax1.invert_yaxis()
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # 2. Inliers over time
    ax2 = axes[0, 1]
    ax2.plot(df_stats['frame'], df_stats['inliers'], 'tab:blue', linewidth=1.5, label='RANSAC Inliers')
    ax2.axhline(inlier_thresh, color='r', linestyle='--', label=f'Threshold ({inlier_thresh})')
    for f in low_conf_frames:
        ax2.axvline(f, color='mistyrose', alpha=0.2)
    ax2.set_title("RANSAC Inlier Count per Frame", fontsize=13, fontweight='bold')
    ax2.set_xlabel("Frame Index")
    ax2.set_ylabel("Inlier Count")
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    # 3. Drone Paths BEFORE stabilization (Raw Pixels)
    ax3 = axes[1, 0]
    track_ids = df_stab['track_id'].value_counts()
    colors = plt.cm.tab10.colors
    
    for i, (tid, count) in enumerate(track_ids.items()):
        if tid == -1 or count < 5:
            continue
        t_data = df_stab[df_stab['track_id'] == tid].sort_values('frame')
        color = colors[i % len(colors)]
        ax3.plot(t_data['cx'], t_data['cy'], '-', color=color, linewidth=2, label=f'Track {tid} ({count} pts)')
        ax3.scatter(t_data['cx'].iloc[0], t_data['cy'].iloc[0], color=color, marker='o', s=40)
        ax3.scatter(t_data['cx'].iloc[-1], t_data['cy'].iloc[-1], color=color, marker='s', s=40)
    ax3.set_title("Drone Paths BEFORE Stabilization (Raw Screen Pixels)", fontsize=13, fontweight='bold')
    ax3.set_xlabel("Raw X (pixels)")
    ax3.set_ylabel("Raw Y (pixels)")
    ax3.invert_yaxis()
    ax3.legend()
    ax3.grid(True, linestyle='--', alpha=0.5)
    
    # 4. Drone Paths AFTER stabilization (Decoupled from camera motion)
    ax4 = axes[1, 1]
    for i, (tid, count) in enumerate(track_ids.items()):
        if tid == -1 or count < 5:
            continue
        t_data = df_stab[df_stab['track_id'] == tid].sort_values('frame')
        color = colors[i % len(colors)]
        ax4.plot(t_data['cx_stab'], t_data['cy_stab'], '-', color=color, linewidth=2, label=f'Track {tid} stabilized')
        ax4.scatter(t_data['cx_stab'].iloc[0], t_data['cy_stab'].iloc[0], color=color, marker='o', s=40)
        ax4.scatter(t_data['cx_stab'].iloc[-1], t_data['cy_stab'].iloc[-1], color=color, marker='s', s=40)
    ax4.set_title("Drone Paths AFTER Stabilization (Frame 0 Reference)", fontsize=13, fontweight='bold')
    ax4.set_xlabel("Stabilized X (pixels)")
    ax4.set_ylabel("Stabilized Y (pixels)")
    ax4.invert_yaxis()
    ax4.legend()
    ax4.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(output_plot, dpi=150)
    plt.close()
    print(f"Saved path comparison plot to {output_plot}.\n")
    
    return df_stab, df_stats

if __name__ == "__main__":
    smoke = "--smoke" in sys.argv
    max_frames = 30 if smoke else None
    compute_stabilization(max_frames=max_frames)
