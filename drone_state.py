"""
drone_state.py: Per-Drone 2D State & Apparent Pose Estimation
-------------------------------------------------------------
Computes per-drone physical states from camera-stabilized tracks:
  1. Stabilized 2D position: (cx_stab, cy_stab) in Frame 0 reference coordinates.
  2. Box dimensions: (w, h).
  3. Speed: magnitude of displacement in stabilized pixels per second.
  4. Heading: direction of 2D motion vector in degrees ([-180, 180]).
  5. Relative Apparent Size: box width / median box width of that specific track.
  6. Uncalibrated Distance Proxy: 1 / relative apparent size (labeled explicitly as uncalibrated).

HONEST DISCLAIMER:
  These values represent 2D camera-stabilized planar position, 2D heading angle,
  and apparent visual scale only. No 3D metric coordinates, depth, roll, pitch,
  or yaw are claimed or inferred.
"""

import os
import math
import numpy as np
import pandas as pd

def compute_drone_states(input_csv="tracks_stabilized.csv", output_csv="drone_states.csv"):
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"{input_csv} not found.")
        
    df = pd.read_csv(input_csv)
    print(f"\n=======================================================")
    print(f"COMPUTING PER-DRONE 2D STATES & APPARENT POSE")
    print(f"Input: {input_csv} ({len(df)} rows)")
    print(f"=======================================================\n")
    
    # Calculate median width per track for relative apparent size
    median_widths = df.groupby('track_id')['w'].median().to_dict()
    
    results = []
    
    for tid, group in df.groupby('track_id'):
        group = group.sort_values('frame').reset_index(drop=True)
        n = len(group)
        w_med = median_widths.get(tid, 1.0)
        
        for i in range(n):
            row = group.iloc[i].to_dict()
            
            # 1. Relative apparent size (w / median_w)
            rel_size = row['w'] / w_med if w_med > 0 else 1.0
            row['rel_apparent_size'] = round(rel_size, 3)
            
            # Uncalibrated relative distance proxy (inversely proportional to apparent width)
            row['uncalibrated_rel_dist_proxy'] = round(1.0 / rel_size, 3) if rel_size > 0 else 1.0
            
            # 2. Velocity, speed & heading in stabilized coordinates
            if n == 1:
                vx, vy = 0.0, 0.0
            elif i == 0:
                dt = (group.iloc[1]['time'] - row['time']) or (1.0 / 30.0)
                vx = (group.iloc[1]['cx_stab'] - row['cx_stab']) / dt
                vy = (group.iloc[1]['cy_stab'] - row['cy_stab']) / dt
            elif i == n - 1:
                dt = (row['time'] - group.iloc[i - 1]['time']) or (1.0 / 30.0)
                vx = (row['cx_stab'] - group.iloc[i - 1]['cx_stab']) / dt
                vy = (row['cy_stab'] - group.iloc[i - 1]['cy_stab']) / dt
            else:
                dt = (group.iloc[i + 1]['time'] - group.iloc[i - 1]['time']) or (2.0 / 30.0)
                vx = (group.iloc[i + 1]['cx_stab'] - group.iloc[i - 1]['cx_stab']) / dt
                vy = (group.iloc[i + 1]['cy_stab'] - group.iloc[i - 1]['cy_stab']) / dt
                
            speed = math.hypot(vx, vy)
            # Heading in degrees: atan2(vy, vx), where +x is right, +y is downward
            heading_deg = math.degrees(math.atan2(vy, vx))
            
            row['vx_stab'] = round(vx, 2)
            row['vy_stab'] = round(vy, 2)
            row['speed_px_per_sec'] = round(speed, 2)
            row['heading_deg'] = round(heading_deg, 1)
            
            results.append(row)
            
    df_out = pd.DataFrame(results)
    df_out.to_csv(output_csv, index=False)
    
    print(f"Processed {len(df_out)} drone state instances across {len(median_widths)} tracks.")
    print(f"Saved results to {output_csv}.\n")
    
    print("="*65)
    print("TRACK STATE SUMMARY (2D ONLY, HONEST POSE):")
    print("="*65)
    for tid, group in df_out.groupby('track_id'):
        if tid == -1 or len(group) < 5:
            continue
        print(f"Track ID {tid:>2} ({len(group):>3} frames):")
        print(f"  Median Box Size: {group['w'].median():.1f}x{group['h'].median():.1f} px")
        print(f"  Mean Speed (Stabilized): {group['speed_px_per_sec'].mean():.1f} px/s (std: {group['speed_px_per_sec'].std():.1f})")
        print(f"  Relative Size Range: [{group['rel_apparent_size'].min():.2f} - {group['rel_apparent_size'].max():.2f}]x median")
        print(f"  Dominant Heading: {group['heading_deg'].median():.1f}°")
    print("="*65 + "\n")
    
    return df_out

if __name__ == "__main__":
    compute_drone_states()
