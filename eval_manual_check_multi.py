"""
eval_manual_check_multi.py
--------------------------
Calculates Box Precision and Track ID Consistency from the user-verified
manual check CSV template (manual_check_multi/verification_template.csv).

Columns in template:
  - frame: Frame number
  - track_id: Track ID from BoT-SORT
  - box_is_a_drone (1/0): 1 if the box accurately bounds a drone, 0 if false positive
  - id_is_same_drone_as_before (1/0): 1 if ID maintains persistent identity, 0 if ID switched
  - notes: Detection telemetry / remarks
"""

import os
import sys
import pandas as pd
import numpy as np

def evaluate_manual_annotations(csv_path="manual_check_multi/verification_template.csv"):
    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please run multi_drone_overlay.py first.")
        return None
        
    df = pd.read_csv(csv_path)
    print(f"\n=======================================================")
    print(f"MANUAL VERIFICATION EVALUATION REPORT")
    print(f"File: {csv_path}")
    print(f"Total sampled entries: {len(df)}")
    print(f"=======================================================\n")
    
    # Filter out empty frames where track_id is 'None'
    valid_dets = df[df['track_id'].astype(str).str.lower() != 'none'].copy()
    num_dets = len(valid_dets)
    
    # Parse box marks
    box_col = 'box_is_a_drone (1/0)'
    id_col = 'id_is_same_drone_as_before (1/0)'
    
    if box_col not in df.columns or id_col not in df.columns:
        print(f"Error: Required columns '{box_col}' and '{id_col}' not found in CSV.")
        return None
        
    # Clean and convert to numeric
    valid_dets['box_marked'] = pd.to_numeric(valid_dets[box_col], errors='coerce')
    valid_dets['id_marked'] = pd.to_numeric(valid_dets[id_col], errors='coerce')
    
    marked_box_rows = valid_dets[valid_dets['box_marked'].notna()]
    marked_id_rows = valid_dets[valid_dets['id_marked'].notna()]
    
    print(f"Total detection records sampled: {num_dets}")
    print(f"Rows with Box Precision marked: {len(marked_box_rows)} / {num_dets}")
    print(f"Rows with ID Consistency marked: {len(marked_id_rows)} / {num_dets}\n")
    
    if len(marked_box_rows) == 0:
        print("[NOTICE] No rows have been marked yet in verification_template.csv.")
        print("To compute empirical accuracy:")
        print("  1. Open manual_check_multi/verification_template.csv.")
        print("  2. Inspect the corresponding images in manual_check_multi/frame_XXXX.jpg.")
        print("  3. Fill in '1' for correct drone box or '0' for false alarm.")
        print("  4. Fill in '1' for correct persistent ID or '0' for an ID switch.")
        print("  5. Save the CSV and re-run this script.\n")
        return {
            'total_samples': len(df),
            'total_detections': num_dets,
            'marked_boxes': 0,
            'box_precision': None,
            'marked_ids': 0,
            'id_consistency': None
        }
        
    # Calculate Box Precision
    box_tp = (marked_box_rows['box_marked'] == 1).sum()
    box_fp = (marked_box_rows['box_marked'] == 0).sum()
    box_precision = (box_tp / len(marked_box_rows)) * 100.0
    
    print("--- 1. BOX DETECTION ACCURACY ---")
    print(f"True Positives (actual drone):  {box_tp}")
    print(f"False Positives (false alarms): {box_fp}")
    print(f"Box Precision:                  {box_precision:.2f}% ({box_tp}/{len(marked_box_rows)})\n")
    
    # Calculate ID Consistency
    if len(marked_id_rows) > 0:
        id_consistent = (marked_id_rows['id_marked'] == 1).sum()
        id_switched = (marked_id_rows['id_marked'] == 0).sum()
        id_consistency = (id_consistent / len(marked_id_rows)) * 100.0
        
        print("--- 2. TRACK ID CONSISTENCY ---")
        print(f"Consistent ID assignments:     {id_consistent}")
        print(f"ID switches / identity losses: {id_switched}")
        print(f"Track ID Consistency:          {id_consistency:.2f}% ({id_consistent}/{len(marked_id_rows)})\n")
    else:
        id_consistency = None
        print("--- 2. TRACK ID CONSISTENCY ---")
        print("No ID consistency entries marked yet.\n")
        
    print("=======================================================\n")
    return {
        'total_samples': len(df),
        'total_detections': num_dets,
        'marked_boxes': len(marked_box_rows),
        'box_precision': box_precision,
        'marked_ids': len(marked_id_rows),
        'id_consistency': id_consistency
    }

if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else "manual_check_multi/verification_template.csv"
    evaluate_manual_annotations(csv_file)
