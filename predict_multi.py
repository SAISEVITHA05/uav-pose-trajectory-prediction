"""
predict_multi.py: Per-Drone Trajectory Prediction on Stabilized Coordinates
----------------------------------------------------------------------------
Evaluates Constant Velocity baseline and scale-invariant 2D LSTM (traj2d_lstm.pt)
on camera-stabilized drone tracks with >= 30 usable frames.

Key Features:
  1. Filters coordinates using Savitzky-Golay (window 7, polyorder 2).
  2. Evaluates sliding windows of 20 past points -> 10 future points.
  3. Reports ADE and FDE in pixels and normalized by motion scale, per track and overall.
  4. Classifies heading change (Left / Right / Straight) accounting for downward y-axis.
  5. Compares against the majority-class baseline (always predicting most common heading).
  6. Notes that future 'ground truth' is tracker agreement, not independent survey.
"""

import os
import math
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
# pyrefly: ignore[missing-import]
from scipy.signal import savgol_filter
from collections import Counter

# Architecture matching traj2d_model.py
class Traj2DLSTM(nn.Module):
    def __init__(self, in_dim=4, hidden=64, layers=2, dropout=0.1, pred_len=10, out_dim=2):
        super().__init__()
        self.pred_len = pred_len
        self.out_dim = out_dim
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, pred_len * out_dim)
        )
        
    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).view(-1, self.pred_len, self.out_dim)

def determine_heading_label(v_init, v_fut, threshold_deg=12.0):
    """
    Computes heading change in image coordinates (y DOWNWARD).
    theta = atan2(dy, dx).
    Delta theta = theta_fut - theta_init (wrapped to [-pi, pi]).
    Because image y increases downward:
      Positive delta theta corresponds to clockwise rotation (RIGHT turn on screen).
      Negative delta theta corresponds to counter-clockwise rotation (LEFT turn on screen).
    Threshold: 12 degrees.
    """
    angle_init = math.atan2(v_init[1], v_init[0])
    angle_fut = math.atan2(v_fut[1], v_fut[0])
    diff = (angle_fut - angle_init + math.pi) % (2 * math.pi) - math.pi
    thresh_rad = math.radians(threshold_deg)
    
    if diff > thresh_rad:
        return "RIGHT", diff
    elif diff < -thresh_rad:
        return "LEFT", diff
    else:
        return "STRAIGHT", diff

def run_predictions(input_csv="tracks_stabilized.csv",
                    model_path="traj2d_lstm.pt",
                    seq_len=20,
                    pred_len=10,
                    min_track_len=30):
    
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"{input_csv} not found.")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model {model_path} not found.")
        
    df = pd.read_csv(input_csv)
    
    # Load 2D LSTM
    device = torch.device("cpu")
    model = Traj2DLSTM()
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    
    print(f"\n=======================================================")
    print(f"RUNNING PER-DRONE TRAJECTORY PREDICTION (STABILIZED)")
    print(f"Model: {model_path} (Scale-Invariant 2D LSTM)")
    print(f"Windows: {seq_len} past -> {pred_len} future")
    print(f"Tracks with >= {min_track_len} frames")
    print(f"=======================================================\n")
    
    all_results = {}
    overall_metrics = {
        'total_windows': 0,
        'cv_ade_sum': 0.0,
        'cv_fde_sum': 0.0,
        'cv_norm_ade_sum': 0.0,
        'lstm_ade_sum': 0.0,
        'lstm_fde_sum': 0.0,
        'lstm_norm_ade_sum': 0.0,
        'cv_heading_correct': 0,
        'lstm_heading_correct': 0,
        'majority_heading_correct': 0,
        'all_gt_headings': []
    }
    
    # Find qualifying tracks
    qualifying_tracks = []
    for tid, group in df.groupby('track_id'):
        if tid != -1 and len(group) >= min_track_len:
            qualifying_tracks.append((tid, len(group)))
            
    print(f"Found {len(qualifying_tracks)} qualifying track(s) with >= {min_track_len} frames: {qualifying_tracks}\n")
    
    for tid, count in qualifying_tracks:
        group = df[df['track_id'] == tid].sort_values('frame').reset_index(drop=True)
        raw_coords = group[['cx_stab', 'cy_stab']].to_numpy(dtype=np.float32)
        frames = group['frame'].to_numpy(dtype=np.int32)
        
        # Savitzky-Golay smoothing (window 7, polyorder 2)
        smoothed_coords = savgol_filter(raw_coords, window_length=7, polyorder=2, axis=0)
        
        n_windows = len(smoothed_coords) - seq_len - pred_len + 1
        if n_windows <= 0:
            continue
            
        cv_ade_list, cv_fde_list, cv_norm_ade_list = [], [], []
        lstm_ade_list, lstm_fde_list, lstm_norm_ade_list = [], [], []
        gt_headings, cv_headings, lstm_headings = [], [], []
        
        for i in range(n_windows):
            p_win = smoothed_coords[i:i + seq_len].copy()
            f_win = smoothed_coords[i + seq_len:i + seq_len + pred_len].copy()
            
            ref = p_win[-1].copy()
            p_rel = p_win - ref
            f_rel = f_win - ref
            
            # Motion scale = mean displacement per step
            diffs = p_win[1:] - p_win[:-1]
            scale = float(np.linalg.norm(diffs, axis=-1).mean()) + 1e-5
            
            # (a) Constant Velocity prediction
            v_last = p_rel[-1] - p_rel[-2]
            steps = np.arange(1, pred_len + 1, dtype=np.float32)[:, None]
            pred_cv = v_last[None, :] * steps
            
            # (b) 2D LSTM prediction
            p_norm = p_rel / scale
            vel_norm = np.zeros_like(p_norm)
            vel_norm[1:] = p_norm[1:] - p_norm[:-1]
            feat = np.concatenate([p_norm, vel_norm], axis=-1)[None, ...].astype(np.float32)
            
            with torch.no_grad():
                pred_lstm_norm = model(torch.from_numpy(feat)).numpy()[0]
            pred_lstm = pred_lstm_norm * scale
            
            # Distance errors
            dist_cv = np.linalg.norm(pred_cv - f_rel, axis=-1)
            dist_lstm = np.linalg.norm(pred_lstm - f_rel, axis=-1)
            
            ade_cv, fde_cv = float(dist_cv.mean()), float(dist_cv[-1])
            ade_lstm, fde_lstm = float(dist_lstm.mean()), float(dist_lstm[-1])
            
            cv_ade_list.append(ade_cv)
            cv_fde_list.append(fde_cv)
            cv_norm_ade_list.append(ade_cv / scale)
            
            lstm_ade_list.append(ade_lstm)
            lstm_fde_list.append(fde_lstm)
            lstm_norm_ade_list.append(ade_lstm / scale)
            
            # Heading classification
            v_init = p_win[-1] - p_win[-3]
            v_true_fut = f_win[-1] - p_win[-1]
            gt_lbl, _ = determine_heading_label(v_init, v_true_fut)
            
            v_cv_fut = pred_cv[-1]
            cv_lbl, _ = determine_heading_label(v_init, v_cv_fut)
            
            v_lstm_fut = pred_lstm[-1]
            lstm_lbl, _ = determine_heading_label(v_init, v_lstm_fut)
            
            gt_headings.append(gt_lbl)
            cv_headings.append(cv_lbl)
            lstm_headings.append(lstm_lbl)
            
        # Per-track summary
        counts = Counter(gt_headings)
        most_common_class, most_common_cnt = counts.most_common(1)[0]
        majority_acc = (most_common_cnt / n_windows) * 100.0
        
        cv_acc = (sum(1 for g, c in zip(gt_headings, cv_headings) if g == c) / n_windows) * 100.0
        lstm_acc = (sum(1 for g, l in zip(gt_headings, lstm_headings) if g == l) / n_windows) * 100.0
        
        t_res = {
            'track_id': tid,
            'total_frames': count,
            'windows': n_windows,
            'cv_ade': float(np.mean(cv_ade_list)),
            'cv_fde': float(np.mean(cv_fde_list)),
            'cv_norm_ade': float(np.mean(cv_norm_ade_list)),
            'lstm_ade': float(np.mean(lstm_ade_list)),
            'lstm_fde': float(np.mean(lstm_fde_list)),
            'lstm_norm_ade': float(np.mean(lstm_norm_ade_list)),
            'heading_classes': dict(counts),
            'majority_heading_class': most_common_class,
            'majority_heading_acc': majority_acc,
            'cv_heading_acc': cv_acc,
            'lstm_heading_acc': lstm_acc
        }
        all_results[tid] = t_res
        
        # Accumulate overall
        overall_metrics['total_windows'] += n_windows
        overall_metrics['cv_ade_sum'] += sum(cv_ade_list)
        overall_metrics['cv_fde_sum'] += sum(cv_fde_list)
        overall_metrics['cv_norm_ade_sum'] += sum(cv_norm_ade_list)
        overall_metrics['lstm_ade_sum'] += sum(lstm_ade_list)
        overall_metrics['lstm_fde_sum'] += sum(lstm_fde_list)
        overall_metrics['lstm_norm_ade_sum'] += sum(lstm_norm_ade_list)
        overall_metrics['cv_heading_correct'] += sum(1 for g, c in zip(gt_headings, cv_headings) if g == c)
        overall_metrics['lstm_heading_correct'] += sum(1 for g, l in zip(gt_headings, lstm_headings) if g == l)
        overall_metrics['all_gt_headings'].extend(gt_headings)
        
        print(f"-------------------------------------------------------")
        print(f"RESULTS FOR TRACK ID {tid} ({count} frames, {n_windows} windows):")
        print(f"  Constant Velocity Baseline:")
        print(f"    ADE: {t_res['cv_ade']:.2f} px  |  FDE: {t_res['cv_fde']:.2f} px  |  Norm ADE: {t_res['cv_norm_ade']:.3f}x")
        print(f"    Heading Accuracy: {cv_acc:.1f}%")
        print(f"  Learned 2D Scale-Invariant LSTM:")
        print(f"    ADE: {t_res['lstm_ade']:.2f} px  |  FDE: {t_res['lstm_fde']:.2f} px  |  Norm ADE: {t_res['lstm_norm_ade']:.3f}x")
        print(f"    Heading Accuracy: {lstm_acc:.1f}%")
        print(f"  Heading Class Distribution: {dict(counts)}")
        print(f"  Majority Baseline ('{most_common_class}'): {majority_acc:.1f}%")
        print(f"-------------------------------------------------------\n")
        
    # Overall summary
    N_tot = overall_metrics['total_windows']
    if N_tot > 0:
        overall_cv_ade = overall_metrics['cv_ade_sum'] / N_tot
        overall_cv_fde = overall_metrics['cv_fde_sum'] / N_tot
        overall_cv_norm_ade = overall_metrics['cv_norm_ade_sum'] / N_tot
        
        overall_lstm_ade = overall_metrics['lstm_ade_sum'] / N_tot
        overall_lstm_fde = overall_metrics['lstm_fde_sum'] / N_tot
        overall_lstm_norm_ade = overall_metrics['lstm_norm_ade_sum'] / N_tot
        
        overall_cv_h_acc = (overall_metrics['cv_heading_correct'] / N_tot) * 100.0
        overall_lstm_h_acc = (overall_metrics['lstm_heading_correct'] / N_tot) * 100.0
        
        all_counts = Counter(overall_metrics['all_gt_headings'])
        maj_class, maj_count = all_counts.most_common(1)[0]
        overall_maj_h_acc = (maj_count / N_tot) * 100.0
        
        print("="*65)
        print("OVERALL PREDICTION PERFORMANCE (ALL QUALIFYING TRACKS):")
        print("NOTE: 'Ground Truth' is the tracker's own subsequent positions (tracker agreement).")
        print(f"Total evaluated sliding windows: {N_tot}")
        print(f"  Constant Velocity Baseline:")
        print(f"    ADE: {overall_cv_ade:.2f} px  |  FDE: {overall_cv_fde:.2f} px  |  Norm ADE: {overall_cv_norm_ade:.3f}x")
        print(f"    Heading Accuracy (L/R/Straight): {overall_cv_h_acc:.1f}%")
        print(f"  Learned 2D Scale-Invariant LSTM:")
        print(f"    ADE: {overall_lstm_ade:.2f} px  |  FDE: {overall_lstm_fde:.2f} px  |  Norm ADE: {overall_lstm_norm_ade:.3f}x")
        print(f"    Heading Accuracy (L/R/Straight): {overall_lstm_h_acc:.1f}%")
        print(f"  Heading Class Counts: {dict(all_counts)}")
        print(f"  Majority Class Baseline ('{maj_class}'): {overall_maj_h_acc:.1f}%")
        print("="*65 + "\n")
        
    return all_results, overall_metrics

if __name__ == "__main__":
    run_predictions()
