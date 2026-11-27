"""
predict_multi_v2.py
-------------------
Addresses sampling rate mismatch, baseline additions, and statistical rigor:
  1. Synthetic data is 10 Hz; Video is 30 Hz.
     - Evaluates Setup A: Video downsampled to 10 Hz (every 3rd frame) using traj2d_lstm.pt.
     - Evaluates Setup B: Synthetic data interpolated to 30 Hz, trains traj2d_lstm_30hz.pt,
       and evaluates on native 30 Hz video tracks.
  2. Baselines:
     - Stay-Still baseline (future = last observed position).
     - Constant Velocity baseline.
     - 2D Scale-Invariant LSTM.
     - Always-the-majority-class baseline for heading direction.
  3. Evaluation methodology:
     - Non-overlapping windows (stride = pred_len) for independent samples.
     - 1000-sample bootstrap 95% confidence intervals.
     - Per-track normalized errors (ADE / S_track, FDE / S_track); no cross-track pixel averaging.
"""

import os
import glob
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
# pyrefly: ignore[missing-import]
from scipy.signal import savgol_filter
# pyrefly: ignore[missing-import]
from scipy.interpolate import interp1d

from traj2d_model import (
    Traj2DLSTM, build_features, determine_heading_label,
    compute_ade_fde, baseline_const_velocity
)

SEED = 42
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def bootstrap_ci(data, n_boot=1000, ci=0.95):
    """Computes bootstrap mean and 95% confidence interval [low, high]."""
    if len(data) == 0:
        return 0.0, (0.0, 0.0)
    data = np.asarray(data)
    boot_means = []
    rng = np.random.default_rng(SEED)
    for _ in range(n_boot):
        sample = rng.choice(data, size=len(data), replace=True)
        boot_means.append(sample.mean())
    boot_means = np.sort(boot_means)
    low_idx = int((1.0 - ci) / 2.0 * n_boot)
    high_idx = int((1.0 + ci) / 2.0 * n_boot)
    return float(data.mean()), (float(boot_means[low_idx]), float(boot_means[high_idx]))

def train_30hz_synthetic_lstm(data_dir="Synthetic-UAV-Flight-Trajectories", max_files=150, epochs=12):
    """Resamples synthetic flights from 10 Hz to 30 Hz and trains 30 Hz 2D LSTM."""
    model_save_path = "traj2d_lstm_30hz.pt"
    if os.path.exists(model_save_path):
        print(f"[30Hz LSTM] Found existing {model_save_path}, loading directly.")
        model = Traj2DLSTM()
        model.load_state_dict(torch.load(model_save_path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    print(f"\n[30Hz LSTM] Training 30 Hz 2D LSTM on synthetic flights (interpolated 10Hz -> 30Hz)...")
    csvs = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    rng = random.Random(SEED)
    rng.shuffle(csvs)
    csvs = csvs[:max_files]
    
    resampled_trajs = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            if not {"tx", "ty"}.issubset(df.columns):
                continue
            arr = df[["tx", "ty"]].dropna().to_numpy(dtype=np.float32)
            n_orig = len(arr)
            if n_orig < 25:
                continue
            # Interpolate 3x to simulate 30 Hz sampling rate
            t_orig = np.linspace(0, 1, n_orig)
            t_new = np.linspace(0, 1, n_orig * 3)
            interp_fn = interp1d(t_orig, arr, axis=0, kind="linear")
            arr_30hz = interp_fn(t_new).astype(np.float32)
            resampled_trajs.append(arr_30hz)
        except Exception:
            pass
            
    # Extract normalized windows (seq_len=20, pred_len=10, stride=5)
    past_list, fut_list = [], []
    for t in resampled_trajs:
        for i in range(0, len(t) - 30 + 1, 5):
            past = t[i:i + 20].copy()
            fut = t[i + 20:i + 30].copy()
            ref = past[-1].copy()
            past -= ref
            fut -= ref
            step_dists = np.linalg.norm(past[1:] - past[:-1], axis=-1)
            scale = float(step_dists.mean()) + 1e-5
            past_norm = past / scale
            fut_norm = fut / scale
            # Random rotation
            theta = random.uniform(0, 2 * np.pi)
            cos_t, sin_t = np.cos(theta), np.sin(theta)
            rot = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
            past_list.append(past_norm @ rot.T)
            fut_list.append(fut_norm @ rot.T)
            
    P_tr = np.asarray(past_list, np.float32)
    F_tr = np.asarray(fut_list, np.float32)
    X_tr = build_features(P_tr)
    
    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(F_tr)),
                        batch_size=128, shuffle=True)
    model = Traj2DLSTM()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    
    for ep in range(1, epochs + 1):
        model.train()
        l_sum = 0.0
        for xb, yb in loader:
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            l_sum += loss.item() * len(xb)
        if ep % 4 == 0 or ep == epochs:
            print(f"  Epoch {ep}/{epochs} - loss: {l_sum/len(X_tr):.4f}")
            
    torch.save(model.state_dict(), model_save_path)
    print(f"[30Hz LSTM] Saved 30 Hz model to {model_save_path}\n")
    model.eval()
    return model

def evaluate_on_track(track_df, model, setup_name="10Hz", downsample_step=3,
                      seq_len=20, pred_len=10, non_overlapping=True):
    """
    Evaluates predictions on a single drone track.
    If downsample_step > 1, downsamples positions to match 10 Hz.
    Uses non-overlapping windows (stride = pred_len).
    """
    pts_raw = track_df[['cx_stab', 'cy_stab']].to_numpy(dtype=np.float32)
    
    # Downsample if requested
    if downsample_step > 1:
        pts = pts_raw[::downsample_step].copy()
    else:
        pts = pts_raw.copy()
        
    n_pts = len(pts)
    total_needed = seq_len + pred_len
    if n_pts < total_needed:
        return None
        
    # Smooth with Savitzky-Golay
    win_len = min(7, n_pts if n_pts % 2 != 0 else n_pts - 1)
    if win_len >= 5:
        pts_smooth = np.zeros_like(pts)
        pts_smooth[:, 0] = savgol_filter(pts[:, 0], win_len, 2)
        pts_smooth[:, 1] = savgol_filter(pts[:, 1], win_len, 2)
    else:
        pts_smooth = pts.copy()
        
    # Track physical motion scale (median step displacement)
    diffs = pts_smooth[1:] - pts_smooth[:-1]
    step_dists = np.linalg.norm(diffs, axis=-1)
    track_motion_scale = float(np.median(step_dists)) if len(step_dists) > 0 else 1.0
    if track_motion_scale < 1e-4:
        track_motion_scale = 1e-4
        
    # Non-overlapping window stride
    stride = pred_len if non_overlapping else 1
    
    # Storage for per-window metrics
    still_ades, still_fdes = [], []
    cv_ades, cv_fdes = [], []
    lstm_ades, lstm_fdes = [], []
    
    true_headings = []
    cv_headings = []
    lstm_headings = []
    
    for i in range(0, n_pts - total_needed + 1, stride):
        past = pts_smooth[i:i + seq_len].copy()
        fut = pts_smooth[i + seq_len:i + total_needed].copy()
        
        # 1. Stay-Still Baseline: future predicted as last seen position
        p_last = past[-1].copy()
        pred_still = np.tile(p_last, (pred_len, 1))
        d_still = np.linalg.norm(pred_still - fut, axis=-1)
        still_ades.append(float(d_still.mean()))
        still_fdes.append(float(d_still[-1]))
        
        # 2. Constant Velocity Baseline
        vel = (past[-1] - past[-3]) / 2.0 if len(past) >= 3 else (past[-1] - past[-2])
        steps = np.arange(1, pred_len + 1, dtype=np.float32)[:, None]
        pred_cv = p_last + vel * steps
        d_cv = np.linalg.norm(pred_cv - fut, axis=-1)
        cv_ades.append(float(d_cv.mean()))
        cv_fdes.append(float(d_cv[-1]))
        
        # 3. 2D Scale-Invariant LSTM
        past_norm = (past - p_last) / track_motion_scale
        feat = build_features(past_norm[None, ...])
        with torch.no_grad():
            out_norm = model(torch.from_numpy(feat)).numpy()[0]
        pred_lstm = p_last + out_norm * track_motion_scale
        d_lstm = np.linalg.norm(pred_lstm - fut, axis=-1)
        lstm_ades.append(float(d_lstm.mean()))
        lstm_fdes.append(float(d_lstm[-1]))
        
        # Heading labels
        v_init = past[-1] - past[-3] if len(past) >= 3 else past[-1] - past[-2]
        v_true = fut[-1] - past[-1]
        v_cv = pred_cv[-1] - past[-1]
        v_lstm = pred_lstm[-1] - past[-1]
        
        h_true, _ = determine_heading_label(v_init, v_true)
        h_cv, _ = determine_heading_label(v_init, v_cv)
        h_lstm, _ = determine_heading_label(v_init, v_lstm)
        
        true_headings.append(h_true)
        cv_headings.append(h_cv)
        lstm_headings.append(h_lstm)
        
    n_windows = len(cv_ades)
    if n_windows == 0:
        return None
        
    # Heading majority baseline
    from collections import Counter
    h_counts = Counter(true_headings)
    majority_class, majority_count = h_counts.most_common(1)[0]
    maj_acc = (majority_count / n_windows) * 100.0
    cv_acc = (sum(1 for a, b in zip(cv_headings, true_headings) if a == b) / n_windows) * 100.0
    lstm_acc = (sum(1 for a, b in zip(lstm_headings, true_headings) if a == b) / n_windows) * 100.0
    
    # Bootstrap CI for ADE
    still_ade_m, still_ade_ci = bootstrap_ci(still_ades)
    cv_ade_m, cv_ade_ci = bootstrap_ci(cv_ades)
    lstm_ade_m, lstm_ade_ci = bootstrap_ci(lstm_ades)
    
    # Bootstrap CI for FDE
    still_fde_m, still_fde_ci = bootstrap_ci(still_fdes)
    cv_fde_m, cv_fde_ci = bootstrap_ci(cv_fdes)
    lstm_fde_m, lstm_fde_ci = bootstrap_ci(lstm_fdes)
    
    return {
        'setup': setup_name,
        'windows': n_windows,
        'motion_scale': track_motion_scale,
        'still_ade': still_ade_m, 'still_ade_ci': still_ade_ci,
        'still_fde': still_fde_m, 'still_fde_ci': still_fde_ci,
        'still_norm_ade': still_ade_m / track_motion_scale,
        'cv_ade': cv_ade_m, 'cv_ade_ci': cv_ade_ci,
        'cv_fde': cv_fde_m, 'cv_fde_ci': cv_fde_ci,
        'cv_norm_ade': cv_ade_m / track_motion_scale,
        'lstm_ade': lstm_ade_m, 'lstm_ade_ci': lstm_ade_ci,
        'lstm_fde': lstm_fde_m, 'lstm_fde_ci': lstm_fde_ci,
        'lstm_norm_ade': lstm_ade_m / track_motion_scale,
        'heading_counts': dict(h_counts),
        'majority_heading_acc': maj_acc,
        'cv_heading_acc': cv_acc,
        'lstm_heading_acc': lstm_acc
    }

def main():
    set_seed(SEED)
    print("\n=======================================================")
    print("STEP 4: RIGOROUS TRAJECTORY PREDICTION (10 Hz vs 30 Hz)")
    print("=======================================================\n")
    
    tracks_path = "tracks_stabilized.csv"
    if not os.path.exists(tracks_path):
        print(f"Error: {tracks_path} not found.")
        return
        
    df = pd.read_csv(tracks_path)
    
    # Load 10 Hz model (traj2d_lstm.pt)
    model_10hz = Traj2DLSTM()
    model_10hz.load_state_dict(torch.load("traj2d_lstm.pt", map_location="cpu", weights_only=True))
    model_10hz.eval()
    
    # Train / load 30 Hz model (traj2d_lstm_30hz.pt)
    model_30hz = train_30hz_synthetic_lstm()
    
    track_ids = [1, 132] # Small drone (1) and Large drone (132)
    
    results = []
    
    for tid in track_ids:
        t_df = df[df['track_id'] == tid].sort_values('frame')
        name = "Track 1 (Small Drone)" if tid == 1 else "Track 132 (Large Drone)"
        print(f"\n=======================================================")
        print(f"EVALUATING: {name} ({len(t_df)} frames)")
        print(f"=======================================================")
        
        # Setup A: Downsample video to 10 Hz (step=3) with 10 Hz model
        res_10hz = evaluate_on_track(t_df, model_10hz, setup_name="Setup A (10 Hz Resampled)",
                                     downsample_step=3, non_overlapping=True)
        if res_10hz:
            res_10hz['track_id'] = tid
            res_10hz['track_name'] = name
            results.append(res_10hz)
            print(f"\n[Setup A - 10 Hz Video Resampling, Non-Overlapping Windows: {res_10hz['windows']}]")
            print(f"  Motion Scale (S_track): {res_10hz['motion_scale']:.2f} px/step")
            print(f"  Stay-Still Baseline: ADE = {res_10hz['still_ade']:.2f} px {res_10hz['still_ade_ci']} | Norm ADE = {res_10hz['still_norm_ade']:.2f}x")
            print(f"  Constant Velocity:   ADE = {res_10hz['cv_ade']:.2f} px {res_10hz['cv_ade_ci']} | Norm ADE = {res_10hz['cv_norm_ade']:.2f}x | Heading Acc = {res_10hz['cv_heading_acc']:.1f}%")
            print(f"  2D LSTM (10 Hz):     ADE = {res_10hz['lstm_ade']:.2f} px {res_10hz['lstm_ade_ci']} | Norm ADE = {res_10hz['lstm_norm_ade']:.2f}x | Heading Acc = {res_10hz['lstm_heading_acc']:.1f}%")
            print(f"  Heading Majority Baseline: {res_10hz['majority_heading_acc']:.1f}% (Counts: {res_10hz['heading_counts']})")
        else:
            print(f"[Setup A] Track {tid} had insufficient frames for non-overlapping 10 Hz evaluation.")
            
        # Setup B: Native 30 Hz Video (step=1) with 30 Hz retrained model
        res_30hz = evaluate_on_track(t_df, model_30hz, setup_name="Setup B (Native 30 Hz)",
                                     downsample_step=1, non_overlapping=True)
        if res_30hz:
            res_30hz['track_id'] = tid
            res_30hz['track_name'] = name
            results.append(res_30hz)
            print(f"\n[Setup B - Native 30 Hz Video, Non-Overlapping Windows: {res_30hz['windows']}]")
            print(f"  Motion Scale (S_track): {res_30hz['motion_scale']:.2f} px/step")
            print(f"  Stay-Still Baseline: ADE = {res_30hz['still_ade']:.2f} px {res_30hz['still_ade_ci']} | Norm ADE = {res_30hz['still_norm_ade']:.2f}x")
            print(f"  Constant Velocity:   ADE = {res_30hz['cv_ade']:.2f} px {res_30hz['cv_ade_ci']} | Norm ADE = {res_30hz['cv_norm_ade']:.2f}x | Heading Acc = {res_30hz['cv_heading_acc']:.1f}%")
            print(f"  2D LSTM (30 Hz):     ADE = {res_30hz['lstm_ade']:.2f} px {res_30hz['lstm_ade_ci']} | Norm ADE = {res_30hz['lstm_norm_ade']:.2f}x | Heading Acc = {res_30hz['lstm_heading_acc']:.1f}%")
            print(f"  Heading Majority Baseline: {res_30hz['majority_heading_acc']:.1f}% (Counts: {res_30hz['heading_counts']})")
            
    # Output comparison table
    print("\n" + "="*95)
    print("PREDICTION BENCHMARK TABLE (NORMALISED PER TRACK - NON-OVERLAPPING WINDOWS):")
    print("="*95)
    table_rows = []
    for r in results:
        table_rows.append({
            'Track': r['track_name'],
            'Setup': r['setup'],
            'Windows': r['windows'],
            'Scale (px)': f"{r['motion_scale']:.2f}",
            'StayStill NormADE': f"{r['still_norm_ade']:.2f}x",
            'ConstVel NormADE': f"{r['cv_norm_ade']:.2f}x",
            'LSTM NormADE': f"{r['lstm_norm_ade']:.2f}x",
            'ConstVel ADE (px)': f"{r['cv_ade']:.2f}",
            'LSTM ADE (px)': f"{r['lstm_ade']:.2f}",
            'CV Heading Acc': f"{r['cv_heading_acc']:.1f}%",
            'LSTM Heading Acc': f"{r['lstm_heading_acc']:.1f}%",
            'Maj Baseline': f"{r['majority_heading_acc']:.1f}%"
        })
    df_tab = pd.DataFrame(table_rows)
    print(df_tab.to_string(index=False))
    print("="*95 + "\n")
    df_tab.to_csv("prediction_benchmark_rigorous.csv", index=False)
    print("Saved rigorous prediction table to prediction_benchmark_rigorous.csv\n")

if __name__ == "__main__":
    main()
