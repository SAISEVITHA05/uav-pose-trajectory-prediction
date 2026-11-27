"""
traj2d_model.py: 2D Scale-Invariant Trajectory Prediction
==========================================================
Trained on Synthetic UAV trajectories using only 2D coordinates (tx, ty).
Key Properties:
  1. Scale-Invariant: Each trajectory window is normalized by its own motion scale.
  2. Rotation-Invariant: Data augmentation applies random 2D rotations (0 to 2pi).
  3. Video Coordinate Aware: Respects image y-axis pointing DOWNWARD when determining
     heading changes (Left / Right / Straight).
  4. Honest Baseline: Evaluated against Constant Velocity on both Synthetic Test Flights
     and Video Tracks from drone_video.mp4.
"""

import os
import glob
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from scipy.signal import savgol_filter
import cv2

DATA_DIR = "Synthetic-UAV-Flight-Trajectories"
MAX_FILES = 300
SEQ_LEN = 20
PRED_LEN = 10
STRIDE = 2
BATCH_SIZE = 128
EPOCHS = 15
LR = 2e-3
SEED = 42
DEVICE = torch.device("cpu")

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_2d_synthetic_data(data_dir=DATA_DIR, max_files=MAX_FILES, seed=SEED):
    csvs = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not csvs:
        raise FileNotFoundError(f"No CSVs found in {data_dir}")
    rng = random.Random(seed)
    rng.shuffle(csvs)
    if max_files:
        csvs = csvs[:max_files]
        
    trajs = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            if not {"tx", "ty"}.issubset(df.columns):
                continue
            arr = df[["tx", "ty"]].dropna().to_numpy(dtype=np.float32)
            if len(arr) >= SEQ_LEN + PRED_LEN + 1:
                trajs.append(arr)
        except Exception:
            pass
            
    print(f"[traj2d] Loaded {len(trajs)} usable flights from synthetic dataset.")
    return trajs

def split_by_file(trajs, train_frac=0.7, val_frac=0.15):
    n = len(trajs)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return trajs[:n_train], trajs[n_train:n_train + n_val], trajs[n_train + n_val:]

def extract_normalized_windows(trajs, seq_len=SEQ_LEN, pred_len=PRED_LEN, stride=STRIDE, augment=False):
    past_list, fut_list, scale_list = [], [], []
    
    for t in trajs:
        for i in range(0, len(t) - seq_len - pred_len + 1, stride):
            past = t[i:i + seq_len].copy()
            fut = t[i + seq_len:i + seq_len + pred_len].copy()
            
            # Origin at last seen point
            ref = past[-1].copy()
            past -= ref
            fut -= ref
            
            # Motion scale = mean displacement per step
            diffs = past[1:] - past[:-1]
            step_dists = np.linalg.norm(diffs, axis=-1)
            motion_scale = float(step_dists.mean()) + 1e-5
            
            past_norm = past / motion_scale
            fut_norm = fut / motion_scale
            
            if augment:
                # Random 2D rotation theta in [0, 2pi]
                theta = random.uniform(0, 2 * np.pi)
                cos_t, sin_t = np.cos(theta), np.sin(theta)
                rot_mat = np.array([[cos_t, -sin_t], [sin_t, cos_t]], dtype=np.float32)
                
                past_norm = past_norm @ rot_mat.T
                fut_norm = fut_norm @ rot_mat.T
                
                # Scale jitter
                jitter = random.uniform(0.85, 1.15)
                past_norm *= jitter
                fut_norm *= jitter
                
            past_list.append(past_norm)
            fut_list.append(fut_norm)
            scale_list.append(motion_scale)
            
    return np.asarray(past_list, np.float32), np.asarray(fut_list, np.float32), np.asarray(scale_list, np.float32)

def build_features(past_norm):
    """Input features: [x, y, vx, vy] normalized."""
    vel = np.zeros_like(past_norm)
    vel[:, 1:] = past_norm[:, 1:] - past_norm[:, :-1]
    return np.concatenate([past_norm, vel], axis=-1).astype(np.float32)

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

def compute_ade_fde(pred, true):
    """pred, true: (N, pred_len, 2)."""
    dist = np.linalg.norm(pred - true, axis=-1)
    ade = float(dist.mean())
    fde = float(dist[:, -1].mean())
    return ade, fde

def baseline_const_velocity(past_norm, pred_len=10):
    """Constant velocity extrapolation from last observed velocity."""
    v = past_norm[:, -1] - past_norm[:, -2]
    steps = np.arange(1, pred_len + 1, dtype=np.float32)[None, :, None]
    return v[:, None, :] * steps

def determine_heading_label(v_init, v_fut, threshold_deg=15.0):
    """
    Computes heading change in image coordinates (y DOWNWARD).
    theta = atan2(dy, dx).
    Delta theta = theta_fut - theta_init (wrapped to [-pi, pi]).
    Because image y increases downward:
      Positive delta theta corresponds to clockwise rotation (RIGHT turn on screen).
      Negative delta theta corresponds to counter-clockwise rotation (LEFT turn on screen).
    Threshold: 15 degrees (~0.262 rad).
    """
    angle_init = np.arctan2(v_init[1], v_init[0])
    angle_fut = np.arctan2(v_fut[1], v_fut[0])
    diff = (angle_fut - angle_init + np.pi) % (2 * np.pi) - np.pi
    thresh_rad = np.radians(threshold_deg)
    
    if diff > thresh_rad:
        return "RIGHT", diff
    elif diff < -thresh_rad:
        return "LEFT", diff
    else:
        return "STRAIGHT", diff

def train_model():
    set_seed(SEED)
    trajs = load_2d_synthetic_data()
    train_t, val_t, test_t = split_by_file(trajs)
    print(f"[traj2d] Split: {len(train_t)} train, {len(val_t)} val, {len(test_t)} test flights.")
    
    P_tr, F_tr, _ = extract_normalized_windows(train_t, augment=True)
    P_va, F_va, _ = extract_normalized_windows(val_t, augment=False)
    P_te, F_te, S_te = extract_normalized_windows(test_t, augment=False, stride=1)
    
    X_tr = build_features(P_tr)
    X_va = build_features(P_va)
    X_te = build_features(P_te)
    
    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(F_tr)),
        batch_size=BATCH_SIZE, shuffle=True
    )
    
    model = Traj2DLSTM().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss()
    
    print(f"[traj2d] Training 2D scale-invariant LSTM on {len(X_tr)} windows...")
    best_val_loss = float('inf')
    best_weights = None
    
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(xb)
            
        train_loss = total_loss / len(X_tr)
        
        model.eval()
        with torch.no_grad():
            va_preds = model(torch.from_numpy(X_va).to(DEVICE)).cpu().numpy()
            va_loss = float(criterion(torch.from_numpy(va_preds), torch.from_numpy(F_va)).item())
            
        if va_loss < best_val_loss:
            best_val_loss = va_loss
            best_weights = model.state_dict().copy()
            
        if epoch % 5 == 0 or epoch == EPOCHS:
            print(f"  Epoch {epoch:02d}/{EPOCHS:02d} | Train Loss: {train_loss:.4f} | Val Loss: {va_loss:.4f}")
            
    if best_weights:
        model.load_state_dict(best_weights)
    torch.save(model.state_dict(), "traj2d_lstm.pt")
    print("[traj2d] Model saved to traj2d_lstm.pt")
    
    # Evaluate on Synthetic Test flights
    model.eval()
    with torch.no_grad():
        te_preds_norm = model(torch.from_numpy(X_te).to(DEVICE)).cpu().numpy()
        
    cv_preds_norm = baseline_const_velocity(P_te)
    
    # Multiply back by motion scale to get real synthetic units (metres)
    te_preds_real = te_preds_norm * S_te[:, None, None]
    cv_preds_real = cv_preds_norm * S_te[:, None, None]
    F_te_real = F_te * S_te[:, None, None]
    
    cv_ade, cv_fde = compute_ade_fde(cv_preds_real, F_te_real)
    lstm_ade, lstm_fde = compute_ade_fde(te_preds_real, F_te_real)
    
    print("\n" + "="*55)
    print("SYNTHETIC TEST SET EVALUATION (2D Trajectories, Metres):")
    print(f"  Constant Velocity Baseline -> ADE: {cv_ade:.4f} m | FDE: {cv_fde:.4f} m")
    print(f"  2D Scale-Inv LSTM Model   -> ADE: {lstm_ade:.4f} m | FDE: {lstm_fde:.4f} m")
    print("="*55)
    
    return model

def evaluate_on_video_tracks(model=None, tracks_csv="tracks.csv", video_path="drone_video.mp4",
                             output_video="prediction_overlay.mp4"):
    print("\n--- EVALUATING PREDICTION ON VIDEO TRACKS ---")
    if not os.path.exists(tracks_csv):
        raise FileNotFoundError(f"{tracks_csv} not found.")
        
    df = pd.read_csv(tracks_csv)
    # Find main track (most common track_id != -1)
    valid_tracks = df[df['track_id'] != -1]
    if valid_tracks.empty:
        raise ValueError("No valid tracked drone found in tracks.csv.")
        
    main_id = valid_tracks['track_id'].value_counts().index[0]
    track_df = df[df['track_id'] == main_id].sort_values('frame').reset_index(drop=True)
    print(f"Selected main drone track ID {main_id} with {len(track_df)} detections.")
    
    raw_coords = track_df[['cx', 'cy']].to_numpy(dtype=np.float32)
    frames = track_df['frame'].to_numpy(dtype=np.int32)
    
    # 1. Smooth the track using Savitzky-Golay filter (window 7, poly 2)
    # This filters detector bounding-box jitter while preserving physical UAV flight curvature
    smooth_window = min(7, len(raw_coords) if len(raw_coords) % 2 != 0 else len(raw_coords) - 1)
    if smooth_window >= 5:
        smoothed_coords = savgol_filter(raw_coords, window_length=smooth_window, polyorder=2, axis=0)
        filter_name = f"Savitzky-Golay (window={smooth_window}, poly=2)"
    else:
        smoothed_coords = raw_coords
        filter_name = "Raw (insufficient frames for filter)"
    print(f"Applied trajectory smoother: {filter_name}")
    
    # 2. Extract windows of past 20 -> future 10
    total_points = len(smoothed_coords)
    if total_points < SEQ_LEN + PRED_LEN:
        print(f"Warning: Track length ({total_points}) is shorter than SEQ_LEN+PRED_LEN ({SEQ_LEN+PRED_LEN}).")
        return
        
    past_windows = []
    fut_windows = []
    scales = []
    window_meta = []
    
    for i in range(total_points - SEQ_LEN - PRED_LEN + 1):
        p_win = smoothed_coords[i:i + SEQ_LEN].copy()
        f_win = smoothed_coords[i + SEQ_LEN:i + SEQ_LEN + PRED_LEN].copy()
        
        ref = p_win[-1].copy()
        p_rel = p_win - ref
        f_rel = f_win - ref
        
        diffs = p_win[1:] - p_win[:-1]
        scale = float(np.linalg.norm(diffs, axis=-1).mean()) + 1e-4
        
        past_windows.append(p_rel / scale)
        fut_windows.append(f_rel)
        scales.append(scale)
        window_meta.append((i, frames[i + SEQ_LEN - 1], ref))
        
    P_vid = np.asarray(past_windows, np.float32)
    F_vid = np.asarray(fut_windows, np.float32)
    S_vid = np.asarray(scales, np.float32)
    
    # 3. Constant Velocity predictions (in pixels)
    v_last = (P_vid[:, -1] - P_vid[:, -2]) * S_vid[:, None] # pixels / step
    steps = np.arange(1, PRED_LEN + 1, dtype=np.float32)[None, :, None]
    cv_preds_pixels = v_last[:, None, :] * steps
    
    # 4. Learned 2D LSTM predictions (in pixels)
    if model is None and os.path.exists("traj2d_lstm.pt"):
        model = Traj2DLSTM()
        model.load_state_dict(torch.load("traj2d_lstm.pt", map_location=DEVICE))
        
    if model is not None:
        model.eval()
        X_vid = build_features(P_vid)
        with torch.no_grad():
            lstm_preds_norm = model(torch.from_numpy(X_vid).to(DEVICE)).cpu().numpy()
        lstm_preds_pixels = lstm_preds_norm * S_vid[:, None, None]
    else:
        lstm_preds_pixels = cv_preds_pixels.copy()
        
    # Errors (in pixels)
    cv_ade, cv_fde = compute_ade_fde(cv_preds_pixels, F_vid)
    lstm_ade, lstm_fde = compute_ade_fde(lstm_preds_pixels, F_vid)
    
    # Errors normalized by each window's motion scale
    cv_norm_ade = float((np.linalg.norm(cv_preds_pixels - F_vid, axis=-1).mean(axis=1) / S_vid).mean())
    lstm_norm_ade = float((np.linalg.norm(lstm_preds_pixels - F_vid, axis=-1).mean(axis=1) / S_vid).mean())
    
    # 5. Heading intent classification (Left / Right / Straight)
    # Check agreement between predicted heading change vs actual future tracker heading change
    correct_heading_cv = 0
    correct_heading_lstm = 0
    total_windows = len(P_vid)
    
    heading_labels = []
    
    for w in range(total_windows):
        ref = window_meta[w][2]
        # Initial velocity vector from past trajectory (e.g. last step)
        v_init = smoothed_coords[w + SEQ_LEN - 1] - smoothed_coords[w + SEQ_LEN - 3]
        
        # Ground truth future displacement vector over 10 steps
        v_true_fut = F_vid[w, -1]
        gt_label, gt_angle = determine_heading_label(v_init, v_true_fut, threshold_deg=12.0)
        
        # CV predicted future vector
        v_cv_fut = cv_preds_pixels[w, -1]
        cv_label, _ = determine_heading_label(v_init, v_cv_fut, threshold_deg=12.0)
        
        # LSTM predicted future vector
        v_lstm_fut = lstm_preds_pixels[w, -1]
        lstm_label, _ = determine_heading_label(v_init, v_lstm_fut, threshold_deg=12.0)
        
        if cv_label == gt_label:
            correct_heading_cv += 1
        if lstm_label == gt_label:
            correct_heading_lstm += 1
            
        heading_labels.append({
            'frame': window_meta[w][1],
            'gt': gt_label,
            'cv': cv_label,
            'lstm': lstm_label,
            'gt_angle_deg': np.degrees(gt_angle),
            'pred_fut_pixels': lstm_preds_pixels[w] + ref
        })
        
    acc_cv_heading = (correct_heading_cv / total_windows) * 100.0
    acc_lstm_heading = (correct_heading_lstm / total_windows) * 100.0
    
    print("\n" + "="*60)
    print("VIDEO TRAJECTORY PREDICTION EVALUATION RESULTS:")
    print("NOTE: 'Ground truth' is the subsequent tracker track, measuring agreement with tracker.")
    print(f"Evaluated on {total_windows} sliding windows (Seq: {SEQ_LEN} -> Pred: {PRED_LEN}).")
    print(f"Smoother: {filter_name}")
    print(f"  Baseline (Constant Velocity):")
    print(f"    ADE: {cv_ade:.2f} px  |  FDE: {cv_fde:.2f} px")
    print(f"    Normalized ADE (ratio to motion scale): {cv_norm_ade:.3f}x")
    print(f"    Heading Intent Accuracy (L/R/Straight): {acc_cv_heading:.1f}%")
    print(f"  Learned 2D Scale-Invariant LSTM:")
    print(f"    ADE: {lstm_ade:.2f} px  |  FDE: {lstm_fde:.2f} px")
    print(f"    Normalized ADE (ratio to motion scale): {lstm_norm_ade:.3f}x")
    print(f"    Heading Intent Accuracy (L/R/Straight): {acc_lstm_heading:.1f}%")
    print("="*60 + "\n")
    
    # 6. Generate prediction_overlay.mp4
    if os.path.exists(video_path):
        print(f"[Overlay] Generating {output_video} with predicted future trajectory...")
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w_vid = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h_vid = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out_v = cv2.VideoWriter(output_video, fourcc, fps, (w_vid, h_vid))
        
        # Map frame to predictions
        frame_to_pred = {h['frame']: h for h in heading_labels}
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            if frame_idx in frame_to_pred:
                info = frame_to_pred[frame_idx]
                pts = info['pred_fut_pixels'] # (10, 2)
                
                # Draw predicted future trajectory line (Cyan)
                for p in range(len(pts) - 1):
                    p1 = (int(pts[p][0]), int(pts[p][1]))
                    p2 = (int(pts[p + 1][0]), int(pts[p + 1][1]))
                    cv2.line(frame, p1, p2, (255, 255, 0), 3)
                    cv2.circle(frame, p2, 5, (0, 255, 255), -1)
                    
                # Draw heading badge
                intent = info['lstm']
                badge_color = (0, 255, 0) if intent == "STRAIGHT" else (0, 165, 255) if intent == "RIGHT" else (255, 0, 255)
                
                badge_text = f"INTENT: {intent} (GT: {info['gt']})"
                cv2.putText(frame, badge_text, (50, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.1, badge_color, 3)
                
            out_v.write(frame)
            frame_idx += 1
            
        cap.release()
        out_v.release()
        print(f"[Overlay] Saved {output_video} ({frame_idx} frames).")

    return {
        'cv_ade': cv_ade,
        'cv_fde': cv_fde,
        'cv_norm_ade': cv_norm_ade,
        'lstm_ade': lstm_ade,
        'lstm_fde': lstm_fde,
        'lstm_norm_ade': lstm_norm_ade,
        'acc_cv_heading': acc_cv_heading,
        'acc_lstm_heading': acc_lstm_heading,
        'filter': filter_name
    }

if __name__ == "__main__":
    model = train_model()
    evaluate_on_video_tracks(model)
