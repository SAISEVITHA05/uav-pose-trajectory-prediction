"""
predict_multi_v3.py
-------------------
Task 3 Prediction Fixes:
  1. Properly places tracks onto uniform 30 Hz frame grids (handling detector gaps
     in Track 132 via linear gap-filling so dt=1/30s is accurate; reports gap %).
  2. Compares three temporal regimes on identical tracks:
     - Mismatched Baseline: 10 Hz LSTM (traj2d_lstm.pt) run on raw 30 Hz video.
     - Setup A (Downsample Video): 10 Hz LSTM (traj2d_lstm.pt) on video resampled to 10 Hz (every 3rd frame).
     - Setup B (Retrain 30 Hz): 30 Hz LSTM (traj2d_lstm_30hz_cubic.pt, trained on cubic-interpolated
       30 Hz synthetic flights) evaluated on native 30 Hz video.
  3. Uses per-window motion_scale (matching training normalization) when querying LSTM,
     then normalizes final ADE/FDE by each track's own median step scale (S_track).
     Never averages raw pixels across Track 1 (small) and Track 132 (large).
  4. Reports Stay-Still, Constant Velocity, 2D LSTM, and Always-Majority-Class heading baseline
     using non-overlapping future horizons (stride=pred_len) and 1000-sample bootstrap 95% CIs.
"""

import os
import glob
import random
from collections import Counter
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
    Traj2DLSTM, build_features, determine_heading_label
)

SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def bootstrap_ci(data, n_boot=1000, ci=0.95):
    """Computes mean and 95% bootstrap confidence interval [low, high]."""
    arr = np.asarray(data, dtype=np.float64)
    if len(arr) == 0:
        return 0.0, (0.0, 0.0)
    if len(arr) == 1:
        val = float(arr[0])
        return val, (val, val)
    rng = np.random.default_rng(SEED)
    means = np.empty(n_boot, dtype=np.float64)
    n = len(arr)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        means[b] = arr[idx].mean()
    means.sort()
    lo = float(means[int((1.0 - ci) / 2.0 * n_boot)])
    hi = float(means[int((1.0 + ci) / 2.0 * n_boot) - 1])
    return float(arr.mean()), (lo, hi)

def train_or_load_30hz_lstm(data_dir="Synthetic-UAV-Flight-Trajectories", max_files=210, epochs=15):
    """Resamples 10 Hz synthetic flights to 30 Hz via cubic spline and trains 30 Hz 2D LSTM."""
    save_path = "traj2d_lstm_30hz_cubic.pt"
    if os.path.exists(save_path):
        print(f"[30Hz LSTM] Loading existing {save_path}")
        model = Traj2DLSTM()
        model.load_state_dict(torch.load(save_path, map_location="cpu", weights_only=True))
        model.eval()
        return model

    print(f"[30Hz LSTM] Training on synthetic flights cubically upsampled 10 Hz -> 30 Hz...")
    csvs = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    rng = random.Random(SEED)
    rng.shuffle(csvs)
    csvs = csvs[:max_files]

    trajs_30hz = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            if not {"tx", "ty"}.issubset(df.columns):
                continue
            arr = df[["tx", "ty"]].dropna().to_numpy(dtype=np.float32)
            if len(arr) < 20:
                continue
            t_orig = np.arange(len(arr), dtype=np.float64) * 0.1
            t_new = np.arange(0.0, t_orig[-1] + 1e-6, 1.0 / 30.0)
            fn = interp1d(t_orig, arr, axis=0, kind="cubic")
            trajs_30hz.append(fn(t_new).astype(np.float32))
        except Exception:
            continue

    n_tr = int(0.8 * len(trajs_30hz))
    train_trajs = trajs_30hz[:n_tr]
    val_trajs = trajs_30hz[n_tr:]

    def make_windows(t_list, stride=6, augment=False):
        p_list, f_list = [], []
        for tr in t_list:
            for i in range(0, len(tr) - 30 + 1, stride):
                past = tr[i:i + 20].copy()
                fut = tr[i + 20:i + 30].copy()
                ref = past[-1].copy()
                past -= ref
                fut -= ref
                scale = float(np.linalg.norm(past[1:] - past[:-1], axis=-1).mean()) + 1e-5
                past_n = past / scale
                fut_n = fut / scale
                if augment:
                    theta = random.uniform(0, 2 * np.pi)
                    c, s = np.cos(theta), np.sin(theta)
                    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
                    past_n = past_n @ rot.T
                    fut_n = fut_n @ rot.T
                p_list.append(past_n)
                f_list.append(fut_n)
        return np.asarray(p_list, np.float32), np.asarray(f_list, np.float32)

    P_tr, F_tr = make_windows(train_trajs, stride=6, augment=True)
    P_va, F_va = make_windows(val_trajs, stride=10, augment=False)
    X_tr = build_features(P_tr)
    X_va = build_features(P_va)

    loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(F_tr)),
                        batch_size=128, shuffle=True)
    model = Traj2DLSTM()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    crit = nn.SmoothL1Loss()

    best_val = float("inf")
    best_state = None
    for ep in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss = crit(model(xb), yb)
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(torch.from_numpy(X_va))
            val_loss = crit(val_pred, torch.from_numpy(F_va)).item()
            if val_loss < best_val:
                best_val = val_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
        if ep % 5 == 0 or ep == epochs:
            print(f"  Epoch {ep:2d}/{epochs} | val_loss={val_loss:.4f}")

    model.load_state_dict(best_state)
    torch.save(model.state_dict(), save_path)

    # Verify synthetic val ADE vs CV in normalized units
    with torch.no_grad():
        lstm_val = model(torch.from_numpy(X_va)).numpy()
    cv_vel = (P_va[:, -1] - P_va[:, -2])
    steps = np.arange(1, 11, dtype=np.float32)[None, :, None]
    cv_val = cv_vel[:, None, :] * steps
    still_val = np.zeros_like(F_va)

    ade_still = np.linalg.norm(still_val - F_va, axis=-1).mean()
    ade_cv = np.linalg.norm(cv_val - F_va, axis=-1).mean()
    ade_lstm = np.linalg.norm(lstm_val - F_va, axis=-1).mean()
    print(f"[30Hz Synthetic Val (Norm units)] StayStill={ade_still:.3f}, ConstVel={ade_cv:.3f}, 30Hz_LSTM={ade_lstm:.3f}")
    model.eval()
    return model

def to_uniform_grid(track_df):
    """Maps sparse tracker rows onto uniform 30 Hz frame grid via linear gap interpolation."""
    sub = track_df.sort_values("frame").drop_duplicates("frame")
    f_min = int(sub["frame"].min())
    f_max = int(sub["frame"].max())
    full_frames = np.arange(f_min, f_max + 1)
    obs_frames = sub["frame"].to_numpy()
    obs_x = sub["cx_stab"].to_numpy(dtype=np.float64)
    obs_y = sub["cy_stab"].to_numpy(dtype=np.float64)

    ux = np.interp(full_frames, obs_frames, obs_x).astype(np.float32)
    uy = np.interp(full_frames, obs_frames, obs_y).astype(np.float32)
    is_obs = np.isin(full_frames, obs_frames)
    pts = np.stack([ux, uy], axis=-1)
    obs_pct = 100.0 * is_obs.mean()
    return full_frames, pts, is_obs, obs_pct

def evaluate_setup(pts_uniform, is_obs_uniform, model, setup_label, step=1,
                   seq_len=20, pred_len=10, min_obs_ratio=0.5):
    """
    Evaluates StayStill, ConstantVelocity, and LSTM on uniform trajectory grid.
    step=3 selects every 3rd frame (10 Hz); step=1 uses native 30 Hz.
    stride=pred_len produces non-overlapping future prediction horizons.
    """
    pts = pts_uniform[::step].copy()
    obs = is_obs_uniform[::step].copy()
    n = len(pts)
    total_need = seq_len + pred_len
    if n < total_need:
        return None

    # Smooth with Savitzky-Golay (window=7, order=2)
    win = min(7, n if n % 2 == 1 else n - 1)
    if win >= 5:
        pts_sm = np.zeros_like(pts)
        pts_sm[:, 0] = savgol_filter(pts[:, 0], win, 2)
        pts_sm[:, 1] = savgol_filter(pts[:, 1], win, 2)
    else:
        pts_sm = pts.copy()

    # Per-track physical scale at this sample rate: median step displacement
    diffs = np.linalg.norm(pts_sm[1:] - pts_sm[:-1], axis=-1)
    s_track = float(np.median(diffs)) if len(diffs) > 0 else 1e-4
    s_track = max(s_track, 1e-4)

    still_ades, still_fdes = [], []
    cv_ades, cv_fdes = [], []
    lstm_ades, lstm_fdes = [], []
    h_true_list, h_cv_list, h_lstm_list = [], [], []

    for i in range(0, n - total_need + 1, pred_len):
        # Skip window if mostly interpolated
        if obs[i:i + total_need].mean() < min_obs_ratio:
            continue

        past = pts_sm[i:i + seq_len].copy()
        fut = pts_sm[i + seq_len:i + total_need].copy()
        p_last = past[-1].copy()

        # 1. Stay-Still Baseline
        pred_still = np.tile(p_last, (pred_len, 1))
        d_still = np.linalg.norm(pred_still - fut, axis=-1)
        still_ades.append(float(d_still.mean()))
        still_fdes.append(float(d_still[-1]))

        # 2. Constant Velocity Baseline
        vel = (past[-1] - past[-3]) / 2.0
        steps = np.arange(1, pred_len + 1, dtype=np.float32)[:, None]
        pred_cv = p_last + vel * steps
        d_cv = np.linalg.norm(pred_cv - fut, axis=-1)
        cv_ades.append(float(d_cv.mean()))
        cv_fdes.append(float(d_cv[-1]))

        # 3. 2D LSTM (using PER-WINDOW motion scale matching training!)
        win_scale = float(np.linalg.norm(past[1:] - past[:-1], axis=-1).mean()) + 1e-5
        past_norm = (past - p_last) / win_scale
        feat = build_features(past_norm[None, ...])
        with torch.no_grad():
            out_norm = model(torch.from_numpy(feat)).numpy()[0]
        pred_lstm = p_last + out_norm * win_scale
        d_lstm = np.linalg.norm(pred_lstm - fut, axis=-1)
        lstm_ades.append(float(d_lstm.mean()))
        lstm_fdes.append(float(d_lstm[-1]))

        # Heading accuracy
        v_init = past[-1] - past[-3]
        h_t, _ = determine_heading_label(v_init, fut[-1] - p_last)
        h_c, _ = determine_heading_label(v_init, pred_cv[-1] - p_last)
        h_l, _ = determine_heading_label(v_init, pred_lstm[-1] - p_last)
        h_true_list.append(h_t)
        h_cv_list.append(h_c)
        h_lstm_list.append(h_l)

    nw = len(cv_ades)
    if nw == 0:
        return None

    counts = Counter(h_true_list)
    maj_cls, maj_cnt = counts.most_common(1)[0]
    maj_acc = 100.0 * maj_cnt / nw
    cv_hacc = 100.0 * sum(a == b for a, b in zip(h_cv_list, h_true_list)) / nw
    lstm_hacc = 100.0 * sum(a == b for a, b in zip(h_lstm_list, h_true_list)) / nw

    st_ade, st_ci = bootstrap_ci(still_ades)
    cv_ade, cv_ci = bootstrap_ci(cv_ades)
    ls_ade, ls_ci = bootstrap_ci(lstm_ades)

    st_fde, _ = bootstrap_ci(still_fdes)
    cv_fde, _ = bootstrap_ci(cv_fdes)
    ls_fde, _ = bootstrap_ci(lstm_fdes)

    return {
        "Setup": setup_label,
        "Windows": nw,
        "S_track_px": s_track,
        "StayStill_ADE": st_ade,
        "StayStill_CI": st_ci,
        "StayStill_NormADE": st_ade / s_track,
        "StayStill_NormFDE": st_fde / s_track,
        "CV_ADE": cv_ade,
        "CV_CI": cv_ci,
        "CV_NormADE": cv_ade / s_track,
        "CV_NormFDE": cv_fde / s_track,
        "LSTM_ADE": ls_ade,
        "LSTM_CI": ls_ci,
        "LSTM_NormADE": ls_ade / s_track,
        "LSTM_NormFDE": ls_fde / s_track,
        "CV_HeadAcc": cv_hacc,
        "LSTM_HeadAcc": lstm_hacc,
        "Maj_HeadAcc": maj_acc,
        "Maj_Class": maj_cls,
        "Heading_Counts": dict(counts),
    }

def main():
    set_seed(SEED)
    print("\n=======================================================")
    print("TASK 3: PREDICTION SAMPLE RATE & BASELINES (v3)")
    print("=======================================================\n")

    df = pd.read_csv("tracks_stabilized.csv")
    model_10hz = Traj2DLSTM()
    model_10hz.load_state_dict(torch.load("traj2d_lstm.pt", map_location="cpu", weights_only=True))
    model_10hz.eval()

    model_30hz = train_or_load_30hz_lstm()

    rows = []
    for tid in [1, 132]:
        tname = "Track 1 (Small, ~23x32px)" if tid == 1 else "Track 132 (Large, ~281x166px)"
        t_df = df[df["track_id"] == tid]
        frames, pts, is_obs, obs_pct = to_uniform_grid(t_df)
        print(f"\n--- {tname} | Grid frames: {frames[0]}..{frames[-1]} (len={len(frames)}, observed={obs_pct:.1f}%) ---")

        setups = [
            ("Mismatched (10Hz LSTM @ 30Hz)", model_10hz, 1),
            ("Fix A (10Hz LSTM @ 10Hz every 3rd)", model_10hz, 3),
            ("Fix B (30Hz LSTM @ 30Hz native)", model_30hz, 1),
        ]

        for label, mdl, step in setups:
            res = evaluate_setup(pts, is_obs, mdl, label, step=step)
            if res is None:
                print(f"  {label}: insufficient frames (<30 steps at step={step})")
                continue
            print(f"  {label} | Windows={res['Windows']} | S_track={res['S_track_px']:.2f} px/step")
            print(f"    StayStill : ADE={res['StayStill_ADE']:.2f} px [{res['StayStill_CI'][0]:.2f}, {res['StayStill_CI'][1]:.2f}] | NormADE={res['StayStill_NormADE']:.2f}x | NormFDE={res['StayStill_NormFDE']:.2f}x")
            print(f"    ConstVel  : ADE={res['CV_ADE']:.2f} px [{res['CV_CI'][0]:.2f}, {res['CV_CI'][1]:.2f}] | NormADE={res['CV_NormADE']:.2f}x | NormFDE={res['CV_NormFDE']:.2f}x | HeadAcc={res['CV_HeadAcc']:.1f}%")
            print(f"    2D LSTM   : ADE={res['LSTM_ADE']:.2f} px [{res['LSTM_CI'][0]:.2f}, {res['LSTM_CI'][1]:.2f}] | NormADE={res['LSTM_NormADE']:.2f}x | NormFDE={res['LSTM_NormFDE']:.2f}x | HeadAcc={res['LSTM_HeadAcc']:.1f}%")
            print(f"    Heading Majority Baseline: {res['Maj_HeadAcc']:.1f}% ({res['Heading_Counts']})")

            rows.append({
                "Track": tname,
                "Setup": label,
                "Windows": res["Windows"],
                "Scale_px": round(res["S_track_px"], 2),
                "StayStill_NormADE": f"{res['StayStill_NormADE']:.2f}x",
                "CV_NormADE": f"{res['CV_NormADE']:.2f}x",
                "LSTM_NormADE": f"{res['LSTM_NormADE']:.2f}x",
                "StayStill_ADE_CI": f"{res['StayStill_ADE']:.2f} [{res['StayStill_CI'][0]:.2f},{res['StayStill_CI'][1]:.2f}]",
                "CV_ADE_CI": f"{res['CV_ADE']:.2f} [{res['CV_CI'][0]:.2f},{res['CV_CI'][1]:.2f}]",
                "LSTM_ADE_CI": f"{res['LSTM_ADE']:.2f} [{res['LSTM_CI'][0]:.2f},{res['LSTM_CI'][1]:.2f}]",
                "CV_HeadAcc": f"{res['CV_HeadAcc']:.1f}%",
                "LSTM_HeadAcc": f"{res['LSTM_HeadAcc']:.1f}%",
                "Maj_HeadAcc": f"{res['Maj_HeadAcc']:.1f}%",
            })

    out_df = pd.DataFrame(rows)
    print("\n=======================================================")
    print("CONSOLIDATED PER-TRACK PREDICTION TABLE (v3)")
    print("=======================================================")
    print(out_df.to_string(index=False))
    out_df.to_csv("prediction_benchmark_v3.csv", index=False)
    print("\nSaved to prediction_benchmark_v3.csv\n")

if __name__ == "__main__":
    main()
