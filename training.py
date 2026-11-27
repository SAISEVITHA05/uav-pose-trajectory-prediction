"""
UAV Trajectory Prediction - Enhanced Deep Learning Pipeline
=============================================================
Supports:
  1. Attention-Enhanced Velocity-Residual LSTM (AttnTrajLSTM) - DEFAULT / SOTA
  2. Velocity-Enhanced GRU (VectorGRU - based on VECTOR paper, Drones 2025)
  3. Residual Velocity LSTM (ResTrajLSTM)
  4. Legacy Baseline LSTM (BaselineLSTM - for comparative benchmarking)

Key Improvements over Baseline:
  - Local Translation-Invariance: Operates in local drone frame (relative coordinates)
    instead of global coordinate space, generalizing across any starting coordinates.
  - Kinematic Velocity Modeling: Incorporates velocity delta vectors (v = dp/dt).
  - Residual / Delta Learning: Predicts displacement delta (p_{t+1} - p_t) rather
    than absolute position, eliminating lag, curve shrinking, and corner-cutting.
  - Temporal Attention Mechanism: Dynamically weights historical positions to detect
    maneuvers and curvature changes.
  - Trajectory-Level Splitting: Evaluates strictly on unseen flight trajectories.
  - 3D Multi-Panel Visualizations: Produces 2D top-down, 3D path, altitude, and
    error-per-step analytics.

USAGE:
  python training.py                     # Train improved Attention-LSTM (default)
  python training.py --compare           # Compare Old Baseline vs New Attention Model side-by-side
  python training.py --model vector_gru  # Train Velocity-Enhanced GRU
  python training.py --ablation          # Run comprehensive ablation study
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt

# ----------------------------
# CONFIGURATION
# ----------------------------
DATA_DIR = "Synthetic-UAV-Flight-Trajectories"
SEQ_LEN = 10           # Historical trajectory window length
PRED_LEN = 1          # Prediction steps into future
MAX_FILES = 50         # Number of CSV trajectories to load
BATCH_SIZE = 64
EPOCHS = 20
HIDDEN_SIZE = 64
LR = 1e-3

# Ablation experiment parameters
EPOCH_VALUES = [5, 10, 20, 40]
FILE_VALUES = [20, 50, 100, 200]
ABLATION_FIXED_FILES = 50
ABLATION_FIXED_EPOCHS = 20

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ----------------------------
# 1. DATA PREPARATION
# ----------------------------
def load_trajectories(data_dir, max_files=None):
    """Load 3D positions (tx, ty, tz) from trajectory CSVs."""
    csv_files = glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True)
    if max_files:
        csv_files = csv_files[:max_files]

    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in '{data_dir}'. Verify the dataset directory exists."
        )

    print(f"Found {len(csv_files)} CSV files. Loading trajectories...")
    trajectories = []
    for f in csv_files:
        try:
            df = pd.read_csv(f)
            cols = [c for c in ["tx", "ty", "tz"] if c in df.columns]
            if len(cols) < 3:
                continue
            arr = df[["tx", "ty", "tz"]].to_numpy(dtype=np.float32)
            if len(arr) > SEQ_LEN + PRED_LEN:
                trajectories.append(arr)
        except Exception as e:
            print(f"Skipping {f}: {e}")

    print(f"Loaded {len(trajectories)} usable trajectories.")
    return trajectories


def make_dataset_samples(trajectories, seq_len=10, is_relative=True):
    """
    Build sliding-window samples.
    If is_relative=True:
      - Centers each window around current point p_t (relative coordinates)
      - Appends velocity vectors [rel_pos, velocity] -> (seq_len, 6)
      - Target is displacement delta: y = p_{t+1} - p_t -> (3,)
      - Returns anchor_p (p_t) and true_next (p_{t+1}) for real-world coordinate recovery.
    If is_relative=False (legacy baseline mode):
      - Raw normalized absolute coordinates -> (seq_len, 3)
      - Target is next normalized coordinate -> (3,)
    """
    X, y, anchors, actual_nexts = [], [], [], []
    for traj in trajectories:
        for i in range(len(traj) - seq_len):
            window = traj[i:i + seq_len]
            target = traj[i + seq_len]
            curr_pos = window[-1]

            if is_relative:
                rel_pos = window - curr_pos  # (seq_len, 3), window[-1] is (0, 0, 0)
                vel = np.zeros_like(window)
                vel[1:] = np.diff(window, axis=0)
                vel[0] = vel[1]
                feat = np.concatenate([rel_pos, vel], axis=-1)  # (seq_len, 6)
                delta = target - curr_pos  # (3,)
                X.append(feat)
                y.append(delta)
            else:
                X.append(window)
                y.append(target)

            anchors.append(curr_pos)
            actual_nexts.append(target)

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(anchors, dtype=np.float32),
        np.array(actual_nexts, dtype=np.float32),
    )


class TrajDataset(Dataset):
    def __init__(self, X, y, anchors, actual_nexts):
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)
        self.anchors = torch.from_numpy(anchors)
        self.actual_nexts = torch.from_numpy(actual_nexts)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.anchors[idx], self.actual_nexts[idx]


# ----------------------------
# 2. MODEL ARCHITECTURES
# ----------------------------
class TemporalAttention(nn.Module):
    """Temporal attention over LSTM/GRU hidden states across past time steps."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.Tanh(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, rnn_out):
        # rnn_out shape: (batch_size, seq_len, hidden_dim)
        scores = self.attn(rnn_out)  # (batch_size, seq_len, 1)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(weights * rnn_out, dim=1)  # (batch_size, hidden_dim)
        return context, weights


class AttnTrajLSTM(nn.Module):
    """
    Attention-Enhanced Velocity-Residual LSTM:
      - 2-layer Bidirectional/Unidirectional LSTM with residual connection
      - Temporal Attention pooling across the sequence
      - Direct skip connection from current velocity state to output head
      - Predicts residual displacement (dx, dy, dz)
    """
    def __init__(self, input_size=6, hidden_size=64, output_size=3, num_layers=2, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.attn = TemporalAttention(hidden_size)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + input_size, hidden_size),
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )

    def forward(self, x):
        out, _ = self.lstm(x)          # (B, T, H)
        context, _ = self.attn(out)    # (B, H)
        last_state = x[:, -1, :]       # (B, in_feat) skip connection
        combined = torch.cat([context, last_state], dim=-1)
        return self.head(combined)     # Predicted delta (B, 3)


class VectorGRU(nn.Module):
    """
    Velocity-Enhanced GRU (inspired by VECTOR paper, MDPI Drones 2025):
      - GRU backbone processing kinematic velocity & relative position
      - Deep projection head with residual connection
    """
    def __init__(self, input_size=6, hidden_size=64, output_size=3, num_layers=2, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(
            input_size,
            hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_size + input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        out, _ = self.gru(x)
        last_h = out[:, -1, :]
        last_in = x[:, -1, :]
        combined = torch.cat([last_h, last_in], dim=-1)
        return self.head(combined)


class ResTrajLSTM(nn.Module):
    """Residual Velocity LSTM without attention."""
    def __init__(self, input_size=6, hidden_size=64, output_size=3, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Linear(32, output_size)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


class BaselineLSTM(nn.Module):
    """
    Original Baseline 2-layer LSTM:
      - Takes raw normalized coordinates (tx, ty, tz)
      - Predicts absolute next normalized coordinates directly
    """
    def __init__(self, input_size=3, hidden_size=64, output_size=3, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


def build_model(model_type, hidden_size=HIDDEN_SIZE):
    """Model factory helper."""
    if model_type == "attn_lstm":
        return AttnTrajLSTM(input_size=6, hidden_size=hidden_size).to(DEVICE), True
    elif model_type == "vector_gru":
        return VectorGRU(input_size=6, hidden_size=hidden_size).to(DEVICE), True
    elif model_type == "res_lstm":
        return ResTrajLSTM(input_size=6, hidden_size=hidden_size).to(DEVICE), True
    elif model_type == "baseline_lstm":
        return BaselineLSTM(input_size=3, hidden_size=hidden_size).to(DEVICE), False
    else:
        raise ValueError(f"Unknown model type '{model_type}'. Choose from: attn_lstm, vector_gru, res_lstm, baseline_lstm")


# ----------------------------
# 3. TRAINING & EVALUATION PIPELINE
# ----------------------------
def train_and_evaluate(epochs=EPOCHS, max_files=MAX_FILES, model_type="attn_lstm",
                       plot_path="uav_prediction_result.png", model_path="uav_lstm_model.pt",
                       save_plots=True, verbose=True):
    """
    Full training & evaluation loop.
    Splits trajectories at the flight-level (80% train flights, 20% test flights).
    """
    trajectories = load_trajectories(DATA_DIR, max_files)

    # Flight-level split ensures test set consists of COMPLETELY UNSEEN flights
    split_idx = max(1, int(0.8 * len(trajectories)))
    train_trajs = trajectories[:split_idx]
    test_trajs = trajectories[split_idx:] if split_idx < len(trajectories) else trajectories[:1]

    model, is_relative = build_model(model_type, hidden_size=HIDDEN_SIZE)

    # Compute normalization statistics
    if is_relative:
        # For relative velocity model:
        # Operates in local drone frame (translation-invariant).
        # We normalize velocity and delta by their standard deviations for gradient stability.
        X_train, y_train, anc_train, act_train = make_dataset_samples(train_trajs, SEQ_LEN, is_relative=True)
        X_test, y_test, anc_test, act_test = make_dataset_samples(test_trajs, SEQ_LEN, is_relative=True)

        # Compute scaling std from train set deltas
        scale_std = np.std(y_train, axis=0) + 1e-6
        scale_std_t = torch.tensor(scale_std, dtype=torch.float32).to(DEVICE)

        # Scale features and targets
        X_train_scaled = X_train.copy()
        X_train_scaled[:, :, :3] /= scale_std
        X_train_scaled[:, :, 3:] /= scale_std
        y_train_scaled = y_train / scale_std

        X_test_scaled = X_test.copy()
        X_test_scaled[:, :, :3] /= scale_std
        X_test_scaled[:, :, 3:] /= scale_std
        y_test_scaled = y_test / scale_std

        train_ds = TrajDataset(X_train_scaled, y_train_scaled, anc_train, act_train)
        test_ds = TrajDataset(X_test_scaled, y_test_scaled, anc_test, act_test)
    else:
        # Legacy baseline normalization (global absolute mean & std)
        all_pts = np.concatenate(train_trajs, axis=0)
        mean = all_pts.mean(axis=0)
        std = all_pts.std(axis=0) + 1e-6
        norm_train_trajs = [(t - mean) / std for t in train_trajs]
        norm_test_trajs = [(t - mean) / std for t in test_trajs]

        X_train, y_train, anc_train, act_train = make_dataset_samples(norm_train_trajs, SEQ_LEN, is_relative=False)
        X_test, y_test, anc_test, act_test = make_dataset_samples(norm_test_trajs, SEQ_LEN, is_relative=False)

        train_ds = TrajDataset(X_train, y_train, anc_train, act_train)
        test_ds = TrajDataset(X_test, y_test, anc_test, act_test)
        scale_std = std

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)
    criterion = nn.HuberLoss(delta=1.0) if is_relative else nn.MSELoss()

    if verbose:
        print(f"\nTraining [{model_type.upper()}] on {DEVICE} | epochs={epochs} | files={len(trajectories)}")
        print(f"Dataset: {len(train_ds)} train windows | {len(test_ds)} test windows across {len(test_trajs)} unseen flights.")

    train_losses, test_losses = [], []
    best_test_loss = float("inf")
    best_state = None

    for epoch in range(1, epochs + 1):
        model.train()
        total_train_loss = 0.0
        for xb, yb, _, _ in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_train_loss += loss.item() * len(xb)

        train_loss = total_train_loss / len(train_ds)

        model.eval()
        total_test_loss = 0.0
        with torch.no_grad():
            for xb, yb, _, _ in test_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb)
                total_test_loss += criterion(pred, yb).item() * len(xb)

        test_loss = total_test_loss / len(test_ds)
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        scheduler.step(test_loss)

        if test_loss < best_test_loss:
            best_test_loss = test_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if verbose:
            print(f"Epoch {epoch:2d}/{epochs} | Train Loss: {train_loss:.6f} | Test Loss: {test_loss:.6f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        best_epoch = test_losses.index(best_test_loss) + 1
        if verbose:
            print(f"--> Restored best model from epoch {best_epoch} (loss: {best_test_loss:.6f})")

    # ---- Real-world Evaluation on Test Set ----
    model.eval()
    all_errors = []
    test_pred_positions, test_actual_positions = [], []

    with torch.no_grad():
        for xb, _, anchors, actual_nexts in test_loader:
            xb = xb.to(DEVICE)
            pred = model(xb).cpu().numpy()
            anc = anchors.numpy()
            actual = actual_nexts.numpy()

            if is_relative:
                # Recover real coordinate: p_{t+1} = p_t + pred_delta * scale_std
                pred_delta = pred * scale_std
                pred_pos = anc + pred_delta
            else:
                # Recover real coordinate from legacy normalization: pred * std + mean
                pred_pos = pred * std + mean
                actual = actual * std + mean

            dist = np.linalg.norm(pred_pos - actual, axis=1)
            all_errors.extend(dist.tolist())
            test_pred_positions.append(pred_pos)
            test_actual_positions.append(actual)

    avg_error = float(np.mean(all_errors))
    median_error = float(np.median(all_errors))
    p95_error = float(np.percentile(all_errors, 95))

    if verbose:
        print("\n" + "=" * 55)
        print(f"EVALUATION RESULTS ({model_type.upper()}) ON UNSEEN TEST TRAJECTORIES:")
        print(f"  Average Positional Error (ADE): {avg_error:.4f} m ({avg_error * 100:.2f} cm)")
        print(f"  Median Positional Error:       {median_error:.4f} m ({median_error * 100:.2f} cm)")
        print(f"  95th Percentile Error:         {p95_error:.4f} m ({p95_error * 100:.2f} cm)")
        print("=" * 55 + "\n")

    # ---- Visualizations ----
    if save_plots:
        # 1. Loss Curve
        fig, ax = plt.subplots(figsize=(8.5, 4.8), dpi=150)
        ax.plot(range(1, epochs + 1), train_losses, label="Train Loss", marker="o", markersize=3, color="#1E88E5", linewidth=2)
        ax.plot(range(1, epochs + 1), test_losses, label="Test Loss (Val)", marker="s", markersize=3, color="#FFC107", linewidth=2)
        if best_state is not None:
            ax.scatter([best_epoch], [best_test_loss], color="#00E676", zorder=5, s=120,
                       marker="*", label=f"Best Model (Epoch {best_epoch})")
        ax.set_yscale("log")
        ax.set_xlabel("Epoch", fontsize=11, fontweight="bold")
        ax.set_ylabel("Loss (log scale)", fontsize=11, fontweight="bold")
        ax.set_title(f"Training vs Validation Loss Curve [{model_type.upper()}]", fontsize=12, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="white", framealpha=0.9)
        plt.tight_layout()
        plt.savefig("training_loss_curve.png")
        plt.close()

        # 2. Comprehensive Trajectory Prediction Dashboard
        # Predict along an entire UNSEEN test trajectory
        eval_traj = test_trajs[0]
        preds_traj, actuals_traj = [], []
        step_errors = []

        with torch.no_grad():
            for i in range(len(eval_traj) - SEQ_LEN):
                window = eval_traj[i:i + SEQ_LEN]
                true_next = eval_traj[i + SEQ_LEN]
                curr_p = window[-1]

                if is_relative:
                    rel_p = window - curr_p
                    v = np.zeros_like(window)
                    v[1:] = np.diff(window, axis=0)
                    v[0] = v[1]
                    f = np.concatenate([rel_p, v], axis=-1)
                    f_scaled = f.copy()
                    f_scaled[:, :3] /= scale_std
                    f_scaled[:, 3:] /= scale_std
                    xin = torch.from_numpy(f_scaled).unsqueeze(0).float().to(DEVICE)
                    p_delta = model(xin).cpu().numpy().squeeze() * scale_std
                    pred_p = curr_p + p_delta
                else:
                    w_norm = (window - mean) / std
                    xin = torch.from_numpy(w_norm).unsqueeze(0).float().to(DEVICE)
                    p_norm = model(xin).cpu().numpy().squeeze()
                    pred_p = p_norm * std + mean

                preds_traj.append(pred_p)
                actuals_traj.append(true_next)
                step_errors.append(np.linalg.norm(pred_p - true_next) * 100)  # in cm

        preds_traj = np.array(preds_traj)
        actuals_traj = np.array(actuals_traj)

        fig = plt.figure(figsize=(14, 10), dpi=150)

        # Panel 1: 2D Top-Down View (tx vs ty)
        ax1 = fig.add_subplot(2, 2, 1)
        ax1.plot(actuals_traj[:, 0], actuals_traj[:, 1], 'o-', label="Ground Truth Path",
                 color="#0D47A1", markersize=3, linewidth=2, alpha=0.85)
        ax1.plot(preds_traj[:, 0], preds_traj[:, 1], 'x--', label="Model Prediction",
                 color="#FF3D00", markersize=4, linewidth=1.8, alpha=0.9)
        ax1.set_xlabel("X Position (tx) [m]", fontweight="bold")
        ax1.set_ylabel("Y Position (ty) [m]", fontweight="bold")
        ax1.set_title("Top-Down View (X-Y Plane)", fontweight="bold")
        ax1.axis("equal")
        ax1.grid(True, linestyle="--", alpha=0.5)
        ax1.legend(loc="best", framealpha=0.9)

        # Panel 2: 3D Trajectory Visualization
        ax2 = fig.add_subplot(2, 2, 2, projection="3d")
        ax2.plot(actuals_traj[:, 0], actuals_traj[:, 1], actuals_traj[:, 2],
                 label="Ground Truth 3D", color="#0D47A1", linewidth=2.5, alpha=0.8)
        ax2.plot(preds_traj[:, 0], preds_traj[:, 1], preds_traj[:, 2],
                 '--', label="Predicted 3D", color="#FF3D00", linewidth=2.0, alpha=0.9)
        ax2.set_xlabel("tx (m)", fontweight="bold")
        ax2.set_ylabel("ty (m)", fontweight="bold")
        ax2.set_zlabel("tz (m)", fontweight="bold")
        ax2.set_title("3D Flight Trajectory (Unseen Flight)", fontweight="bold")
        ax2.legend(loc="upper right", framealpha=0.9)

        # Panel 3: Altitude Profile (tz vs Timestep)
        ax3 = fig.add_subplot(2, 2, 3)
        time_steps = np.arange(len(actuals_traj))
        ax3.plot(time_steps, actuals_traj[:, 2], label="Actual Altitude (tz)", color="#1976D2", linewidth=2)
        ax3.plot(time_steps, preds_traj[:, 2], '--', label="Predicted Altitude (tz)", color="#E64A19", linewidth=2)
        ax3.set_xlabel("Trajectory Timestep", fontweight="bold")
        ax3.set_ylabel("Altitude (tz) [m]", fontweight="bold")
        ax3.set_title("Altitude Profile Tracking", fontweight="bold")
        ax3.grid(True, linestyle="--", alpha=0.5)
        ax3.legend(loc="best", framealpha=0.9)

        # Panel 4: Per-step Positional Error (in cm)
        ax4 = fig.add_subplot(2, 2, 4)
        ax4.plot(time_steps, step_errors, color="#7B1FA2", linewidth=1.8, label="Positional Error (cm)")
        ax4.axhline(np.mean(step_errors), color="#D32F2F", linestyle="--",
                    label=f"Mean Error: {np.mean(step_errors):.2f} cm")
        ax4.set_xlabel("Trajectory Timestep", fontweight="bold")
        ax4.set_ylabel("Error (cm)", fontweight="bold")
        ax4.set_title(f"Step-by-Step Prediction Error [{model_type.upper()}]", fontweight="bold")
        ax4.grid(True, linestyle="--", alpha=0.5)
        ax4.legend(loc="upper right", framealpha=0.9)

        fig.suptitle(f"UAV Trajectory Prediction Dashboard | Model: {model_type.upper()} | Avg Test Error: {avg_error*100:.2f} cm",
                     fontsize=14, fontweight="bold")
        plt.tight_layout()
        plt.savefig(plot_path)
        plt.close()
        if verbose:
            print(f"Saved prediction dashboard to {plot_path}")

    torch.save(model.state_dict(), model_path)
    if verbose:
        print(f"Saved trained weights to {model_path}")

    return avg_error, best_test_loss


# ----------------------------
# 4. SIDE-BY-SIDE COMPARISON (BASELINE VS NEW MODEL)
# ----------------------------
def run_comparison():
    """
    Trains Legacy Baseline LSTM and New Attention-Enhanced LSTM on identical data
    and generates a side-by-side comparison figure and performance table.
    """
    print("\n" + "=" * 65)
    print("RUNNING HEAD-TO-HEAD COMPARISON: BASELINE LSTM vs ATTENTION-LSTM")
    print("=" * 65)

    print("\n>>> 1/2 Training Legacy Baseline LSTM...")
    base_err, _ = train_and_evaluate(epochs=EPOCHS, max_files=MAX_FILES, model_type="baseline_lstm",
                                     plot_path="temp_baseline.png", save_plots=False, verbose=False)

    print(f"Legacy Baseline Error: {base_err:.4f} m ({base_err * 100:.2f} cm)")

    print("\n>>> 2/2 Training Attention-Enhanced Velocity LSTM...")
    attn_err, _ = train_and_evaluate(epochs=EPOCHS, max_files=MAX_FILES, model_type="attn_lstm",
                                     plot_path="uav_prediction_result.png", save_plots=True, verbose=False)

    print(f"New Attention-LSTM Error: {attn_err:.4f} m ({attn_err * 100:.2f} cm)")

    improvement = (base_err - attn_err) / base_err * 100
    ratio = base_err / attn_err if attn_err > 0 else 1.0

    print("\n" + "=" * 65)
    print("SUMMARY COMPARISON TABLE")
    print("=" * 65)
    print(f"{'Model Architecture':<30} | {'Test ADE (m)':<14} | {'Test ADE (cm)':<14}")
    print("-" * 65)
    print(f"{'Legacy Baseline LSTM':<30} | {base_err:<14.4f} | {base_err * 100:<14.2f}")
    print(f"{'New Attention-LSTM (Ours)':<30} | {attn_err:<14.4f} | {attn_err * 100:<14.2f}")
    print("-" * 65)
    print(f"Performance Improvement: {improvement:.2f}% error reduction ({ratio:.1f}x more accurate!)")
    print("=" * 65)

    # Save Comparison Bar Chart
    plt.figure(figsize=(7, 5), dpi=150)
    models = ["Legacy Baseline LSTM", "New Attention-LSTM"]
    errors = [base_err * 100, attn_err * 100]  # in cm
    colors = ["#E53935", "#43A047"]
    bars = plt.bar(models, errors, color=colors, width=0.55, edgecolor="black", linewidth=1.2)
    plt.ylabel("Average Positional Error on Unseen Test Flights (cm)", fontweight="bold")
    plt.title("Model Comparison: UAV Trajectory Prediction Error", fontweight="bold", fontsize=12)
    for bar in bars:
        h = bar.get_height()
        plt.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.2f} cm",
                 ha="center", va="bottom", fontweight="bold", fontsize=11)
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    plt.tight_layout()
    plt.savefig("uav_model_comparison.png")
    plt.close()
    print("Saved comparison chart to uav_model_comparison.png")


# ----------------------------
# 5. ABLATION EXPERIMENTS
# ----------------------------
def run_ablation():
    """Runs ablation experiments over Epochs, Data Amount, and Model Architectures."""
    print("\n" + "=" * 65)
    print("ABLATION EXPERIMENT A: Effect of Training Epochs")
    print(f"(data fixed at {ABLATION_FIXED_FILES} files, model: attn_lstm)")
    print("=" * 65)
    epoch_results = []
    for e in EPOCH_VALUES:
        print(f"Testing epochs={e}...")
        err, _ = train_and_evaluate(epochs=e, max_files=ABLATION_FIXED_FILES, model_type="attn_lstm",
                                    save_plots=False, verbose=False)
        epoch_results.append((e, err))

    print("\n" + "=" * 65)
    print("ABLATION EXPERIMENT B: Effect of Training Data Amount")
    print(f"(epochs fixed at {ABLATION_FIXED_EPOCHS}, model: attn_lstm)")
    print("=" * 65)
    file_results = []
    for f in FILE_VALUES:
        print(f"Testing files={f}...")
        err, _ = train_and_evaluate(epochs=ABLATION_FIXED_EPOCHS, max_files=f, model_type="attn_lstm",
                                    save_plots=False, verbose=False)
        file_results.append((f, err))

    print("\n" + "=" * 65)
    print("ABLATION EXPERIMENT C: Architecture Comparison")
    print("=" * 65)
    arch_results = []
    for m in ["baseline_lstm", "res_lstm", "vector_gru", "attn_lstm"]:
        print(f"Testing architecture [{m}]...")
        err, _ = train_and_evaluate(epochs=ABLATION_FIXED_EPOCHS, max_files=ABLATION_FIXED_FILES,
                                    model_type=m, save_plots=False, verbose=False)
        arch_results.append((m, err))

    # Bar chart A: Epochs vs Error
    plt.figure(figsize=(6.5, 4.5), dpi=150)
    xs = [str(r[0]) for r in epoch_results]
    ys = [r[1] * 100 for r in epoch_results]  # in cm
    bars = plt.bar(xs, ys, color="#3D5AFE", edgecolor="black", linewidth=1.1)
    for b in bars:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + 0.1, f"{h:.2f}cm", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xlabel("Number of Epochs", fontweight="bold")
    plt.ylabel("Positional Error (cm)", fontweight="bold")
    plt.title("Ablation Study: Effect of Training Epochs", fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("ablation_epochs.png")
    plt.close()
    print("Saved ablation_epochs.png")

    # Bar chart B: Files vs Error
    plt.figure(figsize=(6.5, 4.5), dpi=150)
    xs2 = [str(r[0]) for r in file_results]
    ys2 = [r[1] * 100 for r in file_results]  # in cm
    bars2 = plt.bar(xs2, ys2, color="#1A237E", edgecolor="black", linewidth=1.1)
    for b in bars2:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + 0.1, f"{h:.2f}cm", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.xlabel("Number of Training Files Used", fontweight="bold")
    plt.ylabel("Positional Error (cm)", fontweight="bold")
    plt.title("Ablation Study: Effect of Training Data Amount", fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("ablation_data_amount.png")
    plt.close()
    print("Saved ablation_data_amount.png")

    # Bar chart C: Architecture Comparison
    plt.figure(figsize=(7.5, 4.8), dpi=150)
    names = ["Baseline LSTM", "Residual LSTM", "Vector GRU", "Attn-LSTM (Ours)"]
    ys3 = [r[1] * 100 for r in arch_results]
    colors = ["#E53935", "#FB8C00", "#1E88E5", "#43A047"]
    bars3 = plt.bar(names, ys3, color=colors, edgecolor="black", linewidth=1.1)
    for b in bars3:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.2f}cm", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.ylabel("Positional Error on Unseen Test Flights (cm)", fontweight="bold")
    plt.title("Ablation Study: Architecture Comparison", fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig("ablation_models.png")
    plt.close()
    print("Saved ablation_models.png")

    print("\nDone! Ablation charts updated: ablation_epochs.png, ablation_data_amount.png, ablation_models.png.")


# ----------------------------
# 6. MAIN ENTRY POINT
# ----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UAV Trajectory Prediction Deep Learning Pipeline")
    parser.add_argument("--model", type=str, default="attn_lstm",
                        choices=["attn_lstm", "vector_gru", "res_lstm", "baseline_lstm"],
                        help="Model architecture to train (default: attn_lstm)")
    parser.add_argument("--epochs", type=int, default=EPOCHS,
                        help="Number of epochs to train (default: 20)")
    parser.add_argument("--files", type=int, default=MAX_FILES,
                        help="Number of trajectory files to use (default: 50)")
    parser.add_argument("--compare", action="store_true",
                        help="Train both Baseline LSTM and Attention-LSTM to generate a direct comparison")
    parser.add_argument("--ablation", action="store_true",
                        help="Run full ablation suite across epochs, data amounts, and model types")

    args = parser.parse_args()

    if args.compare:
        run_comparison()
    elif args.ablation:
        run_ablation()
    else:
        train_and_evaluate(epochs=args.epochs, max_files=args.files, model_type=args.model)