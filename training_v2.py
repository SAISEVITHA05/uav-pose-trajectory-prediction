"""
UAV Trajectory Prediction - LSTM v2 (improved baseline)
=======================================================
What changed compared to v1 (training.py):

 1. Predicts OFFSETS, not absolute positions.
    The model predicts "how far from the last seen point will the UAV be"
    instead of "where exactly in the world". This is much easier to learn.
 2. Predicts 10 steps into the future (not just 1).
    This is also the format a diffusion/generative model needs later.
 3. Gives the model velocity as an extra input (how fast it is moving).
 4. Train / validation / test split is done by FLIGHT FILE, not by window.
    So the test flights are completely unseen flights (fair test).
 5. Compares against simple baselines (stay still, constant velocity).
    If an LSTM can't beat "constant velocity", it isn't really learning much.
 6. Errors are reported in real units (same units as tx, ty, tz - metres),
    using ADE and FDE, the standard trajectory-prediction metrics.
 7. Early stopping + learning-rate scheduling + gradient clipping.
 8. The result plot uses a TEST flight (never seen in training).

HOW TO RUN (VS Code terminal, inside the BTP folder):
    python3 training_v2.py
"""

import os
import glob
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib
matplotlib.use("Agg")          # save figures to files, no pop-up window needed
import matplotlib.pyplot as plt

# ----------------------------------------------------------------------
# CONFIG  (edit these)
# ----------------------------------------------------------------------
DATA_DIR = "Synthetic-UAV-Flight-Trajectories"
MAX_FILES = 300       # random sample of flight files. None = use all (slow on CPU)
SEQ_LEN = 20          # how many past points the model sees
PRED_LEN = 10         # how many future points it predicts
STRIDE = 1            # window step. Use 2 or 3 to train faster
BATCH_SIZE = 128
EPOCHS = 40
PATIENCE = 6          # stop if validation does not improve for this many epochs
HIDDEN = 128
LAYERS = 2
DROPOUT = 0.1
LR = 2e-3
SEED = 42

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ----------------------------------------------------------------------
# 1. DATA
# ----------------------------------------------------------------------
def load_files(data_dir, max_files, seed):
    csvs = sorted(glob.glob(os.path.join(data_dir, "**", "*.csv"), recursive=True))
    if not csvs:
        raise FileNotFoundError(f"No CSV files under '{data_dir}'. Check DATA_DIR.")
    rng = random.Random(seed)
    rng.shuffle(csvs)
    if max_files:
        csvs = csvs[:max_files]

    trajs = []
    for f in csvs:
        try:
            df = pd.read_csv(f)
            if not {"tx", "ty", "tz"}.issubset(df.columns):
                continue
            arr = df[["tx", "ty", "tz"]].dropna().to_numpy(dtype=np.float32)
            if len(arr) >= SEQ_LEN + PRED_LEN + 1:
                trajs.append(arr)
        except Exception as e:
            print(f"Skipping {f}: {e}")
    print(f"Loaded {len(trajs)} usable flights (from {len(csvs)} files).")
    return trajs


def split_by_file(trajs, train_frac=0.7, val_frac=0.15):
    n = len(trajs)
    n_train = int(n * train_frac)
    n_val = int(n * val_frac)
    return trajs[:n_train], trajs[n_train:n_train + n_val], trajs[n_train + n_val:]


def make_windows(trajs, seq_len, pred_len, stride):
    """For every window: past positions and future positions, both expressed
    RELATIVE to the last observed point."""
    past_list, fut_list = [], []
    for t in trajs:
        for i in range(0, len(t) - seq_len - pred_len + 1, stride):
            past = t[i:i + seq_len]
            fut = t[i + seq_len:i + seq_len + pred_len]
            ref = past[-1]
            past_list.append(past - ref)
            fut_list.append(fut - ref)
    return np.asarray(past_list, np.float32), np.asarray(fut_list, np.float32)


def build_features(past_rel, pos_scale, vel_scale):
    """Per time-step input = [relative position (3), velocity (3)]."""
    vel = np.zeros_like(past_rel)
    vel[:, 1:] = past_rel[:, 1:] - past_rel[:, :-1]
    feats = np.concatenate([past_rel / pos_scale, vel / vel_scale], axis=-1)
    return feats.astype(np.float32)


# ----------------------------------------------------------------------
# 2. MODEL
# ----------------------------------------------------------------------
class TrajLSTM(nn.Module):
    def __init__(self, in_dim=6, hidden=128, layers=2, dropout=0.1,
                 pred_len=10, out_dim=3):
        super().__init__()
        self.pred_len, self.out_dim = pred_len, out_dim
        self.lstm = nn.LSTM(in_dim, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Sequential(
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, pred_len * out_dim),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        last = out[:, -1, :]
        return self.head(last).view(-1, self.pred_len, self.out_dim)


# ----------------------------------------------------------------------
# 3. METRICS / BASELINES
# ----------------------------------------------------------------------
def ade_fde(pred, true):
    """pred, true: (N, pred_len, 3) in real units.
    ADE = average distance error over all future steps
    FDE = distance error at the final future step
    Also returns the error at step 1 (next point)."""
    dist = np.linalg.norm(pred - true, axis=-1)       # (N, pred_len)
    return dist.mean(), dist[:, -1].mean(), dist[:, 0].mean()


def baseline_stay(past_rel, pred_len):
    return np.zeros((len(past_rel), pred_len, 3), np.float32)


def baseline_const_velocity(past_rel, pred_len):
    v = past_rel[:, -1] - past_rel[:, -2]             # last step velocity
    steps = np.arange(1, pred_len + 1, dtype=np.float32)[None, :, None]
    return v[:, None, :] * steps


@torch.no_grad()
def predict(model, feats, y_scale, batch=1024):
    model.eval()
    outs = []
    for i in range(0, len(feats), batch):
        xb = torch.from_numpy(feats[i:i + batch]).to(DEVICE)
        outs.append(model(xb).cpu().numpy())
    return np.concatenate(outs) * y_scale


# ----------------------------------------------------------------------
# 4. MAIN
# ----------------------------------------------------------------------
def main():
    set_seed(SEED)
    trajs = load_files(DATA_DIR, MAX_FILES, SEED)
    train_t, val_t, test_t = split_by_file(trajs)
    print(f"Flights -> train: {len(train_t)}, val: {len(val_t)}, test: {len(test_t)}")

    P_tr, F_tr = make_windows(train_t, SEQ_LEN, PRED_LEN, STRIDE)
    P_va, F_va = make_windows(val_t, SEQ_LEN, PRED_LEN, STRIDE)
    P_te, F_te = make_windows(test_t, SEQ_LEN, PRED_LEN, 1)
    print(f"Windows -> train: {len(P_tr)}, val: {len(P_va)}, test: {len(P_te)}")

    # scales come from TRAINING data only
    pos_scale = float(P_tr.std()) + 1e-6
    vel = P_tr[:, 1:] - P_tr[:, :-1]
    vel_scale = float(vel.std()) + 1e-6
    y_scale = float(F_tr.std()) + 1e-6

    X_tr = build_features(P_tr, pos_scale, vel_scale)
    X_va = build_features(P_va, pos_scale, vel_scale)
    X_te = build_features(P_te, pos_scale, vel_scale)
    Y_tr, Y_va = F_tr / y_scale, F_va / y_scale

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(Y_tr.astype(np.float32))),
        batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_va), torch.from_numpy(Y_va.astype(np.float32))),
        batch_size=BATCH_SIZE)

    model = TrajLSTM(6, HIDDEN, LAYERS, DROPOUT, PRED_LEN, 3).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    loss_fn = nn.MSELoss()

    best_val, best_state, bad = float("inf"), None, 0
    hist_tr, hist_va = [], []
    print(f"\nTraining on {DEVICE} ...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        tot = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(xb)
        tr = tot / len(train_loader.dataset)

        model.eval()
        tot = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                tot += loss_fn(model(xb), yb).item() * len(xb)
        va = tot / len(val_loader.dataset)
        sched.step(va)
        hist_tr.append(tr)
        hist_va.append(va)

        flag = ""
        if va < best_val - 1e-7:
            best_val, bad = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            flag = "  <- best"
        else:
            bad += 1
        print(f"Epoch {epoch:2d}/{EPOCHS} | train {tr:.5f} | val {va:.5f}{flag}")
        if bad >= PATIENCE:
            print(f"Early stopping (no improvement for {PATIENCE} epochs).")
            break

    model.load_state_dict(best_state)

    # ---------------- evaluation on UNSEEN test flights ----------------
    pred_lstm = predict(model, X_te, y_scale)
    pred_cv = baseline_const_velocity(P_te, PRED_LEN)
    pred_stay = baseline_stay(P_te, PRED_LEN)

    rows = [
        ("Stay still", *ade_fde(pred_stay, F_te)),
        ("Constant velocity", *ade_fde(pred_cv, F_te)),
        ("LSTM v2 (ours)", *ade_fde(pred_lstm, F_te)),
    ]
    print("\n" + "=" * 62)
    print(f"RESULTS on {len(test_t)} unseen test flights "
          f"(errors in the same units as tx,ty,tz)")
    print("=" * 62)
    print(f"{'Method':<20}{'ADE':>10}{'FDE':>10}{'1-step':>12}")
    for name, a, f, s in rows:
        print(f"{name:<20}{a:>10.4f}{f:>10.4f}{s:>12.4f}")
    print("ADE = avg error over all 10 future steps | FDE = error at the 10th step")
    best_base = min(rows[0][1], rows[1][1])
    gain = 100 * (best_base - rows[2][1]) / best_base
    print(f"LSTM vs best baseline (ADE): {gain:+.1f}%")

    # ---------------- plots ----------------
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # left: example predictions on one test flight
    flight = test_t[0]
    ax[0].plot(flight[:, 0], flight[:, 1], color="lightgray", lw=3, label="Full flight")
    n_win = len(flight) - SEQ_LEN - PRED_LEN + 1
    anchors = np.linspace(0, n_win - 1, 5).astype(int)
    for k, i in enumerate(anchors):
        past = flight[i:i + SEQ_LEN]
        fut = flight[i + SEQ_LEN:i + SEQ_LEN + PRED_LEN]
        ref = past[-1]
        p_rel, _ = make_windows([flight[i:i + SEQ_LEN + PRED_LEN]], SEQ_LEN, PRED_LEN, 1)
        pr = predict(model, build_features(p_rel, pos_scale, vel_scale), y_scale)[0] + ref
        cv = baseline_const_velocity(p_rel, PRED_LEN)[0] + ref
        ax[0].plot(past[:, 0], past[:, 1], "b-", lw=2, label="Observed past" if k == 0 else None)
        ax[0].plot(fut[:, 0], fut[:, 1], "g-", lw=2, label="True future" if k == 0 else None)
        ax[0].plot(pr[:, 0], pr[:, 1], "r--", lw=2, label="LSTM prediction" if k == 0 else None)
        ax[0].plot(cv[:, 0], cv[:, 1], color="orange", ls=":", lw=2,
                   label="Constant velocity" if k == 0 else None)
    ax[0].set_title("Predicting 10 steps ahead on an UNSEEN test flight (top view)")
    ax[0].set_xlabel("tx"); ax[0].set_ylabel("ty")
    ax[0].axis("equal"); ax[0].legend(fontsize=8)

    # right: error comparison
    names = [r[0] for r in rows]
    ades = [r[1] for r in rows]
    fdes = [r[2] for r in rows]
    x = np.arange(len(names))
    ax[1].bar(x - 0.2, ades, 0.4, label="ADE")
    ax[1].bar(x + 0.2, fdes, 0.4, label="FDE")
    ax[1].set_xticks(x); ax[1].set_xticklabels(names)
    ax[1].set_title("Prediction error on unseen flights (lower is better)")
    ax[1].legend()
    plt.tight_layout()
    plt.savefig("v2_results.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(hist_tr, label="train")
    plt.plot(hist_va, label="validation")
    plt.xlabel("epoch"); plt.ylabel("MSE (normalised)")
    plt.title("LSTM v2 training curve"); plt.legend(); plt.tight_layout()
    plt.savefig("v2_loss_curve.png", dpi=150)
    plt.close()

    torch.save({"model": model.state_dict(), "pos_scale": pos_scale,
                "vel_scale": vel_scale, "y_scale": y_scale,
                "seq_len": SEQ_LEN, "pred_len": PRED_LEN}, "uav_lstm_v2.pt")
    print("\nSaved: v2_results.png, v2_loss_curve.png, uav_lstm_v2.pt")


if __name__ == "__main__":
    main()
