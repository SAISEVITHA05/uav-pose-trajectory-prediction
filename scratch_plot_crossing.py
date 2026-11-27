import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from training_v2 import load_files, split_by_file, make_windows, build_features, TrajLSTM, predict

SEED = 42
trajs = load_files("Synthetic-UAV-Flight-Trajectories", 300, SEED)
train_t, val_t, test_t = split_by_file(trajs)

ckpt = torch.load("uav_lstm_v2.pt", map_location="cpu")
lstm = TrajLSTM(6, 128, 2, 0.1, 10, 3)
lstm.load_state_dict(ckpt["model"])
lstm.eval()
pos_scale, vel_scale, y_scale = ckpt["pos_scale"], ckpt["vel_scale"], ckpt["y_scale"]

for f_idx, i in [(5, 46), (24, 36), (5, 127)]:
    flight = test_t[f_idx]
    past = flight[i:i+20]
    fut = flight[i+20:i+30]
    ref = past[-1]
    p_rel, _ = make_windows([flight[i:i+30]], 20, 10, 1)
    feat = build_features(p_rel, pos_scale, vel_scale)
    pr = predict(lstm, feat, y_scale)[0] + ref

    fig, ax = plt.subplots(figsize=(8, 8))
    ax.plot(flight[:, 0], flight[:, 1], 'lightgray', lw=2, label="Full flight path")
    ax.plot(past[:, 0], past[:, 1], 'b-', lw=3, label="Observed Past (t-20 -> t)")
    ax.plot(fut[:, 0], fut[:, 1], 'g-', lw=3, label="Ground Truth Future (t -> t+10)")
    ax.plot(pr[:, 0], pr[:, 1], 'r--', lw=3, label="LSTM Prediction (Drifted)")
    ax.scatter([ref[0]], [ref[1]], color='black', s=80, zorder=5, label="Current UAV Position (t)")
    ax.set_title(f"Test Flight {f_idx} at index {i} (LSTM ADE: {np.linalg.norm(pr - fut, axis=-1).mean():.3f}m)")
    ax.axis("equal")
    ax.legend()
    plt.tight_layout()
    plt.savefig(f"crossing_test_flight_{f_idx}_i{i}.png", dpi=120)
    plt.close()
    print(f"Saved crossing_test_flight_{f_idx}_i{i}.png")
