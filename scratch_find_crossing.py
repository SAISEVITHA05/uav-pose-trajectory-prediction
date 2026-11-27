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

# Let's search test flights for the cleanest crossing where LSTM drifts
results = []
for f_idx, flight in enumerate(test_t):
    xy = flight[:, :2]
    # find all self intersections
    for i in range(len(xy) - 30):
        # past is i:i+20, fut is i+20:i+30
        past = flight[i:i+20]
        fut = flight[i+20:i+30]
        ref = past[-1]
        
        # Check if past[-1] is close to some other point in the flight (|j - (i+20)| >= 20)
        dists = np.linalg.norm(xy - ref[:2], axis=1)
        # mask nearby temporal indices
        dists[max(0, i):min(len(xy), i+30)] = 999.0
        min_j = np.argmin(dists)
        if dists[min_j] < 0.25: # close to another branch of flight!
            p_rel, _ = make_windows([flight[i:i+30]], 20, 10, 1)
            feat = build_features(p_rel, pos_scale, vel_scale)
            pr = predict(lstm, feat, y_scale)[0] + ref
            err = np.linalg.norm(pr - fut, axis=-1).mean()
            results.append({
                "flight_idx": f_idx,
                "i": i,
                "cross_j": min_j,
                "cross_dist": dists[min_j],
                "lstm_err": err,
                "flight_len": len(flight)
            })

results.sort(key=lambda x: x["lstm_err"], reverse=True)
print(f"Found {len(results)} candidate crossing windows.")
for r in results[:10]:
    print(f"Flight {r['flight_idx']}, win i={r['i']}, cross_j={r['cross_j']}, dist={r['cross_dist']:.3f}m, LSTM ADE={r['lstm_err']:.4f}")
errs = [r["lstm_err"] for r in results]
print(f"Crossing windows: {len(errs)} | mean LSTM ADE: {np.mean(errs):.4f} | median: {np.median(errs):.4f}")
print("Overall test ADE was 0.1531")
