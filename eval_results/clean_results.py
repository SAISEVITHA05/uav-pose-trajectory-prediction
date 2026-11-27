import os
import sys
import glob
import pandas as pd

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO

def get_best_epoch(csv_path):
    if not os.path.exists(csv_path):
        return "N/A"
    df = pd.read_csv(csv_path)
    # Strip whitespace from column names
    df.columns = [c.strip() for c in df.columns]
    map_col = [c for c in df.columns if "mAP50(B)" in c or "mAP50" in c]
    if not map_col:
        return "N/A"
    col = map_col[0]
    best_idx = df[col].idxmax()
    best_epoch = int(df.loc[best_idx, "epoch"])
    return best_epoch

def evaluate_val_split(model, yaml_path="seraphim_subset/data.yaml", imgsz=320):
    val_res = model.val(data=yaml_path, imgsz=imgsz, batch=16, device="cpu", split="val", verbose=False)
    p = val_res.results_dict.get('metrics/precision(B)', 0.0)
    r = val_res.results_dict.get('metrics/recall(B)', 0.0)
    map50 = val_res.results_dict.get('metrics/mAP50(B)', 0.0)
    map50_95 = val_res.results_dict.get('metrics/mAP50-95(B)', 0.0)
    return p, r, map50, map50_95

def evaluate_negatives(model, neg_dir="negatives", conf=0.25, imgsz=320):
    # Predict on each file individually
    files = sorted(glob.glob(os.path.join(neg_dir, "*.png")) + glob.glob(os.path.join(neg_dir, "*.jpg")))
    fa_files = []
    for f in files:
        res = model.predict(source=f, conf=conf, imgsz=imgsz, device="cpu", verbose=False)
        boxes = res[0].boxes
        if boxes is not None and len(boxes) > 0:
            fa_files.append(os.path.basename(f))
    return len(fa_files), len(files), fa_files

def evaluate_video(model, video_path="drone_video.mp4", conf=0.25, imgsz=960):
    stream = model.predict(source=video_path, conf=conf, imgsz=imgsz, stream=True, device="cpu", verbose=False)
    total_frames = 0
    frames_with_box = 0
    total_boxes = 0
    for res in stream:
        total_frames += 1
        boxes = res.boxes
        n = len(boxes) if boxes is not None else 0
        if n > 0:
            frames_with_box += 1
            total_boxes += n
    pct_cov = (frames_with_box / total_frames * 100.0) if total_frames > 0 else 0.0
    avg_box = (total_boxes / total_frames) if total_frames > 0 else 0.0
    cov_str = f"{pct_cov:.1f}% ({frames_with_box}/{total_frames})"
    return cov_str, frames_with_box, total_frames, avg_box

def main():
    configs = [
        {
            "name": "OLD (Base)",
            "weights": "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
            "csv": "runs/detect/runs_drone/yolov8n_seraphim/results.csv"
        },
        {
            "name": "NEG (Hard-Neg v2)",
            "weights": "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/weights/best.pt",
            "csv": "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/results.csv"
        }
    ]

    table_rows = []

    for cfg in configs:
        name = cfg["name"]
        w_path = cfg["weights"]
        c_path = cfg["csv"]
        print(f"\n--- Evaluating {name} ({w_path}) ---")

        best_epoch = get_best_epoch(c_path)
        print(f"Best Epoch from results.csv: {best_epoch}")

        model = YOLO(w_path)

        # 1. Val split at imgsz=320
        print("Evaluating on Seraphim held-out val split (imgsz=320)...")
        p, r, map50, map50_95 = evaluate_val_split(model, imgsz=320)
        print(f"Val metrics: P={p:.4f}, R={r:.4f}, mAP50={map50:.4f}, mAP50-95={map50_95:.4f}")

        # 2. Negatives at conf=0.25
        print("Evaluating on 10 negatives at conf=0.25...")
        fa_cnt, total_neg, fa_list = evaluate_negatives(model, conf=0.25, imgsz=320)
        print(f"False alarms: {fa_cnt}/{total_neg} -> {fa_list}")

        # 3. Video coverage at imgsz=960, conf=0.25
        print("Evaluating on drone_video.mp4 at imgsz=960, conf=0.25...")
        cov_str, f_box, f_tot, avg_b = evaluate_video(model, conf=0.25, imgsz=960)
        print(f"Coverage: {cov_str}, Avg boxes/frame: {avg_b:.2f}")

        table_rows.append({
            "Model": name,
            "Best Epoch": best_epoch,
            "Val Precision": f"{p:.4f}",
            "Val Recall": f"{r:.4f}",
            "Val mAP50": f"{map50:.4f}",
            "Val mAP50-95": f"{map50_95:.4f}",
            "False Alarms (negatives/)": f"{fa_cnt}/{total_neg}",
            "False Alarm Files": "; ".join(fa_list),
            "coverage (proxy, not accuracy)": cov_str,
            "Avg Boxes/Frame": f"{avg_b:.2f}"
        })

    res_df = pd.DataFrame(table_rows)
    out_csv = "eval_results/results_mid.csv"
    res_df.to_csv(out_csv, index=False)
    print(f"\nSaved clean results to {out_csv}\n")

    # Format nicely for console
    print("=" * 110)
    print("MID-TERM EVALUATION RESULTS TABLE:")
    print("=" * 110)
    print(res_df.to_string(index=False))
    print("=" * 110)

if __name__ == "__main__":
    main()
