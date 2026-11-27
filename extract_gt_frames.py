"""
extract_gt_frames.py
--------------------
Step A of video accuracy evaluation:
  1. Reads drone_video.mp4 and extracts every N-th frame (default step=5, ~103 frames).
  2. Runs the current fine-tuned drone detector (yolov8n_seraphim/weights/best.pt) at
     conf=0.15, imgsz=960 to generate YOLO .txt pre-labels in gt_prelabels/ so manual
     correction in makesense.ai is fast.
     Pre-label class heuristic (user verifies during labeling):
       - class 0: large_drone (box width >= 100 px or area >= 6000 px^2)
       - class 1: small_drone (otherwise)
  3. Enforces strict chronological split in gt_split.csv:
       - First 65% of video frames -> train
       - Last  35% of video frames -> test_only (never train or tune on these!)
"""

import os
import argparse
import cv2
import pandas as pd

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO


def assign_prelabel_class(x1, y1, x2, y2):
    """Heuristic split between large drone (0) and small drone (1) for pre-labels."""
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    if bw >= 100.0 or (bw * bh) >= 6000.0:
        return 0
    return 1


def extract_frames_and_prelabels(
    video_path="drone_video.mp4",
    weights_path="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt",
    frames_dir="gt_frames",
    prelabels_dir="gt_prelabels",
    labels_dir="gt_labels",
    split_csv="gt_split.csv",
    step=5,
    conf=0.15,
    imgsz=960,
    train_frac=0.65,
    limit_video_frames=None,
):
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not os.path.exists(weights_path):
        raise FileNotFoundError(f"Weights not found: {weights_path}")

    os.makedirs(frames_dir, exist_ok=True)
    os.makedirs(prelabels_dir, exist_ok=True)
    if labels_dir:
        os.makedirs(labels_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    prop_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Count actual readable frames cleanly first if needed, or read in one pass
    all_frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        all_frames.append((idx, frame))
        idx += 1
        if limit_video_frames is not None and idx >= limit_video_frames:
            break
    cap.release()

    total_frames = len(all_frames)
    split_cutoff_frame = int(train_frac * total_frames)

    print("=======================================================")
    print("STEP A: EXTRACTING GROUND-TRUTH FRAMES & PRE-LABELS")
    print(f"Video       : {video_path} ({width}x{height}, {fps:.4f} fps, {total_frames} frames read [prop={prop_count}])")
    print(f"Sampling    : every {step}th frame | conf={conf} | imgsz={imgsz}")
    print(f"Time Split  : train < frame {split_cutoff_frame} (first {train_frac*100:.0f}%) | test_only >= frame {split_cutoff_frame}")
    print(f"Weights     : {weights_path}")
    print("=======================================================")

    model = YOLO(weights_path)

    # Save classes.txt for makesense.ai / YOLO tools
    classes_path = os.path.join(prelabels_dir, "classes.txt")
    with open(classes_path, "w", encoding="utf-8") as cf:
        cf.write("large_drone\nsmall_drone\n")

    records = []
    total_cls0 = 0
    total_cls1 = 0
    empty_prelabels = 0

    for frame_idx, frame in all_frames:
        if frame_idx % step != 0:
            continue

        stem = f"frame_{frame_idx:04d}"
        img_name = f"{stem}.jpg"
        txt_name = f"{stem}.txt"
        img_path = os.path.join(frames_dir, img_name)
        txt_path = os.path.join(prelabels_dir, txt_name)

        cv2.imwrite(img_path, frame)

        res = model.predict(source=frame, conf=conf, imgsz=imgsz, verbose=False)[0]
        lines = []
        n0, n1 = 0, 0
        for box in res.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            cls_id = assign_prelabel_class(x1, y1, x2, y2)
            xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / width))
            yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / height))
            bw = max(0.0, min(1.0, (x2 - x1) / width))
            bh = max(0.0, min(1.0, (y2 - y1) / height))
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n")
            if cls_id == 0:
                n0 += 1
            else:
                n1 += 1

        with open(txt_path, "w", encoding="utf-8") as tf:
            tf.writelines(lines)

        if len(lines) == 0:
            empty_prelabels += 1
        total_cls0 += n0
        total_cls1 += n1

        split_name = "train" if frame_idx < split_cutoff_frame else "test_only"
        records.append({
            "filename": img_name,
            "label_file": txt_name,
            "frame": frame_idx,
            "time_s": round(frame_idx / fps, 4),
            "split": split_name,
            "prelabel_cls0_large": n0,
            "prelabel_cls1_small": n1,
            "prelabel_total": len(lines),
        })

    df_split = pd.DataFrame(records)
    df_split.to_csv(split_csv, index=False)

    n_train = int((df_split["split"] == "train").sum())
    n_test = int((df_split["split"] == "test_only").sum())
    print(f"\nExtraction Summary:")
    print(f"  Total sampled frames : {len(df_split)}")
    print(f"  Train split (<{split_cutoff_frame:3d})   : {n_train} frames ({100.0*n_train/len(df_split):.1f}%)")
    print(f"  Test-only (>= {split_cutoff_frame:3d})  : {n_test} frames ({100.0*n_test/len(df_split):.1f}%)")
    print(f"  Pre-labels generated : {total_cls0} class-0 (large), {total_cls1} class-1 (small)")
    print(f"  Empty pre-label files: {empty_prelabels} / {len(df_split)}")
    print(f"  Frames saved to      : {frames_dir}/")
    print(f"  Pre-labels saved to  : {prelabels_dir}/ (includes classes.txt)")
    print(f"  Split manifest       : {split_csv}")
    print("=======================================================\n")
    return df_split


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract every Nth frame and YOLO pre-labels for GT labeling.")
    parser.add_argument("--video", default="drone_video.mp4")
    parser.add_argument("--weights", default="runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt")
    parser.add_argument("--frames-dir", default="gt_frames")
    parser.add_argument("--prelabels-dir", default="gt_prelabels")
    parser.add_argument("--labels-dir", default="gt_labels")
    parser.add_argument("--split-csv", default="gt_split.csv")
    parser.add_argument("--step", type=int, default=5)
    parser.add_argument("--conf", type=float, default=0.15)
    parser.add_argument("--imgsz", type=int, default=960)
    parser.add_argument("--limit", type=int, default=None, help="Smoke-test limit on input video frames")
    args = parser.parse_args()

    extract_frames_and_prelabels(
        video_path=args.video,
        weights_path=args.weights,
        frames_dir=args.frames_dir,
        prelabels_dir=args.prelabels_dir,
        labels_dir=args.labels_dir,
        split_csv=args.split_csv,
        step=args.step,
        conf=args.conf,
        imgsz=args.imgsz,
        limit_video_frames=args.limit,
    )
