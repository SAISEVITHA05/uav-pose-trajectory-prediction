import os
import sys
import time
from collections import defaultdict
import cv2
import numpy as np

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO

def is_cursor_artifact(x1, y1, x2, y2):
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = x2 - x1
    bh = y2 - y1
    # Windows mouse cursor arrow is fixed at cx ~625, cy ~737 with size ~23x32 px
    return (610 <= cx <= 640) and (720 <= cy <= 755) and (bw <= 35) and (bh <= 45)

def main():
    model_path = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    video_path = "drone_video.mp4"
    output_path = "eval_results/demo_detection.mp4"

    if not os.path.exists(model_path):
        print(f"Error: Model not found at {model_path}")
        sys.exit(1)
    if not os.path.exists(video_path):
        print(f"Error: Video not found at {video_path}")
        sys.exit(1)

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"Loaded video: {video_path} ({width}x{height}, {fps:.2f} fps, {total_frames} frames)")
    print(f"Loading OLD model with Cursor Suppression: {model_path}")
    model = YOLO(model_path)

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    track_history = defaultdict(lambda: [])
    colors = [
        (0, 255, 0),    # Green
        (0, 165, 255),  # Orange
        (255, 0, 0),    # Blue
        (0, 255, 255),  # Yellow
        (255, 0, 255),  # Magenta
        (0, 128, 255),  # Amber
        (255, 255, 0),  # Cyan
        (50, 205, 50)   # Lime
    ]

    frames_with_box = 0
    total_boxes = 0
    frame_idx = 0

    t0 = time.time()

    results = model.track(
        source=video_path,
        conf=0.25,
        imgsz=960,
        tracker="botsort.yaml",
        stream=True,
        persist=True,
        verbose=False,
        device="cpu"
    )

    for result in results:
        frame_idx += 1
        frame = result.orig_img.copy()

        boxes = result.boxes
        valid_boxes = []

        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                # Filter out static mouse cursor mark
                if is_cursor_artifact(x1, y1, x2, y2):
                    continue
                valid_boxes.append(box)

        n_boxes = len(valid_boxes)
        if n_boxes > 0:
            frames_with_box += 1
            total_boxes += n_boxes

            for box in valid_boxes:
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                cls_name = model.names.get(cls_id, "drone")
                
                track_id = int(box.id[0]) if box.id is not None else -1

                color = colors[track_id % len(colors)] if track_id >= 0 else (0, 255, 0)

                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

                cx = int((x1 + x2) / 2)
                cy = int((y1 + y2) / 2)

                if track_id >= 0:
                    track = track_history[track_id]
                    track.append((cx, cy))
                    if len(track) > 30:
                        track.pop(0)

                    points = np.hstack(track).astype(np.int32).reshape((-1, 1, 2))
                    cv2.polylines(frame, [points], isClosed=False, color=color, thickness=2)

                label = f"ID:{track_id} {cls_name} {conf:.2f}" if track_id >= 0 else f"{cls_name} {conf:.2f}"
                (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, max(0, y1 - lh - 8)), (x1 + lw + 6, max(0, y1)), color, -1)
                cv2.putText(frame, label, (x1 + 3, max(lh + 2, y1 - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

        info_text = f"Frame: {frame_idx}/{total_frames} | Active Drones: {n_boxes}"
        cv2.putText(frame, info_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(frame, info_text, (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

    t1 = time.time()
    out.release()

    elapsed = t1 - t0
    proc_fps = frame_idx / elapsed if elapsed > 0 else 0
    pct_coverage = (frames_with_box / frame_idx * 100.0) if frame_idx > 0 else 0
    avg_boxes = total_boxes / frame_idx if frame_idx > 0 else 0

    print("=" * 50)
    print("TASK 1 DEMO VIDEO SUMMARY (CURSOR FILTERED):")
    print(f"Processed frames: {frame_idx}/{total_frames}")
    print(f"Frames with >=1 real drone box: {frames_with_box}/{frame_idx} ({pct_coverage:.2f}%)")
    print(f"Avg real drone boxes per frame: {avg_boxes:.2f}")
    print(f"Processing FPS: {proc_fps:.2f} (Total time: {elapsed:.1f}s)")
    print(f"Saved clean demo video to: {output_path}")
    print("=" * 50)

if __name__ == "__main__":
    main()
