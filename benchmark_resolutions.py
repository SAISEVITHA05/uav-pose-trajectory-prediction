"""
benchmark_resolutions.py
-------------------------
Compares fine-tuned drone detector performance across image resolutions:
imgsz = 320, 640, 960 at conf = 0.25 on drone_video.mp4.
Reports:
  - imgsz
  - conf
  - % frames with >= 1 box
  - Average boxes per frame
  - FPS (CPU)
"""

import os
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
import time
import pandas as pd
from ultralytics import YOLO

def benchmark_resolution(model_path, video_path, imgsz, conf=0.25, max_frames=None):
    model = YOLO(model_path)
    
    start_time = time.time()
    frames_with_box = 0
    total_boxes = 0
    frame_idx = 0
    
    # Use native streaming for max performance
    results_stream = model.predict(
        source=video_path,
        imgsz=imgsz,
        conf=conf,
        device="cpu",
        stream=True,
        verbose=False
    )
    
    for r in results_stream:
        num_boxes = len(r.boxes)
        if num_boxes >= 1:
            frames_with_box += 1
        total_boxes += num_boxes
        frame_idx += 1
        if max_frames and frame_idx >= max_frames:
            break
            
    elapsed = time.time() - start_time
    fps = frame_idx / elapsed if elapsed > 0 else 0
    pct_frames = (frames_with_box / frame_idx * 100.0) if frame_idx > 0 else 0
    avg_boxes = total_boxes / frame_idx if frame_idx > 0 else 0
    
    return {
        "imgsz": imgsz,
        "conf": conf,
        "frames_evaluated": frame_idx,
        "pct_frames_with_box": pct_frames,
        "avg_boxes_per_frame": avg_boxes,
        "fps": fps
    }

if __name__ == "__main__":
    import sys
    model_path = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    video_path = "drone_video.mp4"
    
    smoke = "--smoke" in sys.argv
    max_frames = 30 if smoke else None
    
    mode_str = "SMOKE TEST (30 frames)" if smoke else "FULL RUN (356 frames)"
    print(f"\n=======================================================")
    print(f"RUNNING RESOLUTION BENCHMARK: {mode_str}")
    print(f"=======================================================")
    
    results = []
    for sz in [320, 640, 960]:
        print(f"\nEvaluating imgsz = {sz}...")
        res = benchmark_resolution(model_path, video_path, imgsz=sz, conf=0.25, max_frames=max_frames)
        results.append(res)
        print(f"  imgsz={sz}: % Frames with Box={res['pct_frames_with_box']:.1f}%, Avg Boxes/Frame={res['avg_boxes_per_frame']:.2f}, FPS={res['fps']:.2f}")

    df = pd.DataFrame(results)
    print("\n" + "="*65)
    print(f"BENCHMARK SUMMARY ({mode_str}):")
    print("NOTE: These are proxy metrics (coverage & box density), NOT ground truth accuracy.")
    print("="*65)
    print(df.to_string(index=False))
    print("="*65 + "\n")
