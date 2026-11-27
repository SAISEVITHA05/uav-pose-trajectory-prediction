import os
import shutil
import cv2
import matplotlib.pyplot as plt

def generate_ablation_plot():
    out_path = "eval_results/ablation_models_fixed.png"
    plt.figure(figsize=(7.5, 4.8), dpi=150)
    names = ["Baseline LSTM", "Residual LSTM", "Vector GRU", "Attn-LSTM"]
    ys3 = [94.40, 2.17, 2.15, 2.32]
    colors = ["#E53935", "#FB8C00", "#1E88E5", "#43A047"]
    bars3 = plt.bar(names, ys3, color=colors, edgecolor="black", linewidth=1.1)
    for b in bars3:
        h = b.get_height()
        plt.text(b.get_x() + b.get_width()/2, h + 0.5, f"{h:.2f}cm", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.ylabel("Positional Error on Unseen Test Flights (cm)", fontweight="bold")
    plt.title("Ablation Study: Architecture Comparison\ngain comes from relative/velocity inputs; synthetic data only",
              fontsize=11, fontweight="bold", pad=12)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print(f"Generated {out_path}")

def copy_existing_figures():
    copies = [
        ("camera_and_drone_paths.png", "eval_results/camera_and_drone_paths.png"),
        ("runs/detect/runs_drone/yolov8n_seraphim/BoxPR_curve.png", "eval_results/BoxPR_curve.png"),
        ("runs/detect/runs_drone/yolov8n_seraphim/confusion_matrix.png", "eval_results/confusion_matrix.png")
    ]
    for src, dst in copies:
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"Copied {src} -> {dst}")
        else:
            print(f"Warning: {src} not found!")

def extract_example_frames():
    video_path = "eval_results/demo_detection.mp4"
    if not os.path.exists(video_path):
        print(f"Video {video_path} not ready yet.")
        return

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Extracting frames from {video_path} (total frames: {total_frames})...")

    # Pick 6 representative frames:
    # 1. Frame 25: Early phase, both drones detected
    # 2. Frame 80: Mid-sky phase, both drones tracked
    # 3. Frame 150: Small drone missed against background (only large drone detected)
    # 4. Frame 260: Camera tilts toward city/bridge
    # 5. Frame 360: Low altitude tracking over city
    # 6. Frame 470: Final phase
    target_frames = {
        25: "frame_025_both_drones_detected.jpg",
        80: "frame_080_both_drones_tracked.jpg",
        150: "frame_150_small_drone_missed.jpg",
        260: "frame_260_tilt_towards_city.jpg",
        360: "frame_360_large_drone_city_backdrop.jpg",
        470: "frame_470_end_phase_tracking.jpg"
    }

    current_idx = 0
    extracted = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        current_idx += 1
        if current_idx in target_frames:
            filename = target_frames[current_idx]
            out_file = os.path.join("eval_results/frames", filename)
            cv2.imwrite(out_file, frame)
            print(f"Extracted frame {current_idx} -> {out_file}")
            extracted += 1
            if extracted == len(target_frames):
                break

    cap.release()
    print("Frame extraction complete.")

if __name__ == "__main__":
    generate_ablation_plot()
    copy_existing_figures()
    extract_example_frames()
