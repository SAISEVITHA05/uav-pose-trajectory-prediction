import os
import sys
import json
import pandas as pd
import shutil

def main():
    vis_json = "eval_results/visibility_ground_truth.json"
    det_summary_csv = "eval_results/step2_detection_summary.csv"
    out_table_csv = "eval_results/improvement_table.csv"

    if not os.path.exists(vis_json):
        print(f"Error: Visibility ground truth ({vis_json}) not found.")
        print("Please run: python eval_results/score_visibility.py <NO-DRONE NUMBERS...> first.")
        sys.exit(1)

    with open(vis_json, "r") as f:
        vis_data = json.load(f)

    # Denominator for recall: sampled frames confirmed to have a visible drone
    num_visible_frames = vis_data.get("visible_count", 0)
    visible_frame_set = set(vis_data.get("visible_frames", []))

    if num_visible_frames == 0:
        print("Error: Denominator for recall is 0. Please verify score_visibility.py input.")
        sys.exit(1)

    det_df = pd.read_csv(det_summary_csv)
    det_map = {row["Config"]: row for _, row in det_df.iterrows()}

    configs = ["C0", "C1", "C2", "C3", "C4", "C5"]
    rows = []

    best_f1 = -1.0
    best_cfg = None

    for cfg in configs:
        score_json = f"eval_results/scored_{cfg}.json"
        idx_csv = f"eval_results/crops_{cfg}_index.csv"

        if not os.path.exists(score_json):
            print(f"Warning: {score_json} not found. Please run: python eval_results/score_crops.py {cfg} <NOT-DRONE NUMBERS...>")
            continue

        with open(score_json, "r") as f:
            sc_data = json.load(f)

        total_crops = sc_data["total_crops"]
        correct_boxes = sc_data["correct_boxes"]
        precision = (correct_boxes / total_crops) if total_crops > 0 else 0.0

        # Sampled frames with at least one correct drone box
        frames_with_correct = set(sc_data["sampled_frames_with_correct_box"])
        # Intersection with confirmed visible frames
        tp_frames = len(frames_with_correct.intersection(visible_frame_set))
        recall = tp_frames / float(num_visible_frames) if num_visible_frames > 0 else 0.0

        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

        if f1 > best_f1:
            best_f1 = f1
            best_cfg = cfg

        # Lookup detection summary metrics
        det_info = None
        for k, v in det_map.items():
            if k.startswith(cfg):
                det_info = v
                break

        cov_str = det_info["Frames >=1 Box"] if det_info is not None else "N/A"
        ids = det_info["Track IDs"] if det_info is not None else "N/A"
        fps = det_info["FPS"] if det_info is not None else "N/A"

        rows.append({
            "Config": cfg,
            "Precision": f"{precision*100:.1f}% ({correct_boxes}/{total_crops})",
            "Recall": f"{recall*100:.1f}% ({tp_frames}/{num_visible_frames})",
            "F1": f"{f1:.3f}",
            "Coverage": cov_str,
            "Track IDs": ids,
            "FPS": fps
        })

    if not rows:
        print("No scored configs found yet. Mark crops with score_crops.py first.")
        sys.exit(0)

    res_df = pd.DataFrame(rows)
    res_df.to_csv(out_table_csv, index=False)
    print("\n" + "=" * 95)
    print("STEP 4: PROJECT EVALUATION IMPROVEMENT TABLE (SAME-SCENE VIDEO):")
    print("=" * 95)
    print(res_df.to_string(index=False))
    print("=" * 95)
    print(f"\nSaved table to {out_table_csv}")
    print(f"Recommended best configuration: {best_cfg} (F1 = {best_f1:.3f})")

if __name__ == "__main__":
    main()
