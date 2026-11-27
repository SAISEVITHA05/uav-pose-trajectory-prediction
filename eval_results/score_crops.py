import os
import sys
import json
import pandas as pd

def parse_args(args):
    if len(args) == 0:
        return None, []
    
    config = args[0].upper()
    non_drones = set()
    for arg in args[1:]:
        cleaned = arg.replace(",", " ")
        for tok in cleaned.split():
            try:
                non_drones.add(int(tok))
            except ValueError:
                print(f"Warning: Ignoring non-integer argument '{tok}'")
    return config, sorted(list(non_drones))

def main():
    if len(sys.argv) < 2:
        print("Usage: python eval_results/score_crops.py <CONFIG> <NOT-DRONE NUMBERS...>")
        print("Example: python eval_results/score_crops.py C0 2 5 11")
        print("Example (all are drones): python eval_results/score_crops.py C0")
        sys.exit(1)

    config, non_drone_nums = parse_args(sys.argv[1:])
    index_path = f"eval_results/crops_{config}_index.csv"
    output_json = f"eval_results/scored_{config}.json"

    if not os.path.exists(index_path):
        print(f"Error: {index_path} not found. Available configs:")
        for f in os.listdir("eval_results"):
            if f.startswith("crops_") and f.endswith("_index.csv"):
                cfg = f.replace("crops_", "").replace("_index.csv", "")
                print(f"  - {cfg}")
        sys.exit(1)

    df_index = pd.read_csv(index_path)
    total_crops = len(df_index)

    out_of_bounds = [n for n in non_drone_nums if n < 1 or n > total_crops]
    if out_of_bounds:
        print(f"Warning: Numbers out of range (1..{total_crops}): {out_of_bounds}")

    valid_non_drones = [n for n in non_drone_nums if 1 <= n <= total_crops]
    fp_count = len(valid_non_drones)
    correct_count = total_crops - fp_count
    precision_pct = (correct_count / total_crops * 100.0) if total_crops > 0 else 0.0

    precision_str = f"[{config}] Box precision: {precision_pct:.1f}% ({correct_count}/{total_crops})"
    print("=" * 60)
    print(precision_str)
    print("=" * 60)

    score_data = {
        "config": config,
        "total_crops": total_crops,
        "non_drone_crops": valid_non_drones,
        "correct_boxes": correct_count,
        "precision": precision_pct,
        "sampled_frames_with_correct_box": [] # Will be evaluated in step 4
    }

    # Identify sampled frames having at least one correct (drone) box
    # A box is correct if its number is NOT in valid_non_drones
    correct_rows = df_index[~df_index["number"].isin(valid_non_drones)]
    correct_frames = sorted(list(correct_rows["frame"].unique()))
    score_data["sampled_frames_with_correct_box"] = [int(f) for f in correct_frames]
    score_data["num_sampled_frames_with_correct_box"] = len(correct_frames)

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(score_data, f, indent=2)

    print(f"Saved score record to: {output_json}")
    print(f"Sampled frames with at least 1 verified drone box: {len(correct_frames)} frames")

if __name__ == "__main__":
    main()
