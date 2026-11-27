import os
import sys
import json
import pandas as pd

def parse_args(args):
    no_drone_nums = set()
    for arg in args:
        cleaned = arg.replace(",", " ")
        for tok in cleaned.split():
            try:
                no_drone_nums.add(int(tok))
            except ValueError:
                print(f"Warning: Ignoring non-integer argument '{tok}'")
    return sorted(list(no_drone_nums))

def main():
    csv_path = "eval_results/visibility_index.csv"
    output_json = "eval_results/visibility_ground_truth.json"

    if not os.path.exists(csv_path):
        print(f"Error: {csv_path} not found. Please run generate_visibility_sheet.py first.")
        sys.exit(1)

    df_index = pd.read_csv(csv_path)
    total_frames = len(df_index)

    no_drone_nums = parse_args(sys.argv[1:])

    # Validate range
    out_of_bounds = [n for n in no_drone_nums if n < 1 or n > total_frames]
    if out_of_bounds:
        print(f"Warning: Numbers out of range (1..{total_frames}): {out_of_bounds}")

    valid_no_drone = [n for n in no_drone_nums if 1 <= n <= total_frames]
    visible_nums = [n for n in df_index["number"].tolist() if n not in valid_no_drone]

    # Map numbers to actual frame indices
    no_drone_frame_indices = df_index[df_index["number"].isin(valid_no_drone)]["frame"].tolist()
    visible_frame_indices = df_index[df_index["number"].isin(visible_nums)]["frame"].tolist()

    n_visible = len(visible_nums)
    vis_pct = (n_visible / total_frames * 100.0) if total_frames > 0 else 0.0

    print("=" * 60)
    print("VISIBILITY GROUND TRUTH SUMMARY (DENOMINATOR FOR RECALL):")
    print("=" * 60)
    print(f"Total sampled frames evaluated: {total_frames}")
    print(f"Frames marked with NO visible drone: {len(valid_no_drone)}")
    print(f"Frames confirmed with VISIBLE drone: {n_visible}/{total_frames} ({vis_pct:.1f}%)")
    print("=" * 60)

    gt_data = {
        "total_sampled_frames": total_frames,
        "visible_count": n_visible,
        "no_drone_count": len(valid_no_drone),
        "visible_numbers": visible_nums,
        "no_drone_numbers": valid_no_drone,
        "visible_frames": visible_frame_indices,
        "no_drone_frames": no_drone_frame_indices
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(gt_data, f, indent=2)

    print(f"Saved visibility ground truth to: {output_json}")

if __name__ == "__main__":
    main()
