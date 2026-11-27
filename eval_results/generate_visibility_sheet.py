import os
import cv2
import numpy as np
import pandas as pd

def main():
    video_path = "eval_results/drone_video_masked.mp4"
    output_sheet = "eval_results/visibility_sheet.jpg"
    output_csv = "eval_results/visibility_index.csv"

    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Every 10th frame: 0, 10, 20, ..., 510
    sample_frames = list(range(0, total_frames, 10))
    print(f"Sampling every 10th frame from {total_frames} frames: total {len(sample_frames)} frames.")

    frame_dict = {}
    current_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if current_idx in sample_frames:
            frame_dict[current_idx] = frame
        current_idx += 1
    cap.release()

    # Thumbnail dimensions (high resolution for visual inspection)
    # Original is 888x864 -> thumbnail 250 x 243
    tw, th = 250, 243
    cols = 8
    total_samples = len(sample_frames)
    rows = int(np.ceil(total_samples / cols))

    sheet_w = cols * tw
    sheet_h = rows * th
    sheet = np.full((sheet_h, sheet_w, 3), 30, dtype=np.uint8)

    index_records = []

    for i, f_num in enumerate(sample_frames):
        num_label = i + 1
        frame = frame_dict[f_num]
        thumb = cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)

        # Draw prominent number label at top-left
        label_text = f"#{num_label} (f{f_num})"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.65
        thickness = 2
        (bw, bh), _ = cv2.getTextSize(label_text, font, font_scale, thickness)

        cv2.rectangle(thumb, (0, 0), (bw + 10, bh + 12), (0, 0, 0), -1)
        cv2.putText(thumb, label_text, (5, bh + 6), font, font_scale, (0, 255, 255), thickness, cv2.LINE_AA)

        # 1px border around each thumbnail
        cv2.rectangle(thumb, (0, 0), (tw - 1, th - 1), (70, 70, 70), 1)

        r = i // cols
        c = i % cols
        y = r * th
        x = c * tw
        sheet[y:y+th, x:x+tw] = thumb

        index_records.append({
            "number": num_label,
            "frame": f_num
        })

    cv2.imwrite(output_sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(f"Saved visibility sheet: {output_sheet} ({sheet_w}x{sheet_h}, {rows} rows x {cols} cols, {total_samples} frames)")

    df_index = pd.DataFrame(index_records)
    df_index.to_csv(output_csv, index=False)
    print(f"Saved visibility index: {output_csv} ({len(df_index)} entries)")

if __name__ == "__main__":
    main()
