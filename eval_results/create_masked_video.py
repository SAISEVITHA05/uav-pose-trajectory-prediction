import os
import cv2
import numpy as np

def create_masked_video():
    input_path = "drone_video.mp4"
    output_path = "eval_results/drone_video_masked.mp4"
    note_path = "eval_results/cursor_mask_note.txt"

    cap = cv2.VideoCapture(input_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0088
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    # Cursor bounding region at ~(625, 737)
    # x: 612..640, y: 718..756
    x1, x2 = 612, 640
    y1, y2 = 718, 756
    pad = 5

    masked_frame_count = 0

    for frame_idx in range(total_frames):
        ret, frame = cap.read()
        if not ret:
            break

        # Apply mask only for frames 0 through 394 where the cursor is present
        if frame_idx <= 394:
            masked_frame_count += 1
            # Sample surrounding border pixels (5-pixel ring)
            ring = np.concatenate([
                frame[max(0, y1-pad):y1, max(0, x1-pad):min(width, x2+pad)].reshape(-1, 3),
                frame[y2:min(height, y2+pad), max(0, x1-pad):min(width, x2+pad)].reshape(-1, 3),
                frame[y1:y2, max(0, x1-pad):x1].reshape(-1, 3),
                frame[y1:y2, x2:min(width, x2+pad)].reshape(-1, 3)
            ], axis=0)

            med_bgr = np.median(ring, axis=0).astype(np.uint8)

            # Fill cursor box with median color
            frame[y1:y2, x1:x2] = med_bgr

            # Smooth border transition with a soft 3x3 blur on the patch
            sub_y1, sub_y2 = max(0, y1-2), min(height, y2+2)
            sub_x1, sub_x2 = max(0, x1-2), min(width, x2+2)
            frame[sub_y1:sub_y2, sub_x1:sub_x2] = cv2.GaussianBlur(frame[sub_y1:sub_y2, sub_x1:sub_x2], (3, 3), 0)

        out.write(frame)

    cap.release()
    out.release()

    print(f"Created masked video: {output_path} ({total_frames} frames, {width}x{height}, {fps:.2f} fps)")
    print(f"Masked cursor on frames 0 to {min(394, total_frames-1)} ({masked_frame_count} frames)")

    # Document in cursor_mask_note.txt
    with open(note_path, "w", encoding="utf-8") as f:
        f.write("CURSOR MASK DOCUMENTATION\n")
        f.write("=========================\n")
        f.write(f"Source video: {input_path} ({width}x{height}, {fps:.2f} fps, {total_frames} frames)\n")
        f.write(f"Masked video: {output_path}\n")
        f.write("Cursor artifact location: center ~(625, 737), box [x: 612..640, y: 718..756] (width=28px, height=38px)\n")
        f.write(f"Active frames masked: 0 to 394 (total {masked_frame_count} frames)\n")
        f.write("Masking method: Filled bounding box with surrounding 5-pixel ring median BGR colour, soft Gaussian blended.\n")
        f.write("Purpose: Eliminates Windows mouse pointer screen-recording artifact from detector input so all evaluation reflects true drone detection.\n")

    print(f"Wrote documentation to {note_path}")

if __name__ == "__main__":
    create_masked_video()
