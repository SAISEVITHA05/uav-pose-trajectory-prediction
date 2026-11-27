import os
import sys
import cv2
import numpy as np
import pandas as pd

def is_cursor_box(x1, y1, x2, y2):
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    bw = x2 - x1
    bh = y2 - y1
    # Cursor is statically located at cx ~625, cy ~737 with size ~23x32 px
    return (610 <= cx <= 640) and (720 <= cy <= 755) and (bw <= 35) and (bh <= 45)

def main():
    tpl_path = "manual_check_multi/verification_template.csv"
    tracks_path = "tracks_multi.csv"
    frame_dir = "manual_check_multi"
    output_sheet = "eval_results/crop_sheet.jpg"
    output_index = "eval_results/crop_index.csv"
    output_clean_sheet = "eval_results/crop_sheet_clean.jpg"
    output_clean_index = "eval_results/crop_index_clean.csv"

    os.makedirs("eval_results", exist_ok=True)

    if not os.path.exists(tpl_path):
        print(f"Error: Template not found at {tpl_path}")
        sys.exit(1)
    if not os.path.exists(tracks_path):
        print(f"Error: Tracks not found at {tracks_path}")
        sys.exit(1)

    # 1. Load verification template and filter out track_id None / NaN
    df_tpl = pd.read_csv(tpl_path)
    valid_mask = df_tpl["track_id"].notna() & (~df_tpl["track_id"].astype(str).str.lower().isin(["none", "nan", ""]))
    valid_rows = df_tpl[valid_mask].copy()

    # 2. Load tracks to get bounding box coordinates (x1, y1, x2, y2)
    df_tracks = pd.read_csv(tracks_path)
    
    valid_rows["frame"] = valid_rows["frame"].astype(int)
    valid_rows["track_id"] = valid_rows["track_id"].astype(float).astype(int)
    df_tracks["frame"] = df_tracks["frame"].astype(int)
    df_tracks["track_id"] = df_tracks["track_id"].astype(float).astype(int)

    merged = pd.merge(valid_rows, df_tracks[["frame", "track_id", "x1", "y1", "x2", "y2"]], 
                      on=["frame", "track_id"], how="left")

    print(f"Total valid detection entries to crop: {len(merged)}")

    crops = []
    clean_crops = []
    index_records = []
    clean_index_records = []

    tile_size = 120
    cols = 10

    for idx, row in merged.iterrows():
        crop_num = len(crops) + 1
        frame_idx = int(row["frame"])
        track_id = int(row["track_id"])
        x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])

        is_cursor = is_cursor_box(x1, y1, x2, y2)

        # Determine frame image path
        img_name = f"frame_{frame_idx:04d}.jpg"
        img_path = os.path.join(frame_dir, img_name)

        if not os.path.exists(img_path):
            print(f"Warning: {img_path} not found, skipping crop #{crop_num}")
            continue

        img = cv2.imread(img_path)
        if img is None:
            print(f"Warning: Failed to load {img_path}, skipping crop #{crop_num}")
            continue

        img_h, img_w = img.shape[:2]

        # 20% padding
        bw = x2 - x1
        bh = y2 - y1
        pad_x = 0.20 * bw
        pad_y = 0.20 * bh

        xmin = max(0, int(round(x1 - pad_x)))
        ymin = max(0, int(round(y1 - pad_y)))
        xmax = min(img_w, int(round(x2 + pad_x)))
        ymax = min(img_h, int(round(y2 + pad_y)))

        if xmax <= xmin or ymax <= ymin:
            print(f"Warning: Invalid box dimensions for frame {frame_idx}, track {track_id}")
            crop = np.zeros((tile_size, tile_size, 3), dtype=np.uint8)
        else:
            crop = img[ymin:ymax, xmin:xmax]
            crop = cv2.resize(crop, (tile_size, tile_size), interpolation=cv2.INTER_LINEAR)

        crop_full = crop.copy()

        # Label on full sheet
        label_str = f"{crop_num} CURSOR" if is_cursor else str(crop_num)
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55 if is_cursor else 0.75
        thickness = 2
        (tw, th), baseline = cv2.getTextSize(label_str, font, font_scale, thickness)
        
        bg_color = (0, 0, 180) if is_cursor else (0, 0, 0)
        text_color = (255, 255, 255) if is_cursor else (0, 255, 255)

        cv2.rectangle(crop_full, (0, 0), (tw + 8, th + 8), bg_color, -1)
        cv2.putText(crop_full, label_str, (4, th + 4), font, font_scale, text_color, thickness, cv2.LINE_AA)
        
        # Border
        border_color = (0, 0, 255) if is_cursor else (50, 50, 50)
        cv2.rectangle(crop_full, (0, 0), (tile_size - 1, tile_size - 1), border_color, 1 if not is_cursor else 2)

        crops.append(crop_full)
        index_records.append({
            "number": crop_num,
            "frame": frame_idx,
            "track_id": track_id,
            "is_cursor": is_cursor
        })

        # Clean list (drones only)
        if not is_cursor:
            clean_num = len(clean_crops) + 1
            crop_clean = crop.copy()
            clean_label = str(clean_num)
            (ctw, cth), _ = cv2.getTextSize(clean_label, font, 0.75, 2)
            cv2.rectangle(crop_clean, (0, 0), (ctw + 8, cth + 8), (0, 0, 0), -1)
            cv2.putText(crop_clean, clean_label, (4, cth + 4), font, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.rectangle(crop_clean, (0, 0), (tile_size - 1, tile_size - 1), (50, 50, 50), 1)
            clean_crops.append(crop_clean)
            clean_index_records.append({
                "number": clean_num,
                "frame": frame_idx,
                "track_id": track_id,
                "original_number": crop_num
            })

    # Render full sheet (57 crops)
    total_crops = len(crops)
    rows = int(np.ceil(total_crops / cols))
    sheet_w = cols * tile_size
    sheet_h = rows * tile_size
    sheet = np.full((sheet_h, sheet_w, 3), 35, dtype=np.uint8)

    for i, c_img in enumerate(crops):
        r = i // cols
        c = i % cols
        y = r * tile_size
        x = c * tile_size
        sheet[y:y+tile_size, x:x+tile_size] = c_img

    cv2.imwrite(output_sheet, sheet, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved full crop sheet: {output_sheet} ({total_crops} crops, {sum(r['is_cursor'] for r in index_records)} cursor artifacts tagged)")

    df_index = pd.DataFrame(index_records)
    df_index.to_csv(output_index, index=False)
    print(f"Saved crop index: {output_index}")

    # Render clean sheet (18 genuine drone crops)
    clean_total = len(clean_crops)
    clean_rows = int(np.ceil(clean_total / cols))
    clean_h = clean_rows * tile_size
    sheet_clean = np.full((clean_h, sheet_w, 3), 35, dtype=np.uint8)

    for i, c_img in enumerate(clean_crops):
        r = i // cols
        c = i % cols
        y = r * tile_size
        x = c * tile_size
        sheet_clean[y:y+tile_size, x:x+tile_size] = c_img

    cv2.imwrite(output_clean_sheet, sheet_clean, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Saved clean drone crop sheet: {output_clean_sheet} ({clean_total} genuine drone crops)")

    df_clean_index = pd.DataFrame(clean_index_records)
    df_clean_index.to_csv(output_clean_index, index=False)
    print(f"Saved clean index: {output_clean_index}")

if __name__ == "__main__":
    main()
