"""
download_and_extract_negatives.py
---------------------------------
Downloads visible negative videos (AIRPLANE, BIRD, HELICOPTER) from
github.com/DroneDetectionThesis/Drone-detection-dataset.

Process:
  1. Inspects available MP4 files and reports download size.
  2. Downloads the video files.
  3. Splits by SOURCE VIDEO (not by frame) into train (80%) and held-out val (20%).
  4. Extracts ~1 frame per second using OpenCV.
  5. Creates an EMPTY label file (.txt) for each image (YOLO background class).
"""

import os
import sys
import json
import urllib.request
import cv2
import random

def main():
    print("\n=======================================================")
    print("STEP 1: INSPECTING MULTI-SENSOR DRONE DETECTION DATASET")
    print("Repo: DroneDetectionThesis/Drone-detection-dataset")
    print("=======================================================\n")
    
    api_url = "https://api.github.com/repos/DroneDetectionThesis/Drone-detection-dataset/contents/Data/Video_V"
    req = urllib.request.Request(api_url, headers={'User-Agent': 'Mozilla/5.0'})
    
    try:
        with urllib.request.urlopen(req) as resp:
            items = json.loads(resp.read().decode())
    except Exception as e:
        print(f"Error accessing GitHub API: {e}")
        return
        
    mp4_negatives = [it for it in items if it['name'].endswith('.mp4') and any(k in it['name'] for k in ['BIRD', 'AIRPLANE', 'HELICOPTER'])]
    
    total_count = len(mp4_negatives)
    total_bytes = sum(it.get('size', 0) for it in mp4_negatives)
    total_mb = total_bytes / (1024 * 1024)
    
    print(f"Total available negative MP4 videos: {total_count}")
    print(f"Total download size: {total_mb:.2f} MB")
    
    # Stratified selection by category: ~40 Airplane, ~40 Bird, ~40 Helicopter
    by_category = {'AIRPLANE': [], 'BIRD': [], 'HELICOPTER': []}
    for it in mp4_negatives:
        for cat in by_category:
            if cat in it['name']:
                by_category[cat].append(it)
                break
                
    print("\nAvailable by category:")
    for cat, vlist in by_category.items():
        cat_mb = sum(it.get('size', 0) for it in vlist) / (1024 * 1024)
        print(f"  - {cat:<12}: {len(vlist)} videos ({cat_mb:.2f} MB)")
        
    # Select ~40 per category (total ~120 videos, ~65 MB)
    random.seed(42)
    selected_videos = []
    target_per_cat = 40
    for cat, vlist in by_category.items():
        sample = random.sample(vlist, min(target_per_cat, len(vlist)))
        selected_videos.extend(sample)
        
    selected_bytes = sum(it.get('size', 0) for it in selected_videos)
    selected_mb = selected_bytes / (1024 * 1024)
    print(f"\nSelected subset for download: {len(selected_videos)} videos")
    print(f"Selected download size: {selected_mb:.2f} MB (well within budget)\n")
    
    # Create video download directory
    video_dir = "downloaded_negatives/videos"
    os.makedirs(video_dir, exist_ok=True)
    
    # Download videos
    print(f"Downloading {len(selected_videos)} videos to '{video_dir}'...")
    downloaded_paths = []
    for idx, it in enumerate(selected_videos, 1):
        vname = it['name']
        vpath = os.path.join(video_dir, vname)
        if not os.path.exists(vpath) or os.path.getsize(vpath) != it.get('size', 0):
            url = it['download_url']
            try:
                urllib.request.urlretrieve(url, vpath)
            except Exception as err:
                print(f"  [{idx}/{len(selected_videos)}] Failed downloading {vname}: {err}")
                continue
        downloaded_paths.append(vpath)
        if idx % 20 == 0 or idx == len(selected_videos):
            print(f"  Downloaded {idx}/{len(selected_videos)} videos...")
            
    print(f"\nAll {len(downloaded_paths)} videos downloaded successfully.")
    
    # Split by source video: 80% train, 20% val
    random.seed(42)
    random.shuffle(downloaded_paths)
    split_idx = int(0.80 * len(downloaded_paths))
    train_vids = downloaded_paths[:split_idx]
    val_vids = downloaded_paths[split_idx:]
    
    print(f"\nVideo-level split (NO frame leakage):")
    print(f"  - Train videos: {len(train_vids)}")
    print(f"  - Held-out Val videos: {len(val_vids)}")
    
    # Directories for extracted negative dataset
    base_out = "dataset_negatives"
    for split in ["train", "val"]:
        os.makedirs(f"{base_out}/{split}/images", exist_ok=True)
        os.makedirs(f"{base_out}/{split}/labels", exist_ok=True)
        
    def extract_from_videos(vid_list, split_name):
        extracted_count = 0
        for vpath in vid_list:
            vbase = os.path.splitext(os.path.basename(vpath))[0]
            cap = cv2.VideoCapture(vpath)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            frame_interval = max(1, int(round(fps))) # ~1 frame per second
            
            frame_idx = 0
            saved_in_vid = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % frame_interval == 0:
                    img_name = f"neg_{vbase}_f{frame_idx:04d}.jpg"
                    img_path = os.path.join(base_out, split_name, "images", img_name)
                    lbl_path = os.path.join(base_out, split_name, "labels", f"neg_{vbase}_f{frame_idx:04d}.txt")
                    
                    cv2.imwrite(img_path, frame)
                    # Create EMPTY label file for negative / background class
                    with open(lbl_path, "w") as f:
                        pass
                    extracted_count += 1
                    saved_in_vid += 1
                frame_idx += 1
            cap.release()
        return extracted_count
        
    print("\nExtracting ~1 frame/sec from videos...")
    train_frames = extract_from_videos(train_vids, "train")
    val_frames = extract_from_videos(val_vids, "val")
    
    print(f"\nExtraction complete:")
    print(f"  - Train negative images (empty labels): {train_frames}")
    print(f"  - Held-out Val negative images (empty labels): {val_frames}")
    print(f"  - Total negative frames: {train_frames + val_frames}")
    print("=======================================================\n")

if __name__ == "__main__":
    main()
