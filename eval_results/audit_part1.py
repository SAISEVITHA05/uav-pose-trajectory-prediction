import os
import sys
import hashlib
import glob
from collections import defaultdict
import re

def get_dir_size(path):
    total = 0
    try:
        for root, dirs, files in os.walk(path):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    total += os.path.getsize(fp)
                except OSError:
                    pass
    except OSError:
        pass
    return total

def get_file_hash(path, block_size=65536):
    hasher = hashlib.md5()
    try:
        with open(path, 'rb') as f:
            buf = f.read(block_size)
            while len(buf) > 0:
                hasher.update(buf)
                buf = f.read(block_size)
        return hasher.hexdigest()
    except OSError:
        return None

def analyze():
    # 1. Top-level items and sizes
    items = sorted(os.listdir('.'))
    top_level_info = []
    for item in items:
        if os.path.isdir(item):
            sz = get_dir_size(item)
            is_dir = True
        else:
            sz = os.path.getsize(item)
            is_dir = False
        top_level_info.append({
            'name': item,
            'is_dir': is_dir,
            'size_bytes': sz,
            'size_mb': sz / (1024 * 1024)
        })

    top_level_info.sort(key=lambda x: x['size_bytes'], reverse=True)

    print("=== TOP-LEVEL ITEMS (LARGEST FIRST) ===")
    for x in top_level_info:
        t = "DIR " if x['is_dir'] else "FILE"
        print(f"{x['size_mb']:10.2f} MB | {t} | {x['name']}")

    # 2. Check downloaded_negatives vs dataset_negatives
    print("\n=== CHECKING NEGATIVES DATASETS ===")
    vid_dir = "downloaded_negatives"
    ds_dir = "dataset_negatives"
    if os.path.exists(vid_dir):
        print(f"downloaded_negatives size: {get_dir_size(vid_dir)/(1024*1024):.2f} MB")
        vids = glob.glob(os.path.join(vid_dir, "**", "*.*"), recursive=True)
        print(f"Total files in downloaded_negatives: {len(vids)}")
    if os.path.exists(ds_dir):
        print(f"dataset_negatives size: {get_dir_size(ds_dir)/(1024*1024):.2f} MB")
        ds_imgs = glob.glob(os.path.join(ds_dir, "**", "*.jpg"), recursive=True) + glob.glob(os.path.join(ds_dir, "**", "*.png"), recursive=True)
        print(f"Total images in dataset_negatives: {len(ds_imgs)}")

    # 3. Check seraphim-drone-dataset vs seraphim_subset
    print("\n=== CHECKING SERAPHIM DATASETS ===")
    raw_ser = "seraphim-drone-dataset"
    sub_ser = "seraphim_subset"
    sub_neg = "seraphim_with_negatives"
    if os.path.exists(raw_ser):
        print(f"seraphim-drone-dataset size: {get_dir_size(raw_ser)/(1024*1024):.2f} MB")
    if os.path.exists(sub_ser):
        print(f"seraphim_subset size: {get_dir_size(sub_ser)/(1024*1024):.2f} MB")
    if os.path.exists(sub_neg):
        print(f"seraphim_with_negatives size: {get_dir_size(sub_neg)/(1024*1024):.2f} MB")

if __name__ == "__main__":
    analyze()
