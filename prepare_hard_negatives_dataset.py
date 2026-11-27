"""
prepare_hard_negatives_dataset.py
---------------------------------
Creates a copy of the Seraphim drone dataset merged with hard negatives:
  - 1,500 positive drone images + labels (from seraphim_subset)
  - 980 hard negative images + empty label files (from dataset_negatives/train)
Total training samples: 2,480 images (60.5% drones, 39.5% hard negatives).

Validation:
  - 300 held-out drone images (from seraphim_subset/val) to verify mAP50 stability.
Creates data_with_negatives.yaml.
"""

import os
import shutil
import yaml

def main():
    out_dir = "seraphim_with_negatives"
    for split in ["train", "val"]:
        os.makedirs(f"{out_dir}/{split}/images", exist_ok=True)
        os.makedirs(f"{out_dir}/{split}/labels", exist_ok=True)
        
    print("\n=======================================================")
    print(f"PREPARING MERGED DATASET: {out_dir}")
    print("=======================================================\n")
    
    # 1. Copy positive drone training samples
    src_drone_train_img = "seraphim_subset/train/images"
    src_drone_train_lbl = "seraphim_subset/train/labels"
    drone_train_files = [f for f in os.listdir(src_drone_train_img) if f.endswith(('.jpg', '.png'))]
    print(f"Copying {len(drone_train_files)} positive drone training samples...")
    for f in drone_train_files:
        shutil.copy2(os.path.join(src_drone_train_img, f), os.path.join(out_dir, "train/images", f))
        base = os.path.splitext(f)[0]
        lbl_file = f"{base}.txt"
        shutil.copy2(os.path.join(src_drone_train_lbl, lbl_file), os.path.join(out_dir, "train/labels", lbl_file))
        
    # 2. Copy hard negative training samples (empty labels)
    src_neg_train_img = "dataset_negatives/train/images"
    src_neg_train_lbl = "dataset_negatives/train/labels"
    neg_train_files = [f for f in os.listdir(src_neg_train_img) if f.endswith(('.jpg', '.png'))]
    print(f"Copying {len(neg_train_files)} hard negative training samples...")
    for f in neg_train_files:
        shutil.copy2(os.path.join(src_neg_train_img, f), os.path.join(out_dir, "train/images", f))
        base = os.path.splitext(f)[0]
        lbl_file = f"{base}.txt"
        shutil.copy2(os.path.join(src_neg_train_lbl, lbl_file), os.path.join(out_dir, "train/labels", lbl_file))
        
    # 3. Copy held-out positive drone validation samples
    src_drone_val_img = "seraphim_subset/val/images"
    src_drone_val_lbl = "seraphim_subset/val/labels"
    drone_val_files = [f for f in os.listdir(src_drone_val_img) if f.endswith(('.jpg', '.png'))]
    print(f"Copying {len(drone_val_files)} positive drone validation samples...")
    for f in drone_val_files:
        shutil.copy2(os.path.join(src_drone_val_img, f), os.path.join(out_dir, "val/images", f))
        base = os.path.splitext(f)[0]
        lbl_file = f"{base}.txt"
        shutil.copy2(os.path.join(src_drone_val_lbl, lbl_file), os.path.join(out_dir, "val/labels", lbl_file))
        
    # Create data_with_negatives.yaml
    data_yaml = {
        'path': os.path.abspath(out_dir).replace('\\', '/'),
        'train': 'train/images',
        'val': 'val/images',
        'names': {0: 'drone'}
    }
    
    yaml_path = os.path.join(out_dir, "data_with_negatives.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False)
        
    print(f"\nWrote dataset config to {yaml_path}")
    print(f"Total Train Images: {len(drone_train_files) + len(neg_train_files)} ({len(drone_train_files)} drones + {len(neg_train_files)} negatives)")
    print(f"Total Val Images:   {len(drone_val_files)} (Seraphim held-out split)")
    print("=======================================================\n")

if __name__ == "__main__":
    main()
