import os
import zipfile
import yaml

def prepare_subset(train_count=1500, val_count=300, out_dir="seraphim_subset"):
    os.makedirs(f"{out_dir}/train/images", exist_ok=True)
    os.makedirs(f"{out_dir}/train/labels", exist_ok=True)
    os.makedirs(f"{out_dir}/val/images", exist_ok=True)
    os.makedirs(f"{out_dir}/val/labels", exist_ok=True)

    print(f"Extracting {train_count} train samples...")
    train_img_zip = "seraphim-drone-dataset/train/images/batch_001.zip"
    train_lbl_zip = "seraphim-drone-dataset/train/labels/batch_001.zip"

    with zipfile.ZipFile(train_img_zip) as z_img, zipfile.ZipFile(train_lbl_zip) as z_lbl:
        img_names = set(z_img.namelist())
        lbl_names = set(z_lbl.namelist())
        
        extracted = 0
        for img_name in sorted(list(img_names)):
            base, ext = os.path.splitext(img_name)
            lbl_name = f"{base}.txt"
            if lbl_name in lbl_names:
                z_img.extract(img_name, f"{out_dir}/train/images")
                z_lbl.extract(lbl_name, f"{out_dir}/train/labels")
                extracted += 1
                if extracted >= train_count:
                    break
        print(f"Extracted {extracted} train image-label pairs.")

    print(f"Extracting {val_count} val samples...")
    val_img_zip = "seraphim-drone-dataset/test/images/batch_001.zip"
    val_lbl_zip = "seraphim-drone-dataset/test/labels/batch_001.zip"

    with zipfile.ZipFile(val_img_zip) as z_img, zipfile.ZipFile(val_lbl_zip) as z_lbl:
        img_names = set(z_img.namelist())
        lbl_names = set(z_lbl.namelist())
        
        extracted = 0
        for img_name in sorted(list(img_names)):
            base, ext = os.path.splitext(img_name)
            lbl_name = f"{base}.txt"
            if lbl_name in lbl_names:
                z_img.extract(img_name, f"{out_dir}/val/images")
                z_lbl.extract(lbl_name, f"{out_dir}/val/labels")
                extracted += 1
                if extracted >= val_count:
                    break
        print(f"Extracted {extracted} val image-label pairs.")

    # Create data.yaml
    data_yaml = {
        'path': os.path.abspath(out_dir).replace('\\', '/'),
        'train': 'train/images',
        'val': 'val/images',
        'names': {0: 'drone'}
    }
    
    yaml_path = os.path.join(out_dir, "data.yaml")
    with open(yaml_path, "w") as f:
        yaml.dump(data_yaml, f, sort_keys=False)
    print(f"Wrote {yaml_path}:")
    with open(yaml_path, "r") as f:
        print(f.read())

if __name__ == "__main__":
    prepare_subset()
