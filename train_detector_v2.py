"""
train_detector_v2.py
--------------------
Gentle fine-tuning of YOLOv8n from runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt
on seraphim_with_negatives (1500 drones + 1054 hard negatives).

Why v2?
The previous 2-epoch run used Ultralytics defaults (lr0=0.01, warmup_epochs=3.0, warmup_bias_lr=0.1),
which shocked the pre-trained drone weights in Epoch 1 (mAP50 dropped 0.8185 -> 0.4490 -> 0.6127).
Here we use a low fine-tuning LR (lr0=0.001, warmup_epochs=0.0, epochs=4, imgsz=320, batch=16)
within the ~30-min CPU budget so drone accuracy does not collapse while learning background suppression.
"""

import os
import time
import glob
import pandas as pd

os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO

def evaluate_neg_paths(model, image_paths, conf=0.25):
    fa_imgs = 0
    fa_boxes = 0
    details = []
    for p in image_paths:
        res = model.predict(source=p, conf=conf, imgsz=320, verbose=False)[0]
        n = len(res.boxes)
        fa_boxes += n
        if n > 0:
            fa_imgs += 1
            max_c = float(res.boxes.conf.max().cpu().numpy())
            details.append((os.path.basename(p), n, max_c))
    rate = (100.0 * fa_imgs / len(image_paths)) if image_paths else 0.0
    return fa_imgs, fa_boxes, rate, details

def main():
    print("\n=======================================================")
    print("GENTLE HARD-NEGATIVE FINE-TUNING (v2 - NO WARMUP SHOCK)")
    print("=======================================================\n")

    data_yaml = os.path.abspath("seraphim_with_negatives/data_with_negatives.yaml")
    base_weights = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
    model = YOLO(base_weights)

    t0 = time.time()
    model.train(
        data=data_yaml,
        epochs=4,
        time=0.40,            # 24 min hard cap on CPU
        imgsz=320,
        batch=16,
        lr0=0.001,            # 10x lower LR to prevent catastrophic forgetting
        lrf=0.1,
        warmup_epochs=0.0,    # Do not shock converged bias weights
        device="cpu",
        workers=2,
        project="runs_drone",
        name="yolov8n_seraphim_negatives_v2",
        exist_ok=True,
        plots=True,
        save=True
    )
    elapsed = time.time() - t0
    print(f"\nTraining finished in {elapsed:.1f}s ({elapsed/60:.2f} mins).")

    new_w = "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/weights/best.pt"
    if not os.path.exists(new_w):
        new_w = "runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/weights/last.pt"
    print(f"Evaluating weights: {new_w}")

    m_base = YOLO(base_weights)
    m_new = YOLO(new_w)

    # 1. Seraphim held-out split
    v_new = m_new.val(data=data_yaml, imgsz=320, batch=16, device="cpu", split="val", verbose=False)
    p_new = float(v_new.results_dict.get("metrics/precision(B)", 0.0))
    r_new = float(v_new.results_dict.get("metrics/recall(B)", 0.0))
    m50_new = float(v_new.results_dict.get("metrics/mAP50(B)", 0.0))

    # 2. Held-out negative videos (262 frames)
    val_negs = sorted(glob.glob("dataset_negatives/val/images/*.jpg"))
    b_fa, b_boxes, b_rate, _ = evaluate_neg_paths(m_base, val_negs, conf=0.25)
    n_fa, n_boxes, n_rate, _ = evaluate_neg_paths(m_new, val_negs, conf=0.25)

    # 3. 10 test images (negatives/)
    test_negs = sorted(glob.glob("negatives/*.png") + glob.glob("negatives/*.jpg"))
    tb_fa, tb_boxes, tb_rate, tb_det = evaluate_neg_paths(m_base, test_negs, conf=0.25)
    tn_fa, tn_boxes, tn_rate, tn_det = evaluate_neg_paths(m_new, test_negs, conf=0.25)

    # 4. Positive checks: drone_image.jpg
    di_res = m_new.predict("drone_image.jpg", conf=0.25, verbose=False)[0]
    di_confs = [round(float(b.conf[0]), 3) for b in di_res.boxes]

    print(f"\nSeraphim Val (v2): P={p_new:.4f}, R={r_new:.4f}, mAP50={m50_new:.4f}")
    print(f"Held-out Neg (262 frames): Base={b_rate:.1f}% ({b_fa}/262) | New_v2={n_rate:.1f}% ({n_fa}/262)")
    print(f"Test 10 Images (negatives/): Base={tb_rate:.1f}% ({tb_fa}/10) | New_v2={tn_rate:.1f}% ({tn_fa}/10)")
    print(f"  New_v2 Test 10 false alarms: {tn_det}")
    print(f"drone_image.jpg detections (New_v2): {di_confs}")

    pd.DataFrame([
        {"Model": "Baseline (best.pt)", "Precision": 0.8589, "Recall": 0.7443, "mAP50": 0.8185,
         "HeldOut_Neg_FA": f"{b_rate:.1f}% ({b_fa}/262)", "Test10_FA": f"{tb_rate:.1f}% ({tb_fa}/10)"},
        {"Model": "Neg_v1 (2ep lr=0.01 shock)", "Precision": 0.6963, "Recall": 0.5566, "mAP50": 0.6127,
         "HeldOut_Neg_FA": "57.6% (151/262)", "Test10_FA": "60.0% (6/10)"},
        {"Model": "Neg_v2 (4ep lr=0.001 gentle)", "Precision": round(p_new, 4), "Recall": round(r_new, 4), "mAP50": round(m50_new, 4),
         "HeldOut_Neg_FA": f"{n_rate:.1f}% ({n_fa}/262)", "Test10_FA": f"{tn_rate:.1f}% ({tn_fa}/10)"},
    ]).to_csv("hard_negatives_v2_comparison.csv", index=False)

if __name__ == "__main__":
    main()
