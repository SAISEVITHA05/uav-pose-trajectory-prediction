import os, sys, cv2
from collections import defaultdict, deque
os.environ["YOLO_CONFIG_DIR"] = os.path.abspath(".ultralytics")
from ultralytics import YOLO

W = "runs/detect/runs_drone/yolov8n_seraphim/weights/best.pt"
SRC = "eval_results/drone_video_masked.mp4"

def render(conf, out_path, label):
    model = YOLO(W)
    cap = cv2.VideoCapture(SRC)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    out = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    trails = defaultdict(lambda: deque(maxlen=20))
    n = 0
    for r in model.track(source=SRC, imgsz=960, conf=conf, tracker="botsort.yaml",
                         persist=True, stream=True, verbose=False):
        f = r.orig_img.copy()
        if r.boxes is not None and r.boxes.id is not None:
            for b, tid, c in zip(r.boxes.xyxy.cpu().numpy(),
                                 r.boxes.id.int().cpu().tolist(),
                                 r.boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = map(int, b)
                col = ((tid * 67) % 255, (tid * 131) % 255, (tid * 199) % 255)
                cv2.rectangle(f, (x1, y1), (x2, y2), col, 2)
                cv2.putText(f, f"ID {tid} {c:.2f}", (x1, max(15, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
                trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
                pts = list(trails[tid])
                for i in range(1, len(pts)):
                    cv2.line(f, pts[i - 1], pts[i], col, 2)
        cv2.putText(f, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        out.write(f)
        n += 1
    out.release()
    print(f"Saved {out_path} ({n} frames)")

render(0.15, "eval_results/demo_best.mp4", "C2: conf 0.15 (best)")
render(0.25, "eval_results/demo_baseline.mp4", "C0: conf 0.25 (baseline)")