# Ground-Truth Labeling Guide (makesense.ai)

Follow these steps to inspect and correct the YOLO pre-labels on `drone_video.mp4` (`888x864`, `511` frames, sampled every 5th frame = `103` images).

## Class Definitions (Exact Index Order)
- **Class `0`**: `large_drone` (large foreground UAV)
- **Class `1`**: `small_drone` (smaller/distant UAV)

> **Important:** The pre-labels in `gt_prelabels/` were generated automatically at `conf=0.15` (`imgsz=960`) with a size heuristic (`width >= 100 px` or `area >= 6000 px^2` -> `0`, else `1`). Please verify every box, fix any swapped classes, remove any background false positives, and draw boxes for any missed drones.

---

## Step-by-Step in makesense.ai

1. **Open makesense.ai**
   - Go to [https://www.makesense.ai/](https://www.makesense.ai/) in your browser and click **Get Started**.

2. **Import Images (`gt_frames/`)**
   - Drag and drop (or select) **all `.jpg` files** from `gt_frames/` (`frame_0000.jpg` through `frame_0510.jpg`).
   - Click **Object Detection**.

3. **Define / Import Label Names (CRITICAL ORDER)**
   - In the **"Create label list"** screen, you can either:
     - Click the upload icon / **Load labels from file** and select `gt_prelabels/classes.txt`, **OR**
     - Add the two labels manually **in this exact order**:
       1. First label (ID `0`): `large_drone`
       2. Second label (ID `1`): `small_drone`
   - Click **Start project**.

4. **Import YOLO Pre-Labels (`gt_prelabels/`)**
   - In the top-left menu, click **Actions** -> **Import Annotations**.
   - Select **Multiple Files in YOLO format**.
   - Open `gt_prelabels/` and select **all `frame_*.txt` files** (do **not** upload `classes.txt` here; select only `frame_0000.txt` .. `frame_0510.txt`, e.g., click `frame_0000.txt`, Shift-click `frame_0510.txt` so `classes.txt` stays deselected).
   - Click **Open**. The existing boxes will appear on your images!

5. **Review & Correct All 103 Frames**
   - Use Left/Right arrow keys to step through every frame:
     - **Resize** loose boxes tightly around each visible drone.
     - **Fix class labels** (`large_drone` = `0`, `small_drone` = `1`) if misassigned or if a single drone was split into two overlapping boxes.
     - **Delete** any false-positive boxes on buildings, bridges, sky artifacts, or reflections.
     - **Draw** missing boxes when either drone is visible (even as a small dark speck) without a pre-label.
     - Leave frames with **zero visible drones** empty (0 boxes).

6. **Export Corrected Labels into `gt_labels/`**
   - Click **Actions** -> **Export Annotations**.
   - Select **"A .zip package containing files in YOLO format"** and click **Export**.
   - Unzip the downloaded archive directly into the **`gt_labels/`** folder in this project root so that `gt_labels/frame_0000.txt`, ..., `gt_labels/frame_0510.txt` exist (empty `.txt` files or missing `.txt` files for empty frames are fine — both will be treated cleanly, though exporting empty `.txt` files is preferred).

---

## Time-Split Discipline (`gt_split.csv`)
Do not leak test frames into training! The sampling manifest `gt_split.csv` locks the chronological split:
- **Train segment (`frame < 332`, first 65%)**: `67` sampled frames (`frame_0000.jpg` .. `frame_0330.jpg`). May be used for training in Step C4.
- **Test-only segment (`frame >= 332`, last 35%)**: `36` sampled frames (`frame_0335.jpg` .. `frame_0510.jpg`). Strictly **TEST ONLY** — never train or tune on these frames.

Once `gt_labels/` is populated, reply to continue with **Step B** (`eval_video_accuracy.py`) and **Step C**.
