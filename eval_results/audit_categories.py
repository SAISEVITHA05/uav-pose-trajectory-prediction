import os
import glob
import pandas as pd

def categorize_all():
    items = sorted(os.listdir('.'))
    
    # User's ALWAYS KEEP rules:
    # - drone_video.mp4, drone_image.jpg, yolov8n.pt
    # - runs/detect/runs_drone/yolov8n_seraphim/ and runs/detect/runs_drone/yolov8n_seraphim_negatives_v2/
    # - negatives/, dataset_negatives/
    # - seraphim_subset/, seraphim_with_negatives/
    # - gt_frames/, gt_prelabels/, gt_labels/, gt_split.csv, README_labeling.md
    # - manual_check_multi/, eval_results/
    # - Synthetic-UAV-Flight-Trajectories/ and all .pt LSTM weights
    # - all .py scripts used by final pipeline: detect_all.py, track_multi.py, stabilize.py, drone_state.py,
    #   predict_multi_v3.py, multi_drone_overlay.py, training.py, training_v2.py, traj2d_model.py,
    #   extract_gt_frames.py, eval_*.py, train_*.py, benchmark_*.py, arbitration_benchmark*.py,
    #   download_and_extract_negatives.py, prepare_*.py
    # - all results CSVs and PNG figures, multi_drone_overlay.mp4
    # - paper-1.pdf, paper-2.pdf, ppt-1.pdf, ppt-1.pptx
    
    always_keep_names = {
        'drone_video.mp4', 'drone_image.jpg', 'yolov8n.pt',
        'negatives', 'dataset_negatives',
        'seraphim_subset', 'seraphim_with_negatives',
        'gt_frames', 'gt_prelabels', 'gt_labels', 'gt_split.csv', 'README_labeling.md',
        'manual_check_multi', 'eval_results',
        'Synthetic-UAV-Flight-Trajectories',
        'paper-1.pdf', 'paper-2.pdf', 'ppt-1.pdf', 'ppt-1.pptx',
        'multi_drone_overlay.mp4',
        'tracks_multi.csv', 'tracks_stabilized.csv', 'drone_states.csv',
        'bus.jpg' # needed by detect_all.py test
    }
    
    rows = []
    for item in items:
        # compute size
        if os.path.isdir(item):
            sz = sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(item) for f in fs)
            is_dir = True
        else:
            sz = os.path.getsize(item)
            is_dir = False
        sz_mb = sz / (1024 * 1024)
        
        # Determine group
        group = None
        reason = ""
        recreated_by = ""

        # Check ALWAYS KEEP
        if item in always_keep_names:
            group = "KEEP"
            reason = "Core project asset / designated ALWAYS KEEP"
        elif item.endswith('.pt'):
            group = "KEEP"
            reason = "LSTM / YOLO weights checkpoint"
        elif item in ['detect_all.py', 'track_multi.py', 'stabilize.py', 'drone_state.py',
                      'predict_multi_v3.py', 'multi_drone_overlay.py', 'training.py',
                      'training_v2.py', 'traj2d_model.py', 'extract_gt_frames.py',
                      'download_and_extract_negatives.py']:
            group = "KEEP"
            reason = "Pipeline / training core script"
        elif item.startswith(('eval_', 'train_', 'benchmark_', 'arbitration_benchmark', 'prepare_')):
            group = "KEEP"
            reason = "Evaluation, benchmark, or training script"
        elif item.endswith(('.csv', '.png')) and not item.startswith('scratch_') and not 'crossing_test_flight' in item:
            group = "KEEP"
            reason = "Report figure or results benchmark CSV"
        elif item == 'runs':
            # runs has both KEEP and ARCHIVE subfolders!
            group = "KEEP (partial)"
            reason = "Contains KEEP weights (yolov8n_seraphim, negatives_v2) + transient val runs to archive/delete"
        elif item == '__pycache__':
            group = "DELETE"
            reason = "Python bytecode cache"
            recreated_by = "Automatic on python import"
        elif item == 'downloaded_negatives':
            group = "DELETE"
            reason = "Raw downloaded video clips (all 120 videos already extracted into dataset_negatives/)"
            recreated_by = "download_and_extract_negatives.py"
        elif item == 'seraphim-drone-dataset':
            group = "ARCHIVE / DELETE"
            reason = "8.7 GB raw full dataset; training subset and val split already extracted into seraphim_subset/ & seraphim_with_negatives/"
            recreated_by = "git clone https://huggingface.co/datasets/seraphim-uav/seraphim-drone-dataset"
        elif item in ['annotated_output.mp4', 'prediction_overlay.mp4']:
            group = "ARCHIVE"
            reason = "Old outputs from obsolete 356-frame clip"
            recreated_by = "Superseded by multi_drone_overlay.mp4 / demo_detection.mp4"
        elif item == 'manual_check':
            group = "ARCHIVE"
            reason = "Old 60-frame check for obsolete 356-frame clip (superseded by manual_check_multi/)"
            recreated_by = "multi_drone_overlay.py (old run)"
        elif item in ['scratch_check_crossing.py', 'scratch_find_crossing.py', 'scratch_plot_crossing.py']:
            group = "ARCHIVE"
            reason = "Scratch exploration scripts for flight trajectory crossings"
            recreated_by = "N/A"
        elif item.startswith('crossing_test_flight_'):
            group = "ARCHIVE"
            reason = "Scratch trajectory crossing visualization plots"
            recreated_by = "scratch_plot_crossing.py"
        elif item in ['predict_multi.py', 'predict_multi_v2.py']:
            group = "ARCHIVE"
            reason = "Superseded trajectory prediction versions (current is predict_multi_v3.py)"
            recreated_by = "N/A"
        elif item == 'video_pipeline.py':
            group = "ARCHIVE"
            reason = "Older single-drone pipeline script (superseded by track_multi.py / detect_all.py)"
            recreated_by = "N/A"
        elif item == 'tracks.csv':
            group = "ARCHIVE"
            reason = "Old single-drone 356-frame track file (superseded by tracks_multi.csv)"
            recreated_by = "video_pipeline.py"
        elif item == 'negatives_annotated':
            group = "ARCHIVE"
            reason = "Annotated visual check outputs from eval_negatives.py"
            recreated_by = "eval_negatives.py"
        elif item in ['test_drone_image_result.jpg', 'test_bus_image_result.jpg', 'drone_detection_result.jpg']:
            group = "ARCHIVE"
            reason = "Transient sample detection output images"
            recreated_by = "detect_all.py / drone_detect_demo.py"
        elif item in ['.ultralytics', '.vscode']:
            group = "KEEP"
            reason = "IDE / Ultralytics configuration directories"
        elif item in ['compute_manual_accuracy.py', 'drone_detect_demo.py', 'yolo_uav_quickstart.py']:
            group = "KEEP"
            reason = "Utility / demonstration scripts"
        else:
            group = "ARCHIVE"
            reason = "Extra unreferenced file"

        rows.append({
            'name': item,
            'is_dir': is_dir,
            'size_mb': sz_mb,
            'group': group,
            'reason': reason,
            'recreated_by': recreated_by
        })

    df = pd.DataFrame(rows)
    df.sort_values(by='size_mb', ascending=False, inplace=True)
    return df

if __name__ == '__main__':
    df = categorize_all()
    print(df.to_string())
