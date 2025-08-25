import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

# List of video base names (without extension)
VIDEO_NAMES = ["video1", "video2", "video3"]

for video in VIDEO_NAMES:
    metrics_file = f"{video}_metrics.csv"
    labels_file = f"{video}_labels.csv"

    # Ensure both files exist
    if not os.path.isfile(metrics_file):
        print(f"Missing metrics file: {metrics_file}. Skipping {video}.")
        continue
    if not os.path.isfile(labels_file):
        print(f"Missing labels file: {labels_file}. Skipping {video}.")
        continue

    # Load metrics (skip header)
    data = np.loadtxt(metrics_file, delimiter=',', skiprows=1)
    displacement = data[:, 0]
    angle = data[:, 1]

    # Load labels (0/1 integers)
    labels = np.loadtxt(labels_file, dtype=int)

    # Align lengths by truncation or padding
    len_metrics = len(displacement)
    len_labels = len(labels)
    if len_metrics != len_labels:
        min_len = min(len_metrics, len_labels)
        print(f"Length mismatch for {video}: metrics={len_metrics} vs labels={len_labels}. Aligning to {min_len} frames.")
        displacement = displacement[:min_len]
        angle = angle[:min_len]
        labels = labels[:min_len]

    # Compute ROC for displacement
    fpr_disp, tpr_disp, _ = roc_curve(labels, displacement)
    auc_disp = auc(fpr_disp, tpr_disp)

    # Compute ROC for angle
    fpr_ang, tpr_ang, _ = roc_curve(labels, angle)
    auc_ang = auc(fpr_ang, tpr_ang)

    # Plot ROC curves
    plt.figure()
    plt.plot(fpr_disp, tpr_disp, label=f"Displacement (AUC={auc_disp:.2f})")
    plt.plot(fpr_ang, tpr_ang, label=f"Angle (AUC={auc_ang:.2f})")
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curves for {video}')
    plt.legend()
    plt.grid(True)
    output_png = f"{video}_roc.png"
    plt.tight_layout()
    plt.savefig(output_png)
    print(f"Saved ROC plot for {video} as {output_png}")
    plt.show()
