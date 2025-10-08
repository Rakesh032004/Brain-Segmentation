import os
import glob
import csv
import numpy as np
import nibabel as nib
import pandas as pd
from scipy.ndimage import zoom
from scipy.spatial.distance import directed_hausdorff

# --- Configuration ---
GROUND_TRUTH_DIR = r".\data\oasis_dir"
PREDICTED_DIR = r".\output\oasis_output"
OUTPUT_CSV_PATH = "oasis_report.csv"

# *** THE KEY IMPROVEMENT ***
# We will evaluate ONLY on this standard list of major structures.
# This ensures we are grading the model on what it was primarily trained to do
# and avoids issues with label mismatches for obscure or inconsistent structures.
STANDARD_EVALUATION_LABELS = [
    2,   # Left-Cerebral-White-Matter
    3,   # Left-Cerebral-Cortex
    4,   # Left-Lateral-Ventricle
    7,   # Left-Cerebellum-White-Matter
    8,   # Left-Cerebellum-Cortex
    10,  # Left-Thalamus
    11,  # Left-Caudate
    12,  # Left-Putamen
    13,  # Left-Pallidum
    16,  # Brain-Stem
    17,  # Left-Hippocampus
    18,  # Left-Amygdala
    28,  # Left-VentralDC
    41,  # Right-Cerebral-White-Matter
    42,  # Right-Cerebral-Cortex
    43,  # Right-Lateral-Ventricle
    46,  # Right-Cerebellum-White-Matter
    47,  # Right-Cerebellum-Cortex
    49,  # Right-Thalamus
    50,  # Right-Caudate
    51,  # Right-Putamen
    52,  # Right-Pallidum
    53,  # Right-Hippocampus
    54,  # Right-Amygdala
    60   # Right-VentralDC
]


# --- Metric Calculation Functions (No changes needed here) ---
def calculate_metrics_for_label(gt_mask, pred_mask):
    """Calculates Dice, Precision, and Recall for a single label mask."""
    # (Code is identical to your previous version)
    gt_mask = gt_mask.astype(bool)
    pred_mask = pred_mask.astype(bool)
    intersection = np.sum(gt_mask & pred_mask)
    gt_sum = np.sum(gt_mask)
    pred_sum = np.sum(pred_mask)
    if (gt_sum + pred_sum) == 0:
        dice = 1.0
    else:
        dice = 2.0 * intersection / (gt_sum + pred_sum)
    if pred_sum == 0:
        precision = 1.0 if gt_sum == 0 else 0.0
    else:
        precision = intersection / pred_sum
    if gt_sum == 0:
        recall = 1.0 if pred_sum == 0 else 0.0
    else:
        recall = intersection / gt_sum
    return dice, precision, recall

def calculate_hausdorff_for_label(gt_mask, pred_mask, voxel_spacing):
    """Calculates the Hausdorff Distance for a single label mask."""
    # (Code is identical to your previous version)
    gt_mask = gt_mask.astype(bool)
    pred_mask = pred_mask.astype(bool)
    if not np.any(gt_mask) or not np.any(pred_mask):
        return np.nan
    gt_coords = np.argwhere(gt_mask) * voxel_spacing
    pred_coords = np.argwhere(pred_mask) * voxel_spacing
    if gt_coords.shape[0] == 0 or pred_coords.shape[0] == 0:
        return np.nan
    d_gt_to_pred = directed_hausdorff(gt_coords, pred_coords)[0]
    d_pred_to_gt = directed_hausdorff(pred_coords, gt_coords)[0]
    return max(d_gt_to_pred, d_pred_to_gt)

# --- Main Processing Logic ---

def process_subject(gt_path, pred_path):
    """Processes a single subject to calculate average metrics across all labels."""
    print(f"\n--- Processing Subject: {os.path.basename(gt_path)} ---")
    
    gt_nii = nib.load(gt_path)
    pred_nii = nib.load(pred_path)
    gt_data = np.squeeze(gt_nii.get_fdata()).astype(int)
    pred_data = np.squeeze(pred_nii.get_fdata()).astype(int)

    if gt_data.shape != pred_data.shape:
        print(f"[INFO] Resampling prediction from {pred_data.shape} to {gt_data.shape}")
        scale_factors = [g / p for g, p in zip(gt_data.shape, pred_data.shape)]
        pred_data = zoom(pred_data, zoom=scale_factors, order=0)

    voxel_spacing = gt_nii.header.get_zooms()[:3]
    
    subject_metrics = []
    
    # *** CHANGE IS HERE: Loop over the STANDARD_EVALUATION_LABELS list ***
    for label in STANDARD_EVALUATION_LABELS:
        gt_mask = (gt_data == label)
        pred_mask = (pred_data == label)
        
        # Only calculate if the structure exists in the ground truth
        if np.sum(gt_mask) > 0:
            dice, precision, recall = calculate_metrics_for_label(gt_mask, pred_mask)
            hd = calculate_hausdorff_for_label(gt_mask, pred_mask, voxel_spacing)
            
            subject_metrics.append({
                'Label': label,
                'Dice': dice,
                'Precision': precision,
                'Recall': recall,
                'Hausdorff_mm': hd
            })
    
    subject_df = pd.DataFrame(subject_metrics)
    
    average_metrics = {
        'Dice (Avg)': subject_df['Dice'].mean(),
        'Precision (Avg)': subject_df['Precision'].mean(),
        'Recall (Avg)': subject_df['Recall'].mean(),
        'Hausdorff (Avg mm)': np.nanmean(subject_df['Hausdorff_mm'])
    }
    
    return average_metrics

# --- Main Script Execution (No changes needed here) ---

if __name__ == "__main__":
    
    all_subject_results = []
    
    gt_files = sorted(glob.glob(os.path.join(GROUND_TRUTH_DIR, '*.nii.gz')))
    
    if not gt_files:
        raise FileNotFoundError(f"No ground truth files found in '{GROUND_TRUTH_DIR}'")
        
    print(f"Found {len(gt_files)} ground truth files. Starting evaluation...")
    
    for gt_file in gt_files:
        subject_id = os.path.basename(gt_file).replace('.nii.gz', '')
        pred_filename = subject_id + '_.nii.gz'
        pred_file = os.path.join(PREDICTED_DIR, pred_filename)
        
        if not os.path.exists(pred_file):
            print(f"[WARNING] Prediction file not found for {subject_id}. Expected: {pred_file}. Skipping.")
            continue
            
        avg_metrics = process_subject(gt_file, pred_file)
        avg_metrics['Subject ID'] = subject_id
        all_subject_results.append(avg_metrics)

    if not all_subject_results:
        print("\nNo subjects were processed. Exiting.")
    else:
        results_df = pd.DataFrame(all_subject_results)
        results_df = results_df[['Subject ID', 'Dice (Avg)', 'Precision (Avg)', 'Recall (Avg)', 'Hausdorff (Avg mm)']]
        
        mean_row = results_df.mean(numeric_only=True)
        std_row = results_df.std(numeric_only=True)
        
        mean_df = pd.DataFrame(mean_row).T
        mean_df['Subject ID'] = 'Mean'
        std_df = pd.DataFrame(std_row).T
        std_df['Subject ID'] = 'Std Dev'
        
        results_df = pd.concat([results_df, mean_df, std_df], ignore_index=True)
        
        results_df.to_csv(OUTPUT_CSV_PATH, index=False)
        
        print("\n\n--- CORRECTED OVERALL EVALUATION REPORT ---")
        print("\nPer-Subject Averages (Evaluated on Standard Labels):")
        print(results_df.to_string(index=False))
        
        print("\n\nSummary Statistics Across All Subjects:")
        print(results_df.describe().loc[['mean', 'std']])
        
        print(f"\n\n✅ Full report saved to: {OUTPUT_CSV_PATH}")