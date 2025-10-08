import nibabel as nib
import numpy as np
gt_img = nib.load(r"data\IBSR_01_ana.nii.gz")
pred_img = nib.load(r"output\IBSR_01_ana_segmented_resized.nii.gz")

print("GT shape:", gt_img.shape)
print("Pred shape:", pred_img.shape)
print("Same affine?", np.allclose(gt_img.affine, pred_img.affine))
