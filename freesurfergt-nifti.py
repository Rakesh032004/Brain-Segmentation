import nibabel as nib
import os

input_mgz = r"C:\Users\Rakesh\Downloads\ABDM\Compressed\oasis_cs_freesurfer_disc1\disc1\OAS1_0026_MR1\mri\aparc+aseg.mgz"
output_nii = r"C:\Users\Rakesh\Downloads\ABDM\Compressed\oasis_cs_freesurfer_disc1\disc1\OAS1_0026_MR1\aparc+aseg.nii.gz"

img = nib.load(input_mgz)
nib.save(img, output_nii)

print(f"✅ Converted {input_mgz} → {output_nii}")
    