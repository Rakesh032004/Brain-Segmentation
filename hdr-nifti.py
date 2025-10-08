import os
import nibabel as nib
import glob

# --- Configuration ---
# Set the folder containing your .hdr/.img files
INPUT_FOLDER = r"C:\Users\Rakesh\Downloads\ABDM\Compressed\oasis_cross-sectional_disc1\disc1\OAS1_0021_MR1\PROCESSED\MPRAGE\T88_111" 
# Set the folder where you want to save the converted .nii.gz files
OUTPUT_FOLDER = r"C:\Users\Rakesh\Major_Project\Brain-Segmentation\output\oasis_output"

def convert_gfc_files_to_nifti(input_dir, output_dir):
    """
    Searches for all ANALYZE files containing '_gfc' in their name,
    converts them to NIfTI (.nii.gz) format, and saves them to an output folder.
    """
    
    # Create the output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    
    # Create the search pattern to find ONLY the _gfc header files
    search_pattern = os.path.join(input_dir, '**', '*_gfc.hdr')
    
    # Use glob to find all matching files recursively in all subdirectories
    hdr_files = glob.glob(search_pattern, recursive=True)
    
    if not hdr_files:
        print(f"Error: No '*_gfc.hdr' files found in '{input_dir}' or its subfolders.")
        print("Please ensure your INPUT_FOLDER is correct.")
        return
        
    print(f"Found {len(hdr_files)} high-quality '_gfc' scans to convert.")
    
    converted_count = 0
    for hdr_path in hdr_files:
        # Get the base filename without the extension (e.g., 'OAS1_0029_MR1_mpr_n3_anon_111_t88_gfc')
        base_name = os.path.basename(hdr_path).replace('.hdr', '')
        
        # The corresponding .img file is in the same directory
        img_path = hdr_path.replace('.hdr', '.img')
        
        if not os.path.exists(img_path):
            print(f"  [Warning] Missing .img file for {base_name}. Skipping.")
            continue
            
        try:
            # Load the ANALYZE image pair using the .hdr path
            print(f"\n  Processing: {base_name}")
            analyze_img = nib.load(hdr_path)
            
            # Define the new, clean output filename
            # Example: 'OAS1_0029_MR1_mpr_n3_anon_111_t88_gfc.nii.gz'
            nifti_filename = base_name + '.nii.gz'
            output_path = os.path.join(output_dir, nifti_filename)
            
            # Save the image in NIfTI format
            print(f"  > Converting and saving to: {output_path}")
            nib.save(analyze_img, output_path)
            
            converted_count += 1
            
        except Exception as e:
            print(f"  [Error] Failed to convert {base_name}: {e}")
            
    print(f"\n--- Conversion Complete ---")
    print(f"Successfully converted {converted_count} files.")
    print(f"Your final NIfTI files are located in: '{output_dir}'")


# --- Main Execution ---
if __name__ == "__main__":
    # Check if the required 'nibabel' library is installed
    try:
        import nibabel
    except ImportError:
        print("\nError: The 'nibabel' library is required for this script.")
        print("Please install it from your terminal with your virtual environment active:")
        print("pip install nibabel\n")
    else:
        convert_gfc_files_to_nifti(INPUT_FOLDER, OUTPUT_FOLDER)