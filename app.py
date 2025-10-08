import os
import subprocess
import sys
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
from werkzeug.utils import secure_filename

# --- 1. SETUP ---
app = Flask(__name__)
CORS(app)
UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'outputs'
SYNTHSEG_SCRIPT_PATH = os.path.join('scripts', 'commands', 'SynthSeg_predict.py') 
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# --- 2. THE API ENDPOINT ---
@app.route('/segment', methods=['POST'])
def segment_mri():
    if 'mri_file' not in request.files:
        return jsonify({'error': 'No file part in the request'}), 400
    file = request.files['mri_file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if file:
        filename = secure_filename(file.filename)
        input_path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(input_path)
        print(f"File saved to: {input_path}")
        
        output_seg_filename = filename.replace('.nii.gz', '_seg.nii.gz')
        output_seg_path = os.path.join(OUTPUT_FOLDER, output_seg_filename)
        output_vol_filename = filename.replace('.nii.gz', '_volumes.csv')
        output_vol_path = os.path.join(OUTPUT_FOLDER, output_vol_filename)

        # Build the command list, including the --cpu flag
        command = [
            sys.executable,
            SYNTHSEG_SCRIPT_PATH,
            '--i', input_path,
            '--o', output_seg_path,
            '--vol', output_vol_path,
            '--cpu'  # Added the --cpu flag here
        ]
        
        print(f"Running command: {' '.join(command)}")
        
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
            print("SynthSeg script finished successfully.")
            return jsonify({
                'message': 'Segmentation successful!',
                'segmentation_file': output_seg_filename,
                'volumes_file': output_vol_filename
            })
        except subprocess.CalledProcessError as e:
            print(f"Error running SynthSeg script: {e.stderr}")
            return jsonify({
                'error': 'An error occurred during segmentation.',
                'details': e.stderr
            }), 500

# --- Endpoints to serve the output files ---
@app.route('/outputs/<filename>')
def get_output_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)
    
# --- Run the server ---
if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)