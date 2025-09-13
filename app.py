from flask import Flask, request, jsonify, send_file, render_template
import os
import json
import geopandas as gpd
from inference import GeoTIFFInference
import tempfile
import shutil
import rasterio
import numpy as np

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = './uploads'
app.config['OUTPUT_FOLDER'] = './output'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 * 1024  # 16GB max

# Create directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['OUTPUT_FOLDER'], exist_ok=True)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    if file and (file.filename.endswith('.tif') or file.filename.endswith('.tiff')):
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)
        
        return jsonify({
            'message': 'File uploaded successfully',
            'filename': file.filename,
            'filepath': filepath
        })
    
    return jsonify({'error': 'Invalid file format'}), 400

# app.py - Update predict function with debugging
@app.route('/api/predict', methods=['POST'])
def predict():
    data = request.json
    filepath = data.get('filepath')
    debug = data.get('debug', False)
    
    if not filepath or not os.path.exists(filepath):
        return jsonify({'error': 'File not found'}), 404
    
    try:
        # Clear output directory
        for filename in os.listdir(app.config['OUTPUT_FOLDER']):
            file_path = os.path.join(app.config['OUTPUT_FOLDER'], filename)
            try:
                if os.path.isfile(file_path) or os.path.islink(file_path):
                    os.unlink(file_path)
                elif os.path.isdir(file_path):
                    shutil.rmtree(file_path)
            except Exception as e:
                print(f"Error deleting {file_path}: {e}")
        
        # Use the inference class
        inference = GeoTIFFInference('best_model.pth', app.config['OUTPUT_FOLDER'])
        
        # Run prediction with debugging
        raster_output = inference.predict_geotiff(filepath, debug=debug)
        
        if not raster_output:
            return jsonify({'error': 'Prediction failed'}), 500
        
        # Create annotated vector output only if we have non-background predictions
        vector_output = None
        if raster_output.endswith('.tif'):
            # Check if we have any non-zero predictions
            with rasterio.open(raster_output) as src:
                prediction = src.read(1)
                unique_classes = np.unique(prediction)
                
            if len(unique_classes) > 1 or (len(unique_classes) == 1 and unique_classes[0] != 0):
                vector_output = inference.create_annotated_vector_output(raster_output)
            else:
                vector_output = inference.create_diagnostic_output(raster_output)
        
        response_data = {
            'message': 'Prediction completed',
            'raster_output': os.path.basename(raster_output),
            'file_type': 'TIFF',
            'debug_mode': debug
        }
        
        if vector_output:
            response_data['vector_output'] = os.path.basename(vector_output)
            response_data['has_features'] = not any(x in vector_output for x in ['empty', 'diagnostic'])
        
        # List all output files
        output_files = []
        for f in os.listdir(app.config['OUTPUT_FOLDER']):
            if os.path.isfile(os.path.join(app.config['OUTPUT_FOLDER'], f)):
                output_files.append(f)
        response_data['all_outputs'] = output_files
        
        return jsonify(response_data)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/download/<filename>')
def download_file(filename):
    filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
    if os.path.exists(filepath):
        return send_file(filepath, as_attachment=True)
    return jsonify({'error': 'File not found'}), 404

@app.route('/api/list-outputs')
def list_outputs():
    files = []
    for filename in os.listdir(app.config['OUTPUT_FOLDER']):
        filepath = os.path.join(app.config['OUTPUT_FOLDER'], filename)
        if os.path.isfile(filepath):
            files.append({
                'name': filename,
                'size': os.path.getsize(filepath),
                'type': 'PNG' if filename.endswith('.png') else 'TIFF' if filename.endswith('.tif') else 'GEOJSON' if filename.endswith('.geojson') else 'OTHER'
            })
    return jsonify({'files': files})

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)