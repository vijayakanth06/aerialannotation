# inference.py - Complete version with all necessary methods
import torch
import numpy as np
import rasterio
from rasterio.windows import Window
import json
from tqdm import tqdm
import segmentation_models_pytorch as smp
from torch.utils.data import Dataset, DataLoader
import geopandas as gpd
from shapely.geometry import shape, Polygon, MultiPolygon
import cv2
import os
from PIL import Image
import tempfile
from skimage import measure
import pandas as pd
from scipy import ndimage
import matplotlib
matplotlib.use('Agg')  # Use non-GUI backend
import matplotlib.pyplot as plt

class GeoTIFFInference:
    def __init__(self, model_path, output_dir):
        self.model_path = model_path
        self.output_dir = output_dir
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Load model with metadata
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Get model parameters from checkpoint
        self.in_channels = checkpoint.get('num_bands', 4)
        self.num_classes = checkpoint.get('num_classes', 10)
        
        print(f"Loading model with {self.in_channels} input channels and {self.num_classes} output classes")
        
        # Load model
        self.model = smp.Unet(
            encoder_name='efficientnet-b0',
            encoder_weights=None,
            in_channels=self.in_channels,
            classes=self.num_classes,
        )
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        os.makedirs(output_dir, exist_ok=True)
    
    def debug_input_data(self, tile, window):
        """Debug and visualize input data"""
        debug_dir = os.path.join(self.output_dir, 'debug')
        os.makedirs(debug_dir, exist_ok=True)
        
        print(f"Tile shape: {tile.shape}, dtype: {tile.dtype}")
        print(f"Tile stats - Min: {tile.min():.3f}, Max: {tile.max():.3f}, Mean: {tile.mean():.3f}")
        
        # Save raw data as numpy files instead of using matplotlib
        np.save(os.path.join(debug_dir, f'tile_window_{window.col_off}_{window.row_off}.npy'), tile)
        
        # Create simple text debug info
        with open(os.path.join(debug_dir, f'debug_window_{window.col_off}_{window.row_off}.txt'), 'w') as f:
            f.write(f"Tile shape: {tile.shape}\n")
            f.write(f"Data type: {tile.dtype}\n")
            f.write(f"Min: {tile.min():.3f}\n")
            f.write(f"Max: {tile.max():.3f}\n")
            f.write(f"Mean: {tile.mean():.3f}\n")
            for i in range(tile.shape[0]):
                band = tile[i]
                f.write(f"Band {i}: min={band.min():.3f}, max={band.max():.3f}, mean={band.mean():.3f}\n")
    
    def predict_geotiff(self, tif_path, tile_size=256, overlap=0.1, debug=False):
        """Predict segmentation for entire GeoTIFF with debugging"""
        try:
            with rasterio.open(tif_path) as src:
                height, width = src.height, src.width
                crs = src.crs
                transform = src.transform
                
                print(f"Image dimensions: {width}x{height}")
                print(f"Number of bands in source: {src.count}")
                print(f"CRS: {crs}")
                
                # Check if source has enough bands
                if src.count < self.in_channels:
                    print(f"Warning: Source has {src.count} bands but model expects {self.in_channels}")
                    print("Will pad with zeros")
                
                # Create prediction array
                full_prediction = np.zeros((height, width), dtype=np.uint8)
                full_confidence = np.zeros((height, width), dtype=np.float32)
                
                stride = int(tile_size * (1 - overlap))
                
                for y in tqdm(range(0, height, stride), desc="Processing rows"):
                    for x in range(0, width, stride):
                        win_width = min(tile_size, width - x)
                        win_height = min(tile_size, height - y)
                        
                        if win_width <= 0 or win_height <= 0:
                            continue
                        
                        window = Window(x, y, win_width, win_height)
                        tile = src.read(window=window)
                        
                        if tile.size == 0:
                            continue
                        
                        # Handle bands
                        if tile.shape[0] > self.in_channels:
                            tile = tile[:self.in_channels, :, :]
                            print(f"Using first {self.in_channels} bands from {tile.shape[0]} available")
                        elif tile.shape[0] < self.in_channels:
                            padded_tile = np.zeros((self.in_channels, tile.shape[1], tile.shape[2]), dtype=tile.dtype)
                            padded_tile[:tile.shape[0], :, :] = tile
                            tile = padded_tile
                            print(f"Padded from {tile.shape[0]} to {self.in_channels} bands")
                        
                        # Debug input data
                        if debug:
                            self.debug_input_data(tile, window)
                        
                        # Normalize each band properly
                        tile = tile.astype(np.float32)
                        for i in range(tile.shape[0]):
                            band_data = tile[i]
                            
                            # Handle different normalization strategies
                            if np.any(band_data > 0):
                                # Method 1: Percentile-based normalization
                                p1, p99 = np.percentile(band_data[band_data > 0], [1, 99])
                                if p99 > p1:
                                    band_data = np.clip((band_data - p1) / (p99 - p1 + 1e-8), 0, 1)
                                else:
                                    # Method 2: Simple min-max if percentiles are same
                                    min_val = np.min(band_data[band_data > 0])
                                    max_val = np.max(band_data[band_data > 0])
                                    if max_val > min_val:
                                        band_data = (band_data - min_val) / (max_val - min_val + 1e-8)
                            
                            tile[i] = band_data
                        
                        # Predict
                        with torch.no_grad():
                            tile_tensor = torch.tensor(tile[np.newaxis, :, :, :]).float().to(self.device)
                            prediction = self.model(tile_tensor)
                            
                            # Get both class predictions and confidence
                            pred_mask = torch.argmax(prediction, dim=1).cpu().numpy()[0]
                            confidence = torch.softmax(prediction, dim=1).max(dim=1)[0].cpu().numpy()[0]
                        
                        # Ensure correct dimensions
                        if pred_mask.shape != (win_height, win_width):
                            pred_mask = cv2.resize(pred_mask, (win_width, win_height), 
                                                 interpolation=cv2.INTER_NEAREST)
                            confidence = cv2.resize(confidence, (win_width, win_height), 
                                                  interpolation=cv2.INTER_NEAREST)
                        
                        # Place in full prediction
                        full_prediction[y:y+win_height, x:x+win_width] = pred_mask
                        full_confidence[y:y+win_height, x:x+win_width] = confidence
                
                # Save prediction
                output_path = os.path.join(self.output_dir, 'prediction.tif')
                profile = {
                    'driver': 'GTiff',
                    'height': height,
                    'width': width,
                    'count': 1,
                    'dtype': 'uint8',
                    'crs': crs,
                    'transform': transform,
                }
                
                with rasterio.open(output_path, 'w', **profile) as dst:
                    dst.write(full_prediction.astype(np.uint8), 1)
                
                # Analyze predictions
                unique, counts = np.unique(full_prediction, return_counts=True)
                print(f"Prediction class distribution: {dict(zip(unique, counts))}")
                
                return output_path
                
        except Exception as e:
            print(f"Error in prediction: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def create_annotated_vector_output(self, prediction_path, output_format='geojson'):
        """Create annotated vector output from prediction"""
        try:
            if prediction_path.endswith('.png'):
                print("Cannot vectorize PNG files without georeferencing information")
                return None
            
            with rasterio.open(prediction_path) as src:
                prediction = src.read(1)
                transform = src.transform
                crs = src.crs
                
                print("Starting vectorization...")
                
                features = []
                
                # Process each class separately
                for class_id in range(1, self.num_classes):
                    class_mask = (prediction == class_id).astype(np.uint8)
                    
                    if np.any(class_mask):
                        # Find contours
                        contours = measure.find_contours(class_mask, 0.5)
                        
                        for contour in contours:
                            if len(contour) > 2:
                                # Convert pixel coordinates to geographic coordinates
                                geo_coords = []
                                for y, x in contour:
                                    geo_x, geo_y = transform * (x, y)
                                    geo_coords.append((geo_x, geo_y))
                                
                                # Close the polygon
                                if geo_coords[0] != geo_coords[-1]:
                                    geo_coords.append(geo_coords[0])
                                
                                if len(geo_coords) >= 4:
                                    try:
                                        polygon = Polygon(geo_coords)
                                        if polygon.is_valid:
                                            features.append({
                                                'geometry': polygon,
                                                'class_id': class_id,
                                                'class_name': f'Class_{class_id}',
                                                'area_sq_m': polygon.area,
                                                'perimeter_m': polygon.length
                                            })
                                    except Exception as e:
                                        print(f"Error creating polygon: {e}")
                
                if features:
                    # Create GeoDataFrame
                    gdf = gpd.GeoDataFrame(features, crs=crs)
                    
                    if output_format == 'geojson':
                        output_path = os.path.join(self.output_dir, 'prediction.geojson')
                        gdf.to_file(output_path, driver='GeoJSON')
                    elif output_format == 'shapefile':
                        output_path = os.path.join(self.output_dir, 'prediction.shp')
                        gdf.to_file(output_path)
                    
                    print(f"Vector output saved to {output_path}")
                    return output_path
                else:
                    print("No features found for vectorization")
                    return self.create_empty_geojson(crs)
                    
        except Exception as e:
            print(f"Error in vectorization: {e}")
            import traceback
            traceback.print_exc()
            return self.create_empty_geojson(None)
    
    def create_empty_geojson(self, crs=None):
        """Create an empty GeoJSON file"""
        empty_geojson = {
            "type": "FeatureCollection",
            "features": []
        }
        
        if crs:
            empty_geojson["crs"] = {
                "type": "name",
                "properties": {
                    "name": f"EPSG:{crs.to_epsg()}" if hasattr(crs, 'to_epsg') and crs.to_epsg() else "urn:ogc:def:crs:OGC:1.3:CRS84"
                }
            }
        
        output_path = os.path.join(self.output_dir, 'prediction.geojson')
        with open(output_path, 'w') as f:
            json.dump(empty_geojson, f)
        
        print(f"Empty GeoJSON created at {output_path}")
        return output_path
    
    def create_diagnostic_output(self, prediction_path):
        """Create diagnostic output with prediction statistics"""
        try:
            with rasterio.open(prediction_path) as src:
                prediction = src.read(1)
                crs = src.crs
                
                # Get statistics
                unique, counts = np.unique(prediction, return_counts=True)
                stats = {f"class_{int(u)}": int(c) for u, c in zip(unique, counts)}
                
                diagnostic_data = {
                    "type": "FeatureCollection",
                    "properties": {
                        "prediction_statistics": stats,
                        "total_pixels": int(prediction.size),
                        "non_zero_pixels": int(np.sum(prediction > 0)),
                        "message": "No features detected in prediction"
                    },
                    "features": []
                }
                
                if crs:
                    diagnostic_data["crs"] = {
                        "type": "name",
                        "properties": {
                            "name": f"EPSG:{crs.to_epsg()}" if hasattr(crs, 'to_epsg') and crs.to_epsg() else "urn:ogc:def:crs:OGC:1.3:CRS84"
                        }
                    }
                
                output_path = os.path.join(self.output_dir, 'prediction.geojson')
                with open(output_path, 'w') as f:
                    json.dump(diagnostic_data, f)
                
                print(f"Diagnostic output created at {output_path}")
                return output_path
                
        except Exception as e:
            print(f"Error creating diagnostic output: {e}")
            return self.create_empty_geojson(None)