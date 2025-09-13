# vectorize.py - FIXED VERSION
import os
import torch
import numpy as np
import rasterio
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torchvision.transforms as transforms
import cv2
import geopandas as gpd
from shapely.geometry import Polygon
import json
from tqdm import tqdm
import segmentation_models_pytorch as smp
import warnings
import datetime  # Fixed datetime import
warnings.filterwarnings('ignore')

class VectorizationConfig:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = (512, 512)
        self.min_polygon_area = 25
        self.confidence_threshold = 0.2
        
        self.input_dir = "images"
        self.output_dir = "vector_outputs"
        self.model_dir = "models"
        
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "geojson"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "shapefiles"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "visualizations"), exist_ok=True)

class EnhancedUNet(nn.Module):
    def __init__(self, num_classes=5, encoder_name='resnet34'):
        super(EnhancedUNet, self).__init__()
        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,
            classes=num_classes,
            activation=None
        )
    
    def forward(self, x):
        return self.model(x)

class VectorizationDataset(Dataset):
    def __init__(self, images_dir, target_size=(512, 512)):
        self.images_dir = images_dir
        self.target_size = target_size
        
        self.image_files = []
        for ext in ['.tif', '.tiff', '.jpg', '.jpeg', '.png']:
            self.image_files.extend([f for f in os.listdir(images_dir) if f.lower().endswith(ext)])
        
        self.image_files = sorted(self.image_files)
        print(f"Found {len(self.image_files)} images for vectorization")
        
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize(target_size, antialias=True),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def __len__(self):
        return len(self.image_files)
    
    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        img_path = os.path.join(self.images_dir, img_file)
        
        try:
            with rasterio.open(img_path) as src:
                image = src.read()
                image = np.transpose(image, (1, 2, 0))
                image = image.astype(np.float32) / 255.0
            
            original_height, original_width = image.shape[:2]
            with rasterio.open(img_path) as src:
                crs = src.crs
                transform = src.transform
            
            image_tensor = self.transform(image)
            
            return image_tensor, img_file, (original_width, original_height), crs, transform
            
        except Exception as e:
            print(f"Error loading {img_file}: {e}")
            blank_image = torch.zeros((3, self.target_size[0], self.target_size[1]), dtype=torch.float32)
            return blank_image, "error", self.target_size, None, None

CLASS_MAPPING = {
    0: 'barren_land',
    1: 'building', 
    2: 'road',
    3: 'water',
    4: 'vegetation'
}

FINE_CLASS_MAPPING = {
    0: ['barren_land', 'soil', 'construction_site'],
    1: ['residential_building', 'commercial_building', 'industrial_building'],
    2: ['highway', 'main_road', 'side_street', 'alley'],
    3: ['lake', 'river', 'pond', 'reservoir'],
    4: ['forest', 'park', 'agricultural_field', 'grassland']
}

CLASS_ID_TO_NAME = {}
for base_class, info in FINE_CLASS_MAPPING.items():
    CLASS_ID_TO_NAME[base_class] = CLASS_MAPPING[base_class]
    for sub_id, sub_name in enumerate(info):
        fine_id = base_class * 10 + sub_id
        CLASS_ID_TO_NAME[fine_id] = sub_name

class VectorizationPipeline:
    def __init__(self, config):
        self.config = config
        self.model = None
    
    def load_model(self, model_path):
        print("Loading segmentation model...")
        self.model = EnhancedUNet(num_classes=5)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            checkpoint = torch.load(model_path, map_location=self.config.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            elif 'base_model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['base_model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
            
            self.model = self.model.to(self.config.device)
            self.model.eval()
            print("✅ Model loaded successfully")
            
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict(self, image_tensor):
        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(0).to(self.config.device)
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)
            
            return prediction[0].cpu().numpy(), confidence[0].cpu().numpy()
    
    def create_polygons_from_mask(self, mask, confidence_map, original_size, filename, crs=None, transform=None):
        width, height = original_size
        polygons = []
        properties = []
        
        if mask.shape != (height, width):
            mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)
            confidence_map = cv2.resize(confidence_map, (width, height), interpolation=cv2.INTER_LINEAR)
        
        for class_id in np.unique(mask):
            if class_id in CLASS_ID_TO_NAME:
                class_mask = (mask == class_id).astype(np.uint8)
                contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for contour_idx, contour in enumerate(contours):
                    if len(contour) >= 3:
                        try:
                            epsilon = 0.002 * cv2.arcLength(contour, True)
                            approx = cv2.approxPolyDP(contour, epsilon, True)
                            
                            if len(approx) >= 3:
                                coords = []
                                for point in approx:
                                    x, y = point[0]
                                    if transform is not None:
                                        geo_x, geo_y = transform * (x, y)
                                        coords.append((float(geo_x), float(geo_y)))
                                    else:
                                        coords.append((float(x), float(y)))
                                
                                if coords[0] != coords[-1]:
                                    coords.append(coords[0])
                                
                                if len(coords) >= 4:
                                    polygon = Polygon(coords)
                                    
                                    if polygon.is_valid and polygon.area > self.config.min_polygon_area:
                                        # FIXED: Use uint8 instead of bool for drawContours
                                        poly_mask = np.zeros_like(mask, dtype=np.uint8)
                                        cv2.drawContours(poly_mask, [contour], -1, 255, -1)
                                        poly_confidence = np.mean(confidence_map[poly_mask == 255])
                                        
                                        if poly_confidence >= self.config.confidence_threshold:
                                            polygons.append(polygon)
                                            properties.append({
                                                'class_id': int(class_id),
                                                'class_name': CLASS_ID_TO_NAME[class_id],
                                                'confidence': float(poly_confidence),
                                                'area': float(polygon.area),
                                                'perimeter': float(polygon.length),
                                                'filename': filename,
                                                'polygon_id': contour_idx,
                                                'num_vertices': len(approx)
                                            })
                        except Exception as e:
                            print(f"Error processing contour {contour_idx}: {e}")
                            continue
        
        return polygons, properties
    
    def save_vector_outputs(self, polygons, properties, filename, crs):
        if not polygons:
            print(f"⚠️  No polygons generated for {filename}")
            return None
        
        gdf = gpd.GeoDataFrame(properties, geometry=polygons)
        
        if crs:
            gdf.crs = crs
        else:
            gdf.crs = "EPSG:4326"
        
        base_name = os.path.splitext(filename)[0]
        
        geojson_path = os.path.join(self.config.output_dir, "geojson", f"{base_name}.geojson")
        gdf.to_file(geojson_path, driver='GeoJSON')
        print(f"✅ GeoJSON saved: {geojson_path} ({len(gdf)} polygons)")
        
        shp_path = os.path.join(self.config.output_dir, "shapefiles", base_name)
        gdf.to_file(shp_path, driver='ESRI Shapefile')
        print(f"✅ Shapefile saved: {shp_path}.shp")
        
        return gdf
    
    def save_visualization(self, image_tensor, mask, confidence, filename, vector_data):
        image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        image_np = np.clip(image_np, 0, 1)
        
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        axes[0, 0].imshow(image_np)
        axes[0, 0].set_title(f'Original Image: {filename}')
        axes[0, 0].axis('off')
        
        unique_classes = np.unique(mask)
        if len(unique_classes) > 0:
            im = axes[0, 1].imshow(mask, cmap='tab20', vmin=0, vmax=19)
            axes[0, 1].set_title(f'Segmentation ({len(unique_classes)} classes)')
            axes[0, 1].axis('off')
            plt.colorbar(im, ax=axes[0, 1])
        else:
            axes[0, 1].text(0.5, 0.5, 'No segmentation', ha='center', va='center')
            axes[0, 1].axis('off')
        
        axes[1, 0].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
        axes[1, 0].set_title('Confidence Map')
        axes[1, 0].axis('off')
        plt.colorbar(axes[1, 0].imshow(confidence, cmap='viridis'), ax=axes[1, 0])
        
        if vector_data is not None and len(vector_data) > 0:
            class_counts = vector_data['class_name'].value_counts()
            axes[1, 1].barh(class_counts.index, class_counts.values, color=plt.cm.Set3(range(len(class_counts))))
            axes[1, 1].set_title('Class Distribution (Polygons)')
            axes[1, 1].set_xlabel('Number of Polygons')
            for i, (cls, count) in enumerate(class_counts.items()):
                axes[1, 1].text(count, i, f' {count}', va='center')
        else:
            axes[1, 1].text(0.5, 0.5, 'No polygons generated', ha='center', va='center')
            axes[1, 1].axis('off')
        
        plt.tight_layout()
        output_path = os.path.join(self.config.output_dir, "visualizations", f"{os.path.splitext(filename)[0]}_vectorization.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"✅ Visualization saved: {output_path}")
    
    def process_image(self, image_tensor, filename, original_size, crs, transform):
        try:
            prediction, confidence = self.predict(image_tensor)
            polygons, properties = self.create_polygons_from_mask(
                prediction, confidence, original_size, filename, crs, transform
            )
            vector_data = self.save_vector_outputs(polygons, properties, filename, crs)
            self.save_visualization(image_tensor, prediction, confidence, filename, vector_data)
            
            return {
                'filename': filename,
                'num_polygons': len(polygons) if polygons else 0,
                'vector_data': vector_data,
                'success': True
            }
            
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            return {
                'filename': filename,
                'num_polygons': 0,
                'vector_data': None,
                'success': False,
                'error': str(e)
            }
    
    def process_batch(self, dataset):
        results = []
        
        for i in tqdm(range(len(dataset)), desc="Vectorizing images"):
            image_tensor, filename, original_size, crs, transform = dataset[i]
            
            if filename != "error":
                result = self.process_image(image_tensor, filename, original_size, crs, transform)
                results.append(result)
        
        return results
    
    def generate_summary_report(self, results):
        successful = [r for r in results if r['success']]
        failed = [r for r in results if not r['success']]
        
        total_polygons = sum(r['num_polygons'] for r in successful)
        class_distribution = {}
        
        for result in successful:
            if result['vector_data'] is not None:
                for _, row in result['vector_data'].iterrows():
                    class_name = row['class_name']
                    class_distribution[class_name] = class_distribution.get(class_name, 0) + 1
        
        report = {
            'total_images_processed': len(results),
            'successful_images': len(successful),
            'failed_images': len(failed),
            'total_polygons_generated': total_polygons,
            'average_polygons_per_image': total_polygons / len(successful) if successful else 0,
            'class_distribution': class_distribution,
            'processing_date': str(datetime.datetime.now()),  # Fixed datetime usage
            'failed_files': [{'filename': r['filename'], 'error': r.get('error', 'Unknown')} for r in failed]
        }
        
        report_path = os.path.join(self.config.output_dir, "vectorization_summary.json")
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"✅ Summary report saved: {report_path}")
        return report

def main():
    print("🚀 Starting Aerial Image Vectorization Pipeline")
    print("=" * 60)
    
    config = VectorizationConfig()
    pipeline = VectorizationPipeline(config)
    
    model_files = [
        "complete_segmentation_model.pth",
        "improved_segmentation_model.pth",
        "best_model.pth",
        "model.pth"
    ]
    
    model_loaded = False
    for model_file in model_files:
        model_path = os.path.join(config.model_dir, model_file)
        if os.path.exists(model_path):
            try:
                pipeline.load_model(model_path)
                model_loaded = True
                print(f"✅ Loaded model: {model_file}")
                break
            except Exception as e:
                print(f"❌ Failed to load {model_file}: {e}")
    
    if not model_loaded:
        print("❌ Could not load any model files!")
        return
    
    dataset = VectorizationDataset(config.input_dir)
    
    if len(dataset) == 0:
        print("❌ No images found!")
        return
    
    print(f"\n📊 Processing {len(dataset)} images...")
    results = pipeline.process_batch(dataset)
    
    report = pipeline.generate_summary_report(results)
    
    print("\n" + "=" * 60)
    print("🎯 VECTORIZATION COMPLETE - SUMMARY")
    print("=" * 60)
    print(f"📊 Total Images: {report['total_images_processed']}")
    print(f"✅ Successful: {report['successful_images']}")
    print(f"❌ Failed: {report['failed_images']}")
    print(f"🏗️ Total Polygons: {report['total_polygons_generated']}")
    print(f"📈 Avg Polygons/Image: {report['average_polygons_per_image']:.1f}")
    
    print("\n🌍 Class Distribution:")
    for class_name, count in report['class_distribution'].items():
        print(f"  {class_name}: {count} polygons")
    
    print(f"\n📁 Outputs saved to: {config.output_dir}")
    print("=" * 60)

if __name__ == "__main__":
    main()