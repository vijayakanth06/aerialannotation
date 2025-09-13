# inference.py - CORRECTED VERSION
import os
import torch
import numpy as np
import rasterio
from rasterio.plot import show
import matplotlib.pyplot as plt
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torchvision.transforms as transforms
from sklearn.cluster import KMeans
import cv2
from skimage import exposure
import geopandas as gpd
from shapely.geometry import Polygon
import json
from tqdm import tqdm
import segmentation_models_pytorch as smp
import warnings
warnings.filterwarnings('ignore')
import datetime
from datetime import datetime

# Configuration
class Config:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.image_size = (512, 512)
        self.batch_size = 4
        self.num_classes = 5
        self.confidence_threshold = 0.3
        
        # Paths - use relative paths
        self.input_dir = "images"
        self.output_dir = "outputs"
        self.model_dir = "models"
        
        # Create directories
        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "annotations"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "visualizations"), exist_ok=True)
        os.makedirs(os.path.join(self.output_dir, "reports"), exist_ok=True)

# Enhanced U-Net Model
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

# Dataset for inference
class InferenceDataset(Dataset):
    def __init__(self, images_dir, transform=None, target_size=(512, 512)):
        self.images_dir = images_dir
        self.target_size = target_size
        
        # Get image files with error handling
        try:
            self.image_files = sorted([f for f in os.listdir(images_dir) if f.endswith(('.tif', '.tiff', '.jpg', '.png'))])
            print(f"Found {len(self.image_files)} images for inference")
        except:
            self.image_files = []
            print("❌ Could not read image directory")
        
        if transform is None:
            self.transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Resize(target_size, antialias=True),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform
    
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
            
            # Get original dimensions for later
            original_height, original_width = image.shape[:2]
            
            # Apply transformations
            image_tensor = self.transform(image)
            
            return image_tensor, img_file, (original_width, original_height)
            
        except Exception as e:
            print(f"Error loading {img_file}: {e}")
            blank_image = torch.zeros((3, self.target_size[0], self.target_size[1]), dtype=torch.float32)
            return blank_image, "error", (self.target_size[0], self.target_size[1])

# Class mapping
CLASS_MAPPING = {
    0: 'barren_land',
    1: 'building', 
    2: 'road',
    3: 'water',
    4: 'vegetation'
}

# Hierarchical sub-class mapping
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

# Main inference pipeline
class SegmentationInference:
    def __init__(self, config):
        self.config = config
        self.model = None
        
    def load_model(self, model_path):
        """Load the main segmentation model - FIXED VERSION"""
        print("Loading segmentation model...")
        self.model = EnhancedUNet(num_classes=self.config.num_classes)
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        try:
            # Load checkpoint
            checkpoint = torch.load(model_path, map_location=self.config.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                # New format with additional metadata
                self.model.load_state_dict(checkpoint['model_state_dict'])
                print("✅ Loaded model from model_state_dict")
            elif 'base_model_state_dict' in checkpoint:
                # Another possible format
                self.model.load_state_dict(checkpoint['base_model_state_dict'])
                print("✅ Loaded model from base_model_state_dict")
            else:
                # Assume it's a direct state dict
                self.model.load_state_dict(checkpoint)
                print("✅ Loaded model from direct state dict")
            
            self.model = self.model.to(self.config.device)
            self.model.eval()
            print("✅ Model loaded successfully")
            
        except Exception as e:
            print(f"❌ Error loading model: {e}")
            print("Trying alternative loading approach...")
            
            # Try loading with strict=False to ignore missing keys
            try:
                self.model.load_state_dict(checkpoint, strict=False)
                self.model = self.model.to(self.config.device)
                self.model.eval()
                print("✅ Model loaded with strict=False (some weights may be missing)")
            except Exception as e2:
                print(f"❌ Failed to load model: {e2}")
                raise
    
    def predict(self, image_tensor):
        """Make prediction for a single image"""
        with torch.no_grad():
            image_tensor = image_tensor.unsqueeze(0).to(self.config.device)
            output = self.model(image_tensor)
            probabilities = torch.softmax(output, dim=1)
            confidence, prediction = torch.max(probabilities, dim=1)
            
            return prediction[0].cpu().numpy(), confidence[0].cpu().numpy()
    
    def hierarchical_segmentation(self, image_tensor, base_prediction):
        """Apply hierarchical segmentation to get fine-grained classes"""
        # Convert tensor to numpy for processing
        image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        image_np = np.clip(image_np, 0, 1)
        
        fine_prediction = base_prediction.copy()
        
        for base_class in range(5):
            class_mask = (base_prediction == base_class)
            if np.any(class_mask):
                # Extract features from this class region
                masked_pixels = image_np[class_mask]
                
                if len(masked_pixels) > 10:
                    try:
                        # Simple rule-based sub-classification
                        if base_class == 1:  # Buildings
                            avg_brightness = np.mean(masked_pixels)
                            sub_class = 0 if avg_brightness > 0.6 else 1
                        elif base_class == 2:  # Roads
                            color_std = np.std(masked_pixels)
                            sub_class = 0 if color_std < 0.1 else 1
                        else:
                            sub_class = 0
                        
                        fine_class_id = base_class * 10 + sub_class
                        fine_prediction[class_mask] = fine_class_id
                        
                    except:
                        continue
        
        return fine_prediction
    
    def convert_to_geojson(self, prediction, confidence, filename, original_size):
        """Convert segmentation mask to GeoJSON format"""
        width, height = original_size
        polygons = []
        properties = []
        
        # Resize prediction to original size if needed
        if prediction.shape != (height, width):
            prediction = cv2.resize(prediction, (width, height), interpolation=cv2.INTER_NEAREST)
            confidence = cv2.resize(confidence, (width, height), interpolation=cv2.INTER_LINEAR)
        
        for class_id in np.unique(prediction):
            if class_id in CLASS_ID_TO_NAME:
                class_mask = (prediction == class_id).astype(np.uint8)
                contours, _ = cv2.findContours(class_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                
                for i, contour in enumerate(contours):
                    if len(contour) >= 3:
                        try:
                            epsilon = 0.005 * cv2.arcLength(contour, True)
                            approx = cv2.approxPolyDP(contour, epsilon, True)
                            
                            if len(approx) >= 3:
                                coords = [(float(point[0][0]), float(point[0][1])) for point in approx]
                                if coords[0] != coords[-1]:
                                    coords.append(coords[0])
                                
                                if len(coords) >= 4:
                                    polygon = Polygon(coords)
                                    
                                    if polygon.is_valid and polygon.area > 25:
                                        poly_mask = np.zeros_like(prediction, dtype=bool)
                                        cv2.drawContours(poly_mask, [contour], -1, True, -1)
                                        poly_confidence = np.mean(confidence[poly_mask])
                                        
                                        polygons.append(polygon)
                                        properties.append({
                                            'class_id': int(class_id),
                                            'class_name': CLASS_ID_TO_NAME[class_id],
                                            'confidence': float(poly_confidence),
                                            'area': float(polygon.area),
                                            'perimeter': float(polygon.length),
                                            'filename': filename
                                        })
                        except:
                            continue
        
        if polygons:
            gdf = gpd.GeoDataFrame(properties, geometry=polygons)
            output_path = os.path.join(self.config.output_dir, "annotations", 
                                     f"{os.path.splitext(filename)[0]}_segmentation.geojson")
            gdf.to_file(output_path, driver='GeoJSON')
            return gdf
        
        return None
    
    def save_visualization(self, image_tensor, prediction, confidence, filename):
        """Save visualization of segmentation results"""
        image_np = image_tensor.permute(1, 2, 0).cpu().numpy()
        image_np = image_np * np.array([0.229, 0.224, 0.225]) + np.array([0.485, 0.456, 0.406])
        image_np = np.clip(image_np, 0, 1)
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(image_np)
        axes[0].set_title('Original Image')
        axes[0].axis('off')
        
        unique_classes = np.unique(prediction)
        if len(unique_classes) > 0:
            im = axes[1].imshow(prediction, cmap='tab20', vmin=0, vmax=19)
            axes[1].set_title(f'Segmentation ({len(unique_classes)} classes)')
            axes[1].axis('off')
            plt.colorbar(im, ax=axes[1])
        else:
            axes[1].text(0.5, 0.5, 'No segmentation', ha='center', va='center')
            axes[1].axis('off')
        
        axes[2].imshow(confidence, cmap='viridis', vmin=0, vmax=1)
        axes[2].set_title('Confidence Map')
        axes[2].axis('off')
        plt.colorbar(axes[2].imshow(confidence, cmap='viridis'), ax=axes[2])
        
        plt.tight_layout()
        output_path = os.path.join(self.config.output_dir, "visualizations", 
                                 f"{os.path.splitext(filename)[0]}_segmentation.png")
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def process_image(self, image_tensor, filename, original_size):
        """Process a single image through the complete pipeline"""
        try:
            base_pred, base_conf = self.predict(image_tensor)
            fine_pred = self.hierarchical_segmentation(image_tensor, base_pred)
            vector_data = self.convert_to_geojson(fine_pred, base_conf, filename, original_size)
            self.save_visualization(image_tensor, fine_pred, base_conf, filename)
            
            return {
                'filename': filename,
                'base_prediction': base_pred,
                'fine_prediction': fine_pred,
                'confidence': base_conf,
                'vector_data': vector_data,
                'num_polygons': len(vector_data) if vector_data is not None else 0
            }
        except Exception as e:
            print(f"❌ Error processing {filename}: {e}")
            return None
    
    def process_batch(self, dataset):
        """Process a batch of images"""
        results = []
        
        for i in tqdm(range(len(dataset)), desc="Processing images"):
            image_tensor, filename, original_size = dataset[i]
            
            if filename != "error":
                result = self.process_image(image_tensor, filename, original_size)
                if result:
                    results.append(result)
                    
                    if result['vector_data'] is not None:
                        print(f"  ✅ {filename}: {result['num_polygons']} polygons")
                    else:
                        print(f"  ⚠️  {filename}: No polygons detected")
        
        return results
    
    def generate_report(self, results):
        """Generate inference report"""
        total_images = len(results)
        total_polygons = sum(result['num_polygons'] for result in results if result['vector_data'] is not None)
        
        confidences = []
        class_distribution = {}
        
        for result in results:
            if 'confidence' in result:
                confidences.append(np.mean(result['confidence']))
            if 'fine_prediction' in result:
                unique, counts = np.unique(result['fine_prediction'], return_counts=True)
                for cls_id, count in zip(unique, counts):
                    cls_name = CLASS_ID_TO_NAME.get(cls_id, f'unknown_{cls_id}')
                    class_distribution[cls_name] = class_distribution.get(cls_name, 0) + count
        
        avg_confidence = np.mean(confidences) if confidences else 0
        
        report = {
            'total_images_processed': total_images,
            'total_polygons_generated': total_polygons,
            'average_polygons_per_image': total_polygons / total_images if total_images > 0 else 0,
            'average_confidence': avg_confidence,
            'class_distribution': class_distribution,
            'processing_date': str(datetime.now()),
            'model_used': 'enhanced_unet',
            'input_directory': self.config.input_dir,
            'output_directory': self.config.output_dir
        }
        
        report_path = os.path.join(self.config.output_dir, "reports", "inference_report.json")
        def convert_np(obj):
            if isinstance(obj, dict):
                return {k: convert_np(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_np(x) for x in obj]
            elif isinstance(obj, (np.float32, np.float64)):
                return float(obj)
            elif isinstance(obj, (np.int32, np.int64)):
                return int(obj)
            else:
                return obj

        with open(report_path, 'w') as f:
            json.dump(convert_np(report), f, indent=2)

        
        print(f"✅ Inference report saved to {report_path}")
        return report

# Main execution function
def main():
    print("🚀 Starting AI-Assisted Aerial Image Annotation Inference")
    print("=" * 60)
    
    # Initialize configuration
    config = Config()
    
    # Create inference pipeline
    pipeline = SegmentationInference(config)
    
    # Load model - try multiple possible model files
    model_files_to_try = [
        "complete_segmentation_model.pth",
        "improved_segmentation_model.pth", 
        "best_model.pth",
        "model.pth"
    ]
    
    model_loaded = False
    for model_file in model_files_to_try:
        model_path = os.path.join(config.model_dir, model_file)
        if os.path.exists(model_path):
            try:
                pipeline.load_model(model_path)
                model_loaded = True
                print(f"✅ Successfully loaded model: {model_file}")
                break
            except Exception as e:
                print(f"❌ Failed to load {model_file}: {e}")
                continue
    
    if not model_loaded:
        print("❌ Could not load any model files!")
        print("Please ensure you have a trained model in the models/ directory")
        return
    
    # Create dataset
    dataset = InferenceDataset(config.input_dir, target_size=config.image_size)
    
    if len(dataset) == 0:
        print("❌ No images found for inference!")
        print("Please place your images in the images/ directory")
        return
    
    # Process images
    results = pipeline.process_batch(dataset)
    
    # Generate report
    report = pipeline.generate_report(results)
    
    # Print summary
    print("\n" + "="*60)
    print("🎯 INFERENCE COMPLETE - SUMMARY")
    print("="*60)
    print(f"📊 Images Processed: {report['total_images_processed']}")
    print(f"🏗️ Polygons Generated: {report['total_polygons_generated']}")
    print(f"📈 Average Confidence: {report['average_confidence']:.3f}")
    print(f"🎯 Avg Polygons/Image: {report['average_polygons_per_image']:.1f}")
    
    print("\n🌍 Class Distribution:")
    for cls_name, count in list(report['class_distribution'].items())[:10]:  # Show top 10
        print(f"  {cls_name}: {count} pixels")
    
    print(f"\n📁 Outputs saved to: {config.output_dir}")
    print("   • annotations/ - GeoJSON files with polygons")
    print("   • visualizations/ - PNG visualizations") 
    print("   • reports/ - JSON reports and metrics")
    print("="*60)

if __name__ == "__main__":
    main()