
import argparse
import os
import torch
from production_system import ProductionAnnotationSystem

def main():
    parser = argparse.ArgumentParser(description='AI-Assisted Aerial Image Annotation')
    parser.add_argument('--input-dir', required=True, help='Input directory with images/masks')
    parser.add_argument('--output-dir', required=True, help='Output directory for results')
    parser.add_argument('--batch-size', type=int, default=50, help='Batch size for processing')
    
    args = parser.parse_args()
    
    # Initialize production system
    system = ProductionAnnotationSystem.load_from_checkpoint(
        'production_model.pth',
        args.input_dir,
        args.output_dir
    )
    
    # Process images
    results = system.process_batch(batch_size=args.batch_size)
    
    print(f"✅ Processing complete! Results in {args.output_dir}")

if __name__ == "__main__":
    main()
