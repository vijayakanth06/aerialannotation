#!/bin/bash
# AI-Assisted Aerial Annotation Pipeline - Production Deployment
echo "🚀 Deploying AI Annotation System..."

# Install dependencies
pip install -r requirements.txt

# Create directory structure
mkdir -p /data/input/images
mkdir -p /data/input/masks
mkdir -p /data/output/annotations
mkdir -p /data/output/visualizations

echo "✅ Deployment complete! System ready for processing."
echo "Usage: python process_batch.py --input-dir /data/input --output-dir /data/output"
