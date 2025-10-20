#!/bin/bash

set -e

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

echo "=== Starting Training Pipeline ==="
echo "Step 1: Data Preprocessing"
python src/data_preprocessing.py

echo "Step 2: Feature Engineering"
python src/feature_engineering.py

echo "Step 3: Training LightGBM Baseline"
python src/baseline_lgbm.py

echo "Step 4: Training QLoRA Model"
python src/qlora_training.py

echo "=== Training Complete ==="
echo "Models saved in runs/ directory"