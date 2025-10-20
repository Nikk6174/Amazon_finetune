#!/bin/bash

set -e

export CUDA_VISIBLE_DEVICES=0
export TOKENIZERS_PARALLELISM=false

if [ "$#" -lt 2 ]; then
    echo "Usage: ./evaluate.sh <lgbm_model_dir> <qlora_model_dir>"
    exit 1
fi

LGBM_DIR=$1
QLORA_DIR=$2

echo "=== Starting Evaluation Pipeline ==="

echo "Step 1: Data Preprocessing (if not done)"
if [ ! -f "dataset/test_preprocessed.csv" ]; then
    python src/data_preprocessing.py
fi

echo "Step 2: Feature Engineering (if not done)"
if [ ! -f "dataset/test_features.csv" ]; then
    python src/feature_engineering.py
fi

echo "Step 3: Generating LightGBM Predictions"
python -c "
import yaml
from pathlib import Path
from src.baseline_lgbm import predict_lgbm

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

model_path = Path('${LGBM_DIR}') / 'model.pkl'
output_path = Path('${LGBM_DIR}') / 'test_predictions.csv'
predict_lgbm(model_path, output_path)
"

echo "Step 4: Generating QLoRA Predictions"
python -c "
import yaml
from pathlib import Path
from src.qlora_training import predict_qlora

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

model_path = Path('${QLORA_DIR}') / 'final_model'
output_path = Path('${QLORA_DIR}') / 'test_predictions.csv'
predict_qlora(model_path, output_path, config)
"

echo "Step 5: Creating Ensemble Predictions"
python -c "
import yaml
from pathlib import Path
from datetime import datetime
from src.ensemble import ensemble_predictions

with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

lgbm_pred = Path('${LGBM_DIR}') / 'test_predictions.csv'
qlora_pred = Path('${QLORA_DIR}') / 'test_predictions.csv'

timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
output_dir = Path(config['training']['output_dir']) / f'ensemble_{timestamp}'
output_dir.mkdir(parents=True, exist_ok=True)

ensemble_predictions(lgbm_pred, qlora_pred, config, output_dir / 'submission.csv')
print(f'\n=== Final Submission File: {output_dir / \"submission.csv\"} ===')
"

echo "=== Evaluation Complete ==="