import pandas as pd
import numpy as np
import yaml
from pathlib import Path
from datetime import datetime

def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100

def ensemble_predictions(lgbm_pred_path, qlora_pred_path, config, output_path):
    lgbm_df = pd.read_csv(lgbm_pred_path)
    qlora_df = pd.read_csv(qlora_pred_path)
    
    lgbm_df = lgbm_df.sort_values('sample_id').reset_index(drop=True)
    qlora_df = qlora_df.sort_values('sample_id').reset_index(drop=True)
    
    assert (lgbm_df['sample_id'] == qlora_df['sample_id']).all(), "Sample IDs mismatch"
    
    lgbm_weight = config['ensemble']['lgbm_weight']
    qlora_weight = config['ensemble']['qlora_weight']
    total_weight = lgbm_weight + qlora_weight
    
    ensemble_prices = (
        lgbm_weight * lgbm_df['price'] + 
        qlora_weight * qlora_df['price']
    ) / total_weight
    
    ensemble_prices = np.maximum(ensemble_prices, 0)
    
    output_df = pd.DataFrame({
        'sample_id': lgbm_df['sample_id'],
        'price': ensemble_prices
    })
    output_df.to_csv(output_path, index=False)
    print(f"Ensemble predictions saved to {output_path}")
    
    return output_df

if __name__ == "__main__":
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    lgbm_pred = "runs/lgbm_latest/predictions.csv"
    qlora_pred = "runs/qlora_latest/predictions.csv"
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config['training']['output_dir']) / f"ensemble_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    ensemble_predictions(lgbm_pred, qlora_pred, config, output_dir / 'submission.csv')