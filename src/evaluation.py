import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yaml
from pathlib import Path

def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100

def evaluate_predictions(pred_path, ground_truth_path, output_path):
    pred_df = pd.read_csv(pred_path)
    gt_df = pd.read_csv(ground_truth_path)
    
    merged = pred_df.merge(gt_df, on='sample_id', suffixes=('_pred', '_true'))
    
    y_true = merged['price_true'].values
    y_pred = merged['price_pred'].values
    
    metrics = {
        'SMAPE': smape(y_true, y_pred),
        'MAE': mean_absolute_error(y_true, y_pred),
        'RMSE': np.sqrt(mean_squared_error(y_true, y_pred)),
        'R2': r2_score(y_true, y_pred),
        'Mean_True_Price': np.mean(y_true),
        'Mean_Pred_Price': np.mean(y_pred),
        'Std_True_Price': np.std(y_true),
        'Std_Pred_Price': np.std(y_pred),
    }
    
    metrics_df = pd.DataFrame([metrics])
    metrics_df.to_csv(output_path, index=False)
    
    print("Evaluation Metrics:")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    
    return metrics

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) < 3:
        print("Usage: python evaluation.py <pred_path> <ground_truth_path> [output_path]")
        sys.exit(1)
    
    pred_path = sys.argv[1]
    ground_truth_path = sys.argv[2]
    output_path = sys.argv[3] if len(sys.argv) > 3 else "evaluation_metrics.csv"
    
    evaluate_predictions(pred_path, ground_truth_path, output_path)