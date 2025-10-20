import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pickle
from pathlib import Path
import yaml
from datetime import datetime

def smape(y_true, y_pred):
    numerator = np.abs(y_pred - y_true)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    return np.mean(numerator / (denominator + 1e-8)) * 100

def train_lgbm(config):
    train_df = pd.read_csv('dataset/train_preprocessed.csv')
    train_features = pd.read_csv('dataset/train_features.csv')
    
    X = train_features.values
    y = train_df[config['data']['target_col']].values
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    params = {
        'objective': 'regression',
        'metric': 'mae',
        'boosting_type': 'gbdt',
        'n_estimators': config['baseline']['n_estimators'],
        'learning_rate': config['baseline']['learning_rate'],
        'max_depth': config['baseline']['max_depth'],
        'num_leaves': config['baseline']['num_leaves'],
        'min_child_samples': config['baseline']['min_child_samples'],
        'verbose': -1,
    }
    
    model = lgb.LGBMRegressor(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric='mae',
    )
    
    train_pred = model.predict(X_train)
    val_pred = model.predict(X_val)
    
    train_smape = smape(y_train, train_pred)
    val_smape = smape(y_val, val_pred)
    
    print(f"Train SMAPE: {train_smape:.4f}")
    print(f"Val SMAPE: {val_smape:.4f}")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(config['training']['output_dir']) / f"lgbm_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    with open(output_dir / 'model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    metrics = {
        'train_smape': train_smape,
        'val_smape': val_smape,
        'train_mae': mean_absolute_error(y_train, train_pred),
        'val_mae': mean_absolute_error(y_val, val_pred),
    }
    pd.DataFrame([metrics]).to_csv(output_dir / 'metrics.csv', index=False)
    
    print(f"Model saved to {output_dir}")
    return str(output_dir)

def predict_lgbm(model_path, output_path):
    test_features = pd.read_csv('dataset/test_features.csv')
    test_df = pd.read_csv('dataset/test_preprocessed.csv')
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
    
    X_test = test_features.values
    predictions = model.predict(X_test)
    predictions = np.maximum(predictions, 0)
    
    output_df = pd.DataFrame({
        'sample_id': test_df['sample_id'],
        'price': predictions
    })
    output_df.to_csv(output_path, index=False)
    print(f"Predictions saved to {output_path}")
    return predictions

if __name__ == "__main__":
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    model_dir = train_lgbm(config)
    model_path = Path(model_dir) / 'model.pkl'
    predict_lgbm(model_path, Path(model_dir) / 'predictions.csv')