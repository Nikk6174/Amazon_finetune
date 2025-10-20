import pandas as pd
import numpy as np
import re
from pathlib import Path

def load_data(train_path, test_path):
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    return train_df, test_df

def clean_text(text):
    if pd.isna(text):
        return ""
    text = str(text)
    text = re.sub(r'[^\w\s\-\.\,\(\)]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_pack_quantity(text):
    text = str(text).lower()
    patterns = [
        r'pack\s+of\s+(\d+)',
        r'\(pack\s+of\s+(\d+)\)',
        r'(\d+)\s*pack',
        r'quantity[:\s]+(\d+)',
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            try:
                return int(match.group(1))
            except:
                pass
    return 1

def extract_unit_value(text):
    text = str(text).lower()
    patterns = [
        r'(\d+\.?\d*)\s*(oz|ounce|fl oz)',
        r'(\d+\.?\d*)\s*(lb|pound)',
        r'(\d+\.?\d*)\s*(kg|kilogram)',
        r'(\d+\.?\d*)\s*(g|gram)',
        r'(\d+\.?\d*)\s*(ml|milliliter)',
        r'(\d+\.?\d*)\s*(l|liter)',
    ]
    unit_conversions = {
        'oz': 1, 'ounce': 1, 'fl oz': 1,
        'lb': 16, 'pound': 16,
        'kg': 35.274, 'kilogram': 35.274,
        'g': 0.035274, 'gram': 0.035274,
        'ml': 0.033814, 'milliliter': 0.033814,
        'l': 33.814, 'liter': 33.814,
    }
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            try:
                value = float(match.group(1))
                unit = match.group(2)
                normalized = value * unit_conversions.get(unit, 1)
                return normalized
            except:
                pass
    return 0

def extract_brand(text):
    text = str(text)
    if 'Item Name:' in text:
        item_name = text.split('Item Name:')[1].split('\n')[0].strip()
        brand = item_name.split()[0] if item_name else ""
        return brand
    return ""

def count_bullet_points(text):
    text = str(text)
    return text.count('Bullet Point')

def check_premium_keywords(text):
    text = str(text).lower()
    premium_keywords = ['premium', 'gourmet', 'artisan', 'organic', 'natural', 'fresh']
    return sum(1 for kw in premium_keywords if kw in text)

def preprocess_dataframe(df, is_train=True):
    df['catalog_content'] = df['catalog_content'].apply(clean_text)
    
    df['pack_quantity'] = df['catalog_content'].apply(extract_pack_quantity)
    df['unit_value'] = df['catalog_content'].apply(extract_unit_value)
    df['brand'] = df['catalog_content'].apply(extract_brand)
    df['bullet_count'] = df['catalog_content'].apply(count_bullet_points)
    df['premium_score'] = df['catalog_content'].apply(check_premium_keywords)
    df['text_length'] = df['catalog_content'].apply(len)
    df['word_count'] = df['catalog_content'].apply(lambda x: len(str(x).split()))
    
    df['unit_price_indicator'] = df['unit_value'] / (df['pack_quantity'] + 1e-8)
    df['has_pack'] = (df['pack_quantity'] > 1).astype(int)
    
    return df

if __name__ == "__main__":
    import yaml
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)
    
    train_df, test_df = load_data(config['data']['train_path'], config['data']['test_path'])
    train_df = preprocess_dataframe(train_df, is_train=True)
    test_df = preprocess_dataframe(test_df, is_train=False)
    
    train_df.to_csv('dataset/train_preprocessed.csv', index=False)
    test_df.to_csv('dataset/test_preprocessed.csv', index=False)
    print(f"Preprocessed train: {train_df.shape}, test: {test_df.shape}")