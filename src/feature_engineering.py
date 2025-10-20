import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer

class FeatureEngineer:
    def __init__(self, max_features=100):
        self.max_features = max_features
        self.brand_encoder = LabelEncoder()
        self.tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))
        self.fitted = False
    
    def fit(self, df):
        brands = df['brand'].fillna('unknown')
        self.brand_encoder.fit(brands)
        
        texts = df['catalog_content'].fillna('')
        self.tfidf.fit(texts)
        
        self.fitted = True
        return self
    
    def transform(self, df):
        if not self.fitted:
            raise ValueError("FeatureEngineer not fitted")
        
        features = {}
        
        brands = df['brand'].fillna('unknown')
        brand_encoded = []
        for brand in brands:
            try:
                brand_encoded.append(self.brand_encoder.transform([brand])[0])
            except:
                brand_encoded.append(-1)
        features['brand_encoded'] = brand_encoded
        
        texts = df['catalog_content'].fillna('')
        tfidf_features = self.tfidf.transform(texts).toarray()
        for i in range(tfidf_features.shape[1]):
            features[f'tfidf_{i}'] = tfidf_features[:, i]
        
        features['pack_quantity'] = df['pack_quantity'].values
        features['unit_value'] = df['unit_value'].values
        features['bullet_count'] = df['bullet_count'].values
        features['premium_score'] = df['premium_score'].values
        features['text_length'] = df['text_length'].values
        features['word_count'] = df['word_count'].values
        features['unit_price_indicator'] = df['unit_price_indicator'].values
        features['has_pack'] = df['has_pack'].values
        
        feature_df = pd.DataFrame(features)
        return feature_df
    
    def fit_transform(self, df):
        self.fit(df)
        return self.transform(df)

if __name__ == "__main__":
    train_df = pd.read_csv('dataset/train_preprocessed.csv')
    test_df = pd.read_csv('dataset/test_preprocessed.csv')
    
    fe = FeatureEngineer(max_features=50)
    train_features = fe.fit_transform(train_df)
    test_features = fe.transform(test_df)
    
    train_features.to_csv('dataset/train_features.csv', index=False)
    test_features.to_csv('dataset/test_features.csv', index=False)
    print(f"Engineered features - train: {train_features.shape}, test: {test_features.shape}")