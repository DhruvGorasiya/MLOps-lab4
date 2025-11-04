"""
Script to download a sklearn dataset similar to wine quality data.
This script downloads the Wine Recognition dataset from sklearn which has
similar characteristics: multiple numerical features and a classification target.
"""

from sklearn.datasets import load_wine
import pandas as pd
import os

def download_wine_dataset():
    """Download sklearn wine dataset and save to CSV."""
    
    # Load the wine dataset from sklearn
    print("Loading Wine Recognition dataset from sklearn...")
    wine = load_wine()
    
    # Create DataFrame with features
    df = pd.DataFrame(wine.data, columns=wine.feature_names)
    
    # Add target column (class labels)
    # Note: The original wine quality dataset has quality scores 0-10
    # This sklearn dataset has 3 classes (0, 1, 2), so we'll use it as-is
    # For binary classification, we can convert it later in the notebook
    df['quality'] = wine.target
    
    # Ensure data directory exists
    data_dir = 'data'
    os.makedirs(data_dir, exist_ok=True)
    
    # Save to CSV
    output_path = os.path.join(data_dir, 'wine_sklearn.csv')
    df.to_csv(output_path, index=False)
    
    print(f"\nDataset saved successfully to: {output_path}")
    print(f"Dataset shape: {df.shape}")
    print(f"Number of features: {len(wine.feature_names)}")
    print(f"Features: {list(wine.feature_names)}")
    print(f"Target classes: {wine.target_names}")
    print(f"Target distribution:\n{df['quality'].value_counts().sort_index()}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    return df

if __name__ == "__main__":
    download_wine_dataset()

