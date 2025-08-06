"""
Exploratory Data Analysis and Preprocessing Module.
Handles data loading, cleaning, encoding, normalization, and initial bias analysis.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

from utils import (
    load_data, encode_categorical_features, normalize_numerical_features,
    plot_distribution_comparison, calculate_basic_stats, print_bias_summary,
    create_plot_dir, save_plot
)

class DataPreprocessor:
    """
    Comprehensive data preprocessing class for loan approval data.
    Handles cleaning, encoding, normalization, and bias analysis.
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize the preprocessor.
        
        Args:
            data_path: Path to the data file (optional)
        """
        self.data_path = data_path
        self.df = None
        self.df_processed = None
        self.encoders = {}
        self.scaler = None
        self.feature_names = []
        self.categorical_cols = ['gender', 'education', 'credit_history']
        self.numerical_cols = ['age', 'income', 'loan_amount', 'education_num']
        self.sensitive_cols = ['gender', 'age', 'education']
        self.target_col = 'loan_status'
        
    def load_and_explore_data(self) -> pd.DataFrame:
        """
        Load data and perform initial exploration.
        
        Returns:
            Loaded DataFrame
        """
        print("Loading and exploring data...")
        
        # Load data
        self.df = load_data(self.data_path)
        
        # Basic info
        print(f"Dataset shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        print("\nData types:")
        print(self.df.dtypes)
        
        # Missing values
        print("\nMissing values:")
        print(self.df.isnull().sum())
        
        # Basic statistics
        print("\nNumerical features statistics:")
        print(self.df[self.numerical_cols].describe())
        
        # Target distribution
        print(f"\nTarget distribution:")
        print(self.df[self.target_col].value_counts(normalize=True))
        
        return self.df
    
    def analyze_bias_patterns(self) -> Dict:
        """
        Analyze bias patterns in the data.
        
        Returns:
            Dictionary with bias statistics
        """
        print("\nAnalyzing bias patterns...")
        
        # Calculate basic bias statistics
        stats = calculate_basic_stats(self.df, self.target_col, self.sensitive_cols)
        print_bias_summary(stats)
        
        # Create bias analysis plots
        plot_dir = create_plot_dir()
        
        # Gender bias analysis
        fig = plot_distribution_comparison(
            self.df, 'income', self.target_col, 'gender'
        )
        save_plot(fig, 'gender_bias_analysis.png', plot_dir)
        
        # Age bias analysis
        fig = plot_distribution_comparison(
            self.df, 'age', self.target_col, 'gender'
        )
        save_plot(fig, 'age_bias_analysis.png', plot_dir)
        
        # Education bias analysis
        fig = plot_distribution_comparison(
            self.df, 'education_num', self.target_col, 'gender'
        )
        save_plot(fig, 'education_bias_analysis.png', plot_dir)
        
        return stats
    
    def clean_data(self) -> pd.DataFrame:
        """
        Clean the dataset by handling missing values and outliers.
        
        Returns:
            Cleaned DataFrame
        """
        print("Cleaning data...")
        
        df_clean = self.df.copy()
        
        # Handle missing values
        for col in df_clean.columns:
            if df_clean[col].isnull().sum() > 0:
                if col in self.categorical_cols:
                    # Fill with mode for categorical
                    df_clean[col] = df_clean[col].fillna(df_clean[col].mode()[0])
                else:
                    # Fill with median for numerical
                    df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # Handle outliers in numerical columns (using IQR method)
        for col in self.numerical_cols:
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            # Cap outliers instead of removing them
            df_clean[col] = df_clean[col].clip(lower_bound, upper_bound)
        
        print(f"Data cleaned. Shape: {df_clean.shape}")
        return df_clean
    
    def encode_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
        """
        Encode categorical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (encoded_df, encoders_dict)
        """
        print("Encoding categorical features...")
        
        df_encoded, self.encoders = encode_categorical_features(df, self.categorical_cols)
        
        print("Categorical features encoded:")
        for col, encoder in self.encoders.items():
            print(f"  {col}: {dict(zip(encoder.classes_, encoder.transform(encoder.classes_)))}")
        
        return df_encoded, self.encoders
    
    def normalize_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, StandardScaler]:
        """
        Normalize numerical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (normalized_df, scaler)
        """
        print("Normalizing numerical features...")
        
        df_normalized, self.scaler = normalize_numerical_features(df, self.numerical_cols)
        
        print("Numerical features normalized using StandardScaler")
        
        return df_normalized, self.scaler
    
    def prepare_features(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
        """
        Prepare features for modeling by combining encoded and normalized features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Tuple of (feature_df, feature_names)
        """
        print("Preparing features for modeling...")
        
        # Combine numerical and categorical features
        feature_cols = self.numerical_cols + [f"{col}_encoded" for col in self.categorical_cols]
        
        # Create feature DataFrame
        feature_df = df[self.numerical_cols].copy()
        
        # Add encoded categorical features
        for col in self.categorical_cols:
            if col in df.columns:
                feature_df[f"{col}_encoded"] = df[col]
        
        self.feature_names = list(feature_df.columns)
        
        print(f"Feature matrix shape: {feature_df.shape}")
        print(f"Features: {self.feature_names}")
        
        return feature_df, self.feature_names
    
    def split_data(self, df: pd.DataFrame, test_size: float = 0.2, 
                   random_state: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, 
                                                   pd.Series, pd.Series]:
        """
        Split data into train and test sets.
        
        Args:
            df: Input DataFrame
            test_size: Proportion of test set
            random_state: Random seed
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        print("Splitting data into train and test sets...")
        
        # Prepare features
        X, feature_names = self.prepare_features(df)
        y = df[self.target_col]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train set shape: {X_train.shape}")
        print(f"Test set shape: {X_test.shape}")
        print(f"Train target distribution: {y_train.value_counts(normalize=True).to_dict()}")
        print(f"Test target distribution: {y_test.value_counts(normalize=True).to_dict()}")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_pipeline(self, test_size: float = 0.2) -> Dict:
        """
        Complete preprocessing pipeline.
        
        Args:
            test_size: Proportion of test set
            
        Returns:
            Dictionary with preprocessed data and metadata
        """
        print("=" * 50)
        print("STARTING PREPROCESSING PIPELINE")
        print("=" * 50)
        
        # Load and explore data
        self.load_and_explore_data()
        
        # Analyze bias patterns
        bias_stats = self.analyze_bias_patterns()
        
        # Clean data
        df_clean = self.clean_data()
        
        # Encode categorical features
        df_encoded, encoders = self.encode_features(df_clean)
        
        # Normalize numerical features
        df_normalized, scaler = self.normalize_features(df_encoded)
        
        # Split data
        X_train, X_test, y_train, y_test = self.split_data(
            df_normalized, test_size=test_size
        )
        
        # Store processed data
        self.df_processed = df_normalized
        
        # Prepare results
        results = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': self.feature_names,
            'encoders': encoders,
            'scaler': scaler,
            'bias_stats': bias_stats,
            'categorical_cols': self.categorical_cols,
            'numerical_cols': self.numerical_cols,
            'sensitive_cols': self.sensitive_cols,
            'target_col': self.target_col
        }
        
        print("\nPreprocessing completed successfully!")
        print(f"Feature matrix shape: {X_train.shape}")
        print(f"Number of features: {len(self.feature_names)}")
        
        return results

def main():
    """Main function to run the preprocessing pipeline."""
    # Initialize preprocessor
    preprocessor = DataPreprocessor()
    
    # Run preprocessing pipeline
    results = preprocessor.preprocess_pipeline()
    
    # Save results
    from utils import save_results
    save_results(results, 'results/preprocessing_results.json')
    
    print("\nPreprocessing results saved to 'results/preprocessing_results.json'")

if __name__ == "__main__":
    main() 