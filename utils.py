"""
Utility functions for bias mitigation pipeline.
Contains helper functions for data loading, saving, plotting, and common operations.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
from typing import Dict, List, Tuple, Optional, Any
from sklearn.preprocessing import LabelEncoder, StandardScaler
import warnings
warnings.filterwarnings('ignore')

# Set style for plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data(file_path: str = None) -> pd.DataFrame:
    """
    Load loan approval dataset or generate synthetic data if file doesn't exist.
    
    Args:
        file_path: Path to the data file
        
    Returns:
        DataFrame with loan approval data
    """
    if file_path and os.path.exists(file_path):
        return pd.read_csv(file_path)
    
    # Generate synthetic loan approval data
    np.random.seed(42)
    n_samples = 10000
    
    # Generate synthetic data with inherent bias
    data = {
        'age': np.random.normal(45, 15, n_samples).clip(18, 80),
        'income': np.random.lognormal(10.5, 0.5, n_samples).clip(20000, 200000),
        'credit_history': np.random.choice(['Good', 'Poor', 'Excellent'], n_samples, p=[0.6, 0.2, 0.2]),
        'loan_amount': np.random.lognormal(11, 0.4, n_samples).clip(5000, 500000),
        'gender': np.random.choice(['Male', 'Female'], n_samples, p=[0.55, 0.45]),
        'education': np.random.choice(['HS', 'Bachelor', 'Master'], n_samples, p=[0.3, 0.5, 0.2]),
        'education_num': np.random.choice([9, 13, 16], n_samples, p=[0.3, 0.5, 0.2])
    }
    
    df = pd.DataFrame(data)
    
    # Create biased loan approval logic
    def biased_loan_approval(row):
        # Bias against females, older people, and lower education
        base_score = 0.5
        
        # Gender bias
        if row['gender'] == 'Female':
            base_score -= 0.1
        
        # Age bias (preference for middle age)
        age_factor = 1 - abs(row['age'] - 40) / 40
        base_score += age_factor * 0.2
        
        # Education bias
        if row['education'] == 'HS':
            base_score -= 0.15
        elif row['education'] == 'Master':
            base_score += 0.1
        
        # Income and credit history factors
        income_score = (row['income'] - 20000) / 180000 * 0.3
        base_score += income_score
        
        if row['credit_history'] == 'Excellent':
            base_score += 0.2
        elif row['credit_history'] == 'Poor':
            base_score -= 0.3
        
        return 'Approved' if base_score > 0.5 else 'Rejected'
    
    df['loan_status'] = df.apply(biased_loan_approval, axis=1)
    
    return df

def save_model(model: Any, file_path: str) -> None:
    """Save a trained model to disk."""
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)

def load_model(file_path: str) -> Any:
    """Load a trained model from disk."""
    return joblib.load(file_path)

def save_results(results: Dict, file_path: str) -> None:
    """Save results dictionary to JSON file."""
    import json
    import pickle
    import base64
    import numpy as np
    
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    def convert_numpy_types(obj):
        """Recursively convert numpy types to native Python types."""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {str(k): convert_numpy_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy_types(item) for item in obj]
        else:
            return obj
    
    # Separate pandas objects and other data
    pandas_objects = {}
    json_safe_results = {}
    
    for key, value in results.items():
        if isinstance(value, (pd.DataFrame, pd.Series)):
            # Convert pandas objects to base64 encoded pickle
            pandas_objects[key] = base64.b64encode(pickle.dumps(value)).decode('utf-8')
        else:
            # Convert numpy types to native Python types
            json_safe_results[key] = convert_numpy_types(value)
    
    # Add pandas objects with special prefix
    for key, value in pandas_objects.items():
        json_safe_results[f"__pandas_{key}"] = value
    
    with open(file_path, 'w') as f:
        json.dump(json_safe_results, f, indent=2, default=str)

def load_results(file_path: str) -> Dict:
    """Load results dictionary from JSON file."""
    import json
    import pickle
    import base64
    
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    # Reconstruct pandas objects
    results = {}
    pandas_keys = []
    
    for key, value in data.items():
        if key.startswith("__pandas_"):
            pandas_keys.append(key)
            # Decode pandas object
            original_key = key.replace("__pandas_", "")
            results[original_key] = pickle.loads(base64.b64decode(value.encode('utf-8')))
        else:
            results[key] = value
    
    return results

def create_plot_dir() -> str:
    """Create plots directory and return path."""
    plot_dir = "plots"
    os.makedirs(plot_dir, exist_ok=True)
    return plot_dir

def save_plot(fig, filename: str, plot_dir: str = "plots") -> None:
    """Save matplotlib figure to file."""
    os.makedirs(plot_dir, exist_ok=True)
    fig.savefig(os.path.join(plot_dir, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)

def encode_categorical_features(df: pd.DataFrame, categorical_cols: List[str]) -> Tuple[pd.DataFrame, Dict]:
    """
    Encode categorical features using LabelEncoder.
    
    Args:
        df: Input DataFrame
        categorical_cols: List of categorical column names
        
    Returns:
        Tuple of (encoded_df, encoders_dict)
    """
    df_encoded = df.copy()
    encoders = {}
    
    for col in categorical_cols:
        if col in df.columns:
            le = LabelEncoder()
            df_encoded[col] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
    
    return df_encoded, encoders

def normalize_numerical_features(df: pd.DataFrame, numerical_cols: List[str]) -> Tuple[pd.DataFrame, StandardScaler]:
    """
    Normalize numerical features using StandardScaler.
    
    Args:
        df: Input DataFrame
        numerical_cols: List of numerical column names
        
    Returns:
        Tuple of (normalized_df, scaler)
    """
    df_normalized = df.copy()
    scaler = StandardScaler()
    
    df_normalized[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    
    return df_normalized, scaler

def get_feature_importance(model, feature_names: List[str]) -> pd.DataFrame:
    """
    Extract feature importance from a trained model.
    
    Args:
        model: Trained model with feature_importances_ attribute
        feature_names: List of feature names
        
    Returns:
        DataFrame with feature importance scores
    """
    if hasattr(model, 'feature_importances_'):
        importance = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importance = np.abs(model.coef_[0])
    else:
        raise ValueError("Model doesn't have feature_importances_ or coef_ attribute")
    
    return pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

def plot_feature_importance(importance_df: pd.DataFrame, title: str = "Feature Importance", 
                          top_n: int = 10) -> plt.Figure:
    """
    Plot feature importance.
    
    Args:
        importance_df: DataFrame with feature importance
        title: Plot title
        top_n: Number of top features to show
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    top_features = importance_df.head(top_n)
    
    sns.barplot(data=top_features, x='importance', y='feature', ax=ax)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel('Importance Score')
    ax.set_ylabel('Features')
    
    return fig

def plot_distribution_comparison(df: pd.DataFrame, feature: str, target: str, 
                               sensitive_feature: str = None) -> plt.Figure:
    """
    Plot distribution comparison for bias analysis.
    
    Args:
        df: Input DataFrame
        feature: Feature to plot
        target: Target variable
        sensitive_feature: Sensitive feature for grouping
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Overall distribution
    sns.histplot(data=df, x=feature, hue=target, bins=30, alpha=0.7, ax=axes[0])
    axes[0].set_title(f'Distribution of {feature} by {target}')
    
    # Distribution by sensitive feature
    if sensitive_feature:
        sns.boxplot(data=df, x=sensitive_feature, y=feature, hue=target, ax=axes[1])
        axes[1].set_title(f'{feature} by {sensitive_feature} and {target}')
    
    plt.tight_layout()
    return fig

def calculate_basic_stats(df: pd.DataFrame, target_col: str, sensitive_cols: List[str]) -> Dict:
    """
    Calculate basic statistics for bias analysis.
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        sensitive_cols: List of sensitive column names
        
    Returns:
        Dictionary with basic statistics
    """
    stats = {}
    
    # Overall approval rate
    stats['overall_approval_rate'] = (df[target_col] == 'Approved').mean()
    
    # Approval rates by sensitive features
    for col in sensitive_cols:
        if col in df.columns:
            approval_rates = df.groupby(col)[target_col].apply(
                lambda x: (x == 'Approved').mean()
            ).to_dict()
            stats[f'approval_rate_by_{col}'] = approval_rates
    
    return stats

def print_bias_summary(stats: Dict) -> None:
    """Print a summary of bias statistics."""
    print("=" * 50)
    print("BIAS ANALYSIS SUMMARY")
    print("=" * 50)
    
    print(f"Overall Approval Rate: {stats['overall_approval_rate']:.3f}")
    print()
    
    for key, value in stats.items():
        if key.startswith('approval_rate_by_'):
            feature = key.replace('approval_rate_by_', '')
            print(f"Approval Rates by {feature}:")
            for category, rate in value.items():
                print(f"  {category}: {rate:.3f}")
            print() 