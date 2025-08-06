"""
SHAP Explanation Module.
Provides detailed SHAP analysis and visualization for feature impact and bias explanation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
import shap
import warnings
warnings.filterwarnings('ignore')

from utils import (
    load_model, load_results, create_plot_dir, save_plot,
    plot_feature_importance
)

class SHAPExplainer:
    """
    Comprehensive SHAP explanation class for bias analysis.
    Provides detailed feature impact analysis and bias visualization.
    """
    
    def __init__(self, model_path: str = None, results_path: str = None):
        """
        Initialize the SHAP explainer.
        
        Args:
            model_path: Path to saved model
            results_path: Path to bias detection results
        """
        self.model = None
        self.shap_explainer = None
        self.shap_values = None
        self.feature_names = []
        self.sensitive_features = []
        
        # Load model and results if provided
        if model_path:
            self.load_model_and_results(model_path, results_path)
    
    def load_model_and_results(self, model_path: str, results_path: str = None):
        """
        Load trained model and results.
        
        Args:
            model_path: Path to saved model
            results_path: Path to bias detection results
        """
        print("Loading model and results...")
        
        # Load model
        self.model = load_model(model_path)
        
        # Load results if available
        if results_path:
            try:
                results = load_results(results_path)
                self.shap_explainer = results.get('shap_explainer')
                self.shap_values = results.get('shap_values')
                self.feature_names = results.get('feature_names', [])
                self.sensitive_features = results.get('sensitive_features', [])
            except FileNotFoundError:
                print("Results file not found. Will need to compute SHAP values.")
    
    def compute_shap_values(self, X: pd.DataFrame, sample_size: int = 1000) -> np.ndarray:
        """
        Compute SHAP values for the given data.
        
        Args:
            X: Feature matrix
            sample_size: Number of samples to use (for efficiency)
            
        Returns:
            SHAP values array
        """
        print("Computing SHAP values...")
        
        if self.model is None:
            raise ValueError("Model must be loaded first")
        
        # Sample data for efficiency
        if len(X) > sample_size:
            sample_indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X.iloc[sample_indices]
        else:
            X_sample = X
        
        # Create SHAP explainer
        if hasattr(self.model, 'feature_importances_'):
            # Tree-based model
            self.shap_explainer = shap.TreeExplainer(self.model)
        else:
            # Linear model
            self.shap_explainer = shap.LinearExplainer(self.model, X_sample)
        
        # Calculate SHAP values
        shap_values = self.shap_explainer.shap_values(X_sample)
        
        # Handle classification case
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Positive class
        
        self.shap_values = shap_values
        
        return shap_values
    
    def analyze_feature_importance(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Analyze feature importance using SHAP values.
        
        Args:
            X: Feature matrix
            
        Returns:
            DataFrame with feature importance
        """
        print("Analyzing feature importance...")
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        # Calculate mean absolute SHAP values - handle multi-dimensional SHAP values
        if len(self.shap_values.shape) == 3:  # (samples, features, classes)
            feature_importance = np.abs(self.shap_values).mean(axis=(0, 2))  # Mean across samples and classes
            mean_shap = self.shap_values.mean(axis=(0, 2))
            std_shap = self.shap_values.std(axis=(0, 2))
        else:  # (samples, features)
            feature_importance = np.abs(self.shap_values).mean(0)
            mean_shap = self.shap_values.mean(0)
            std_shap = self.shap_values.std(0)
        
        # Debug prints
        print(f"SHAP values shape: {self.shap_values.shape}")
        print(f"Feature names length: {len(self.feature_names)}")
        print(f"Feature importance shape: {feature_importance.shape}")
        print(f"Mean SHAP shape: {mean_shap.shape}")
        print(f"Std SHAP shape: {std_shap.shape}")
        
        # Ensure all arrays have the same length
        min_length = min(len(self.feature_names), len(feature_importance), len(mean_shap), len(std_shap))
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names[:min_length],
            'importance': feature_importance[:min_length],
            'mean_shap': mean_shap[:min_length],
            'std_shap': std_shap[:min_length]
        }).sort_values('importance', ascending=False)
        
        return importance_df
    
    def analyze_sensitive_feature_bias(self, X: pd.DataFrame) -> Dict:
        """
        Analyze bias in sensitive features using SHAP values.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with bias analysis for each sensitive feature
        """
        print("Analyzing sensitive feature bias...")
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        bias_analysis = {}
        
        # Get the same sample that was used for SHAP computation
        sample_size = 1000
        if len(X) > sample_size:
            sample_indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X.iloc[sample_indices]
        else:
            X_sample = X
        
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.feature_names:
                feature_idx = self.feature_names.index(sensitive_feature)
                feature_values = X_sample.iloc[:, feature_idx]
                
                # Calculate SHAP values by feature value
                unique_values = feature_values.unique()
                shap_by_value = {}
                
                for value in unique_values:
                    mask = feature_values == value
                    if mask.sum() > 0:
                        # Handle multi-dimensional SHAP values
                        if len(self.shap_values.shape) == 3:  # (samples, features, classes)
                            mean_shap = self.shap_values[mask, feature_idx, 1].mean()  # Use positive class
                            std_shap = self.shap_values[mask, feature_idx, 1].std()
                        else:  # (samples, features)
                            mean_shap = self.shap_values[mask, feature_idx].mean()
                            std_shap = self.shap_values[mask, feature_idx].std()
                        
                        shap_by_value[value] = {
                            'mean_shap': mean_shap,
                            'std_shap': std_shap,
                            'count': mask.sum()
                        }
                
                bias_analysis[sensitive_feature] = shap_by_value
        
        return bias_analysis
    
    def create_shap_plots(self, X: pd.DataFrame, plot_dir: str = "plots") -> Dict:
        """
        Create comprehensive SHAP visualization plots.
        
        Args:
            X: Feature matrix
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        print("Creating SHAP plots...")
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        # Get the same sample that was used for SHAP computation
        sample_size = 1000
        if len(X) > sample_size:
            sample_indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X.iloc[sample_indices]
        else:
            X_sample = X
        
        plot_files = {}
        
        # 1. Summary plot
        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X_sample, feature_names=self.feature_names, show=False)
        save_plot(fig, 'shap_summary_plot.png', plot_dir)
        plot_files['summary_plot'] = 'shap_summary_plot.png'
        
        # 2. Feature importance plot
        importance_df = self.analyze_feature_importance(X)
        fig = plot_feature_importance(importance_df, "SHAP Feature Importance")
        save_plot(fig, 'shap_feature_importance.png', plot_dir)
        plot_files['feature_importance'] = 'shap_feature_importance.png'
        
        # 3. Waterfall plots for top samples
        for i in range(min(5, len(X_sample))):
            try:
                fig = plt.figure(figsize=(10, 6))
                # Handle multi-dimensional SHAP values
                if len(self.shap_values.shape) == 3:  # (samples, features, classes)
                    shap_values_single = self.shap_values[i, :, 1]  # Use positive class
                    base_value = self.shap_explainer.expected_value[1] if hasattr(self.shap_explainer.expected_value, '__len__') else self.shap_explainer.expected_value
                else:  # (samples, features)
                    shap_values_single = self.shap_values[i]
                    base_value = self.shap_explainer.expected_value
                
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values_single,
                        base_values=base_value,
                        data=X_sample.iloc[i].values,
                        feature_names=self.feature_names
                    ),
                    show=False
                )
                save_plot(fig, f'shap_waterfall_sample_{i}.png', plot_dir)
                plot_files[f'waterfall_sample_{i}'] = f'shap_waterfall_sample_{i}.png'
            except Exception as e:
                print(f"Warning: Could not create waterfall plot for sample {i}: {e}")
                continue
        
        # 4. Dependence plots for sensitive features
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.feature_names:
                try:
                    fig = plt.figure(figsize=(10, 6))
                    # Handle multi-dimensional SHAP values for dependence plot
                    if len(self.shap_values.shape) == 3:  # (samples, features, classes)
                        shap_values_for_dep = self.shap_values[:, :, 1]  # Use positive class
                    else:  # (samples, features)
                        shap_values_for_dep = self.shap_values
                    
                    shap.dependence_plot(
                        sensitive_feature,
                        shap_values_for_dep,
                        X_sample,
                        feature_names=self.feature_names,
                        show=False
                    )
                    save_plot(fig, f'shap_dependence_{sensitive_feature}.png', plot_dir)
                    plot_files[f'dependence_{sensitive_feature}'] = f'shap_dependence_{sensitive_feature}.png'
                except Exception as e:
                    print(f"Warning: Could not create dependence plot for {sensitive_feature}: {e}")
                    continue
        
        return plot_files
    
    def explain_individual_prediction(self, sample_idx: int, X: pd.DataFrame) -> Dict:
        """
        Explain individual prediction using SHAP.
        
        Args:
            sample_idx: Index of sample to explain
            X: Feature matrix
            
        Returns:
            Dictionary with explanation details
        """
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        if sample_idx >= len(X):
            raise ValueError(f"Sample index {sample_idx} out of range")
        
        sample = X.iloc[sample_idx]
        shap_values_sample = self.shap_values[sample_idx]
        
        # Get feature contributions
        feature_contributions = {}
        for i, feature in enumerate(self.feature_names):
            feature_contributions[feature] = {
                'value': sample.iloc[i],
                'shap_value': shap_values_sample[i],
                'contribution': shap_values_sample[i]
            }
        
        # Sort by absolute contribution
        sorted_features = sorted(
            feature_contributions.items(),
            key=lambda x: abs(x[1]['contribution']),
            reverse=True
        )
        
        explanation = {
            'sample_index': sample_idx,
            'base_value': self.shap_explainer.expected_value,
            'prediction': self.model.predict([sample])[0],
            'prediction_proba': self.model.predict_proba([sample])[0].max(),
            'feature_contributions': dict(sorted_features),
            'top_contributors': sorted_features[:5]
        }
        
        return explanation
    
    def compare_group_predictions(self, X: pd.DataFrame, group_feature: str, 
                                group_values: List) -> Dict:
        """
        Compare predictions across different groups.
        
        Args:
            X: Feature matrix
            group_feature: Feature to group by
            group_values: Values of the group feature to compare
            
        Returns:
            Dictionary with group comparison results
        """
        print(f"Comparing predictions across {group_feature} groups...")
        
        if self.shap_values is None:
            self.compute_shap_values(X)
        
        if group_feature not in self.feature_names:
            raise ValueError(f"Group feature {group_feature} not found in features")
        
        # Get the same sample that was used for SHAP computation
        sample_size = 1000
        if len(X) > sample_size:
            sample_indices = np.random.choice(len(X), sample_size, replace=False)
            X_sample = X.iloc[sample_indices]
        else:
            X_sample = X
        
        feature_idx = self.feature_names.index(group_feature)
        feature_values = X_sample.iloc[:, feature_idx]
        
        group_comparison = {}
        
        for group_value in group_values:
            mask = feature_values == group_value
            if mask.sum() > 0:
                # Handle multi-dimensional SHAP values
                if len(self.shap_values.shape) == 3:  # (samples, features, classes)
                    group_shap = self.shap_values[mask, :, 1]  # Use positive class
                else:  # (samples, features)
                    group_shap = self.shap_values[mask]
                
                group_predictions = self.model.predict(X_sample[mask])
                
                group_comparison[group_value] = {
                    'count': mask.sum(),
                    'approval_rate': (group_predictions == 'Approved').mean(),
                    'mean_shap_values': group_shap.mean(0).tolist(),
                    'std_shap_values': group_shap.std(0).tolist(),
                    'feature_importance': np.abs(group_shap).mean(0).tolist()
                }
        
        return group_comparison
    
    def generate_bias_report(self, X: pd.DataFrame) -> Dict:
        """
        Generate comprehensive bias report using SHAP analysis.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with comprehensive bias report
        """
        print("Generating comprehensive bias report...")
        
        # Analyze feature importance
        importance_df = self.analyze_feature_importance(X)
        
        # Analyze sensitive feature bias
        sensitive_bias = self.analyze_sensitive_feature_bias(X)
        
        # Create plots
        plot_dir = create_plot_dir()
        plot_files = self.create_shap_plots(X, plot_dir)
        
        # Compare groups
        group_comparisons = {}
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.feature_names:
                feature_idx = self.feature_names.index(sensitive_feature)
                unique_values = X.iloc[:, feature_idx].unique()
                group_comparisons[sensitive_feature] = self.compare_group_predictions(
                    X, sensitive_feature, unique_values
                )
        
        # Compile report
        report = {
            'feature_importance': importance_df.to_dict('records'),
            'sensitive_feature_bias': sensitive_bias,
            'group_comparisons': group_comparisons,
            'plot_files': plot_files,
            'summary': {
                'total_features': len(self.feature_names),
                'sensitive_features': self.sensitive_features,
                'top_features': importance_df.head(5)['feature'].tolist(),
                'model_type': type(self.model).__name__
            }
        }
        
        return report
    
    def run_shap_analysis_pipeline(self, X: pd.DataFrame) -> Dict:
        """
        Run complete SHAP analysis pipeline.
        
        Args:
            X: Feature matrix
            
        Returns:
            Dictionary with all SHAP analysis results
        """
        print("=" * 50)
        print("STARTING SHAP ANALYSIS PIPELINE")
        print("=" * 50)
        
        # Compute SHAP values
        self.compute_shap_values(X)
        
        # Analyze feature importance
        importance_df = self.analyze_feature_importance(X)
        print(f"Top 5 most important features:")
        for i, row in importance_df.head(5).iterrows():
            print(f"  {row['feature']}: {row['importance']:.4f}")
        
        # Analyze sensitive feature bias
        sensitive_bias = self.analyze_sensitive_feature_bias(X)
        print(f"\nSensitive feature bias analysis:")
        for feature, bias_data in sensitive_bias.items():
            print(f"  {feature}:")
            for value, stats in bias_data.items():
                print(f"    {value}: mean SHAP = {stats['mean_shap']:.4f}")
        
        # Generate comprehensive report
        report = self.generate_bias_report(X)
        
        # Save results
        from utils import save_results
        save_results(report, 'results/shap_analysis_results.json')
        
        print("\nSHAP analysis completed successfully!")
        print("Results saved to 'results/shap_analysis_results.json'")
        
        return report

def main():
    """Main function to run the SHAP analysis pipeline."""
    # Load preprocessed data
    from utils import load_results
    try:
        preprocessing_results = load_results('results/preprocessing_results.json')
        bias_results = load_results('results/bias_detection_results.json')
        
        # Initialize SHAP explainer
        explainer = SHAPExplainer(
            model_path='models/baseline_model.pkl',
            results_path='results/bias_detection_results.json'
        )
        
        # Set feature names and sensitive features from preprocessing results
        explainer.feature_names = preprocessing_results['feature_names']
        explainer.sensitive_features = preprocessing_results['sensitive_cols']
        
        # Run SHAP analysis
        X_test = preprocessing_results['X_test']
        results = explainer.run_shap_analysis_pipeline(X_test)
        
        print("\nSHAP analysis results saved to 'results/shap_analysis_results.json'")
        
    except FileNotFoundError as e:
        print(f"Required files not found: {e}")
        print("Please run eda_preprocessing.py and bias_detection.py first.")

if __name__ == "__main__":
    main() 