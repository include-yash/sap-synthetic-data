"""
Fairlearn Metrics Module.
Comprehensive fairness evaluation using Fairlearn metrics and bias quantification.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from fairlearn.metrics import (
    demographic_parity_difference, equalized_odds_difference,
    demographic_parity_ratio, equalized_odds_ratio,
    selection_rate, false_positive_rate, false_negative_rate,
    true_positive_rate, true_negative_rate
)
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import (
    ExponentiatedGradient, DemographicParity, EqualizedOdds,
    ErrorRateParity, TruePositiveRateParity
)
import warnings
warnings.filterwarnings('ignore')

from utils import (
    load_model, load_results, create_plot_dir, save_plot,
    save_results
)

class FairnessMetrics:
    """
    Comprehensive fairness evaluation class using Fairlearn metrics.
    Provides detailed bias quantification and fairness analysis.
    """
    
    def __init__(self, model_path: str = None, results_path: str = None):
        """
        Initialize the fairness metrics analyzer.
        
        Args:
            model_path: Path to saved model
            results_path: Path to bias detection results
        """
        self.model = None
        self.X_test = None
        self.y_test = None
        self.sensitive_features = []
        self.feature_names = []
        
        # Load model and results if provided
        if model_path:
            self.load_model_and_data(model_path, results_path)
    
    def load_model_and_data(self, model_path: str, results_path: str = None):
        """
        Load trained model and test data.
        
        Args:
            model_path: Path to saved model
            results_path: Path to preprocessing results
        """
        print("Loading model and data...")
        
        # Load model
        self.model = load_model(model_path)
        
        # Load test data
        if results_path:
            try:
                preprocessing_results = load_results(results_path)
                self.X_test = preprocessing_results['X_test']
                self.y_test = preprocessing_results['y_test']
                self.feature_names = preprocessing_results['feature_names']
                self.sensitive_features = preprocessing_results['sensitive_cols']
            except FileNotFoundError:
                print("Results file not found. Will need to provide data manually.")
    
    def calculate_basic_metrics(self, y_true: pd.Series, y_pred: pd.Series, 
                               sensitive_features: pd.DataFrame) -> Dict:
        """
        Calculate basic fairness metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_features: Sensitive feature values
            
        Returns:
            Dictionary with basic fairness metrics
        """
        print("Calculating basic fairness metrics...")
        
        # Convert to binary
        y_true_bin = (y_true == 'Approved').astype(int) if y_true.dtype == object else y_true
        y_pred_bin = (y_pred == 'Approved').astype(int) if y_pred.dtype == object else y_pred
        
        metrics = {}
        
        # Overall metrics
        metrics['overall'] = {
            'selection_rate': selection_rate(y_true_bin, y_pred_bin),
            'true_positive_rate': true_positive_rate(y_true_bin, y_pred_bin),
            'false_positive_rate': false_positive_rate(y_true_bin, y_pred_bin),
            'true_negative_rate': true_negative_rate(y_true_bin, y_pred_bin),
            'false_negative_rate': false_negative_rate(y_true_bin, y_pred_bin)
        }
        
        # Metrics by sensitive feature
        for feature in sensitive_features.columns:
            feature_values = sensitive_features[feature]
            unique_values = feature_values.unique()
            
            feature_metrics = {}
            for value in unique_values:
                mask = feature_values == value
                if mask.sum() > 0:
                    y_true_subset = y_true_bin[mask]
                    y_pred_subset = y_pred_bin[mask]
                    
                    feature_metrics[value] = {
                        'count': mask.sum(),
                        'selection_rate': selection_rate(y_true_subset, y_pred_subset),
                        'true_positive_rate': true_positive_rate(y_true_subset, y_pred_subset),
                        'false_positive_rate': false_positive_rate(y_true_subset, y_pred_subset),
                        'true_negative_rate': true_negative_rate(y_true_subset, y_pred_subset),
                        'false_negative_rate': false_negative_rate(y_true_subset, y_pred_subset)
                    }
            
            metrics[feature] = feature_metrics
        
        return metrics
    
    def calculate_fairness_metrics(self, y_true: pd.Series, y_pred: pd.Series, 
                                  sensitive_features: pd.DataFrame) -> Dict:
        """
        Calculate comprehensive fairness metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_features: Sensitive feature values
            
        Returns:
            Dictionary with fairness metrics
        """
        print("Calculating comprehensive fairness metrics...")
        
        # Convert to binary
        y_true_bin = (y_true == 'Approved').astype(int) if y_true.dtype == object else y_true
        y_pred_bin = (y_pred == 'Approved').astype(int) if y_pred.dtype == object else y_pred
        
        fairness_metrics = {}
        
        # Calculate metrics for each sensitive feature
        for feature in sensitive_features.columns:
            feature_values = sensitive_features[feature]
            
            # Demographic parity
            dp_diff = demographic_parity_difference(y_true_bin, y_pred_bin, sensitive_features=feature_values)
            dp_ratio = demographic_parity_ratio(y_true_bin, y_pred_bin, sensitive_features=feature_values)
            
            # Equalized odds
            eo_diff = equalized_odds_difference(y_true_bin, y_pred_bin, sensitive_features=feature_values)
            eo_ratio = equalized_odds_ratio(y_true_bin, y_pred_bin, sensitive_features=feature_values)
            
            fairness_metrics[feature] = {
                'demographic_parity_difference': dp_diff,
                'demographic_parity_ratio': dp_ratio,
                'equalized_odds_difference': eo_diff,
                'equalized_odds_ratio': eo_ratio
            }
        
        # Overall fairness metrics
        overall_dp_diff = demographic_parity_difference(y_true_bin, y_pred_bin, sensitive_features=sensitive_features)
        overall_eo_diff = equalized_odds_difference(y_true_bin, y_pred_bin, sensitive_features=sensitive_features)
        
        fairness_metrics['overall'] = {
            'demographic_parity_difference': overall_dp_diff,
            'equalized_odds_difference': overall_eo_diff
        }
        
        return fairness_metrics
    
    def analyze_bias_patterns(self, y_true: pd.Series, y_pred: pd.Series, 
                             sensitive_features: pd.DataFrame) -> Dict:
        """
        Analyze bias patterns in approval rates and accuracy.
        """
        print("Analyzing bias patterns...")
        
        # Convert to binary
        y_true_bin = (y_true == 'Approved').astype(int) if y_true.dtype == object else y_true
        y_pred_bin = (y_pred == 'Approved').astype(int) if y_pred.dtype == object else y_pred
        
        bias_patterns = {}
        
        for feature in sensitive_features.columns:
            feature_values = sensitive_features[feature]
            unique_values = feature_values.unique()
            
            pattern = {}
            for value in unique_values:
                mask = feature_values == value
                if mask.sum() > 0:
                    approval_rate = y_pred_bin[mask].mean()
                    accuracy = (y_true_bin[mask] == y_pred_bin[mask]).mean()
                    pattern[value] = {
                        'count': mask.sum(),
                        'approval_rate': approval_rate,
                        'accuracy': accuracy
                    }
            bias_patterns[feature] = pattern
        
        return bias_patterns
    
    def create_fairness_plots(self, y_true: pd.Series, y_pred: pd.Series, 
                             sensitive_features: pd.DataFrame, plot_dir: str = "plots") -> Dict:
        """
        Create fairness visualization plots.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_features: Sensitive feature values
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        print("Creating fairness plots...")
        
        plot_files = {}
        
        # 1. Approval rates by sensitive features
        fig, axes = plt.subplots(1, len(sensitive_features.columns), figsize=(15, 5))
        if len(sensitive_features.columns) == 1:
            axes = [axes]
        
        for i, feature in enumerate(sensitive_features.columns):
            feature_values = sensitive_features[feature]
            unique_values = feature_values.unique()
            
            approval_rates = []
            labels = []
            
            for value in unique_values:
                mask = feature_values == value
                if mask.sum() > 0:
                    approval_rate = (y_pred[mask] == 'Approved').mean()
                    approval_rates.append(approval_rate)
                    labels.append(str(value))
            
            axes[i].bar(labels, approval_rates)
            axes[i].set_title(f'Approval Rates by {feature}')
            axes[i].set_ylabel('Approval Rate')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        save_plot(fig, 'approval_rates_by_sensitive_features.png', plot_dir)
        plot_files['approval_rates'] = 'approval_rates_by_sensitive_features.png'
        
        # 2. Accuracy by sensitive features
        fig, axes = plt.subplots(1, len(sensitive_features.columns), figsize=(15, 5))
        if len(sensitive_features.columns) == 1:
            axes = [axes]
        
        for i, feature in enumerate(sensitive_features.columns):
            feature_values = sensitive_features[feature]
            unique_values = feature_values.unique()
            
            accuracies = []
            labels = []
            
            for value in unique_values:
                mask = feature_values == value
                if mask.sum() > 0:
                    accuracy = (y_true[mask] == y_pred[mask]).mean()
                    accuracies.append(accuracy)
                    labels.append(str(value))
            
            axes[i].bar(labels, accuracies)
            axes[i].set_title(f'Accuracy by {feature}')
            axes[i].set_ylabel('Accuracy')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        save_plot(fig, 'accuracy_by_sensitive_features.png', plot_dir)
        plot_files['accuracy'] = 'accuracy_by_sensitive_features.png'
        
        # 3. Fairness metrics heatmap
        fairness_metrics = self.calculate_fairness_metrics(y_true, y_pred, sensitive_features)
        
        # Prepare data for heatmap
        metrics_data = []
        feature_names = []
        
        for feature in sensitive_features.columns:
            if feature in fairness_metrics:
                feature_names.append(feature)
                metrics_data.append([
                    fairness_metrics[feature]['demographic_parity_difference'],
                    fairness_metrics[feature]['equalized_odds_difference']
                ])
        
        if metrics_data:
            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(metrics_data, cmap='RdYlBu_r')
            
            ax.set_xticks(range(2))
            ax.set_yticks(range(len(feature_names)))
            ax.set_xticklabels(['Demographic Parity', 'Equalized Odds'])
            ax.set_yticklabels(feature_names)
            
            # Add colorbar
            cbar = ax.figure.colorbar(im, ax=ax)
            cbar.ax.set_ylabel('Difference', rotation=-90, va="bottom")
            
            # Add text annotations
            for i in range(len(feature_names)):
                for j in range(2):
                    text = ax.text(j, i, f'{metrics_data[i][j]:.3f}',
                                 ha="center", va="center", color="black")
            
            ax.set_title('Fairness Metrics by Sensitive Features')
            plt.tight_layout()
            save_plot(fig, 'fairness_metrics_heatmap.png', plot_dir)
            plot_files['fairness_heatmap'] = 'fairness_metrics_heatmap.png'
        
        return plot_files
    
    def generate_fairness_report(self, y_true: pd.Series, y_pred: pd.Series, 
                                sensitive_features: pd.DataFrame) -> Dict:
        """
        Generate comprehensive fairness report.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            sensitive_features: Sensitive feature values
            
        Returns:
            Dictionary with comprehensive fairness report
        """
        print("Generating comprehensive fairness report...")
        
        # Calculate all metrics
        basic_metrics = self.calculate_basic_metrics(y_true, y_pred, sensitive_features)
        fairness_metrics = self.calculate_fairness_metrics(y_true, y_pred, sensitive_features)
        bias_patterns = self.analyze_bias_patterns(y_true, y_pred, sensitive_features)
        
        # Create plots
        plot_dir = create_plot_dir()
        plot_files = self.create_fairness_plots(y_true, y_pred, sensitive_features, plot_dir)
        
        # Compile report
        report = {
            'basic_metrics': basic_metrics,
            'fairness_metrics': fairness_metrics,
            'bias_patterns': bias_patterns,
            'plot_files': plot_files,
            'summary': {
                'total_samples': len(y_true),
                'sensitive_features': list(sensitive_features.columns),
                'overall_approval_rate': (y_pred == 'Approved').mean(),
                'overall_accuracy': (y_true == y_pred).mean()
            }
        }
        
        return report
    
    def run_fairness_analysis_pipeline(self, y_true: pd.Series = None, 
                                      y_pred: pd.Series = None, 
                                      sensitive_features: pd.DataFrame = None) -> Dict:
        """
        Run complete fairness analysis pipeline.
        
        Args:
            y_true: True labels (optional if data loaded)
            y_pred: Predicted labels (optional if data loaded)
            sensitive_features: Sensitive feature values (optional if data loaded)
            
        Returns:
            Dictionary with all fairness analysis results
        """
        print("=" * 50)
        print("STARTING FAIRNESS ANALYSIS PIPELINE")
        print("=" * 50)
        
        # Use loaded data if not provided
        if y_true is None and self.y_test is not None:
            y_true = self.y_test
            y_pred = self.model.predict(self.X_test)
            # Map sensitive features to encoded names
            mapped_sensitive_features = []
            for feature in self.sensitive_features:
                if feature == 'gender':
                    mapped_sensitive_features.append('gender_encoded')
                elif feature == 'education':
                    mapped_sensitive_features.append('education_encoded')
                elif feature == 'age':
                    mapped_sensitive_features.append('age')
                else:
                    mapped_sensitive_features.append(feature)
            sensitive_features = self.X_test[mapped_sensitive_features]
        elif y_true is None:
            raise ValueError("Must provide y_true, y_pred, and sensitive_features or load data first")
        
        # Generate comprehensive report
        report = self.generate_fairness_report(y_true, y_pred, sensitive_features)
        
        # Print summary
        print("\nFairness Analysis Summary:")
        print(f"Total samples: {report['summary']['total_samples']}")
        print(f"Overall approval rate: {report['summary']['overall_approval_rate']:.3f}")
        print(f"Overall accuracy: {report['summary']['overall_accuracy']:.3f}")
        
        print("\nFairness Metrics:")
        for feature, metrics in report['fairness_metrics'].items():
            if feature != 'overall':
                print(f"  {feature}:")
                print(f"    Demographic Parity Difference: {metrics['demographic_parity_difference']:.4f}")
                print(f"    Equalized Odds Difference: {metrics['equalized_odds_difference']:.4f}")
        
        # Save results
        save_results(report, 'results/fairness_analysis_results.json')
        
        print("\nFairness analysis completed successfully!")
        print("Results saved to 'results/fairness_analysis_results.json'")
        
        return report

def main():
    """Main function to run the fairness analysis pipeline."""
    # Load preprocessed data
    from utils import load_results
    try:
        preprocessing_results = load_results('results/preprocessing_results.json')
        
        # Initialize fairness analyzer
        fairness_analyzer = FairnessMetrics(
            model_path='models/baseline_model.pkl',
            results_path='results/preprocessing_results.json'
        )
        
        # Run fairness analysis
        results = fairness_analyzer.run_fairness_analysis_pipeline()
        
        print("\nFairness analysis results saved to 'results/fairness_analysis_results.json'")
        
    except FileNotFoundError as e:
        print(f"Required files not found: {e}")
        print("Please run eda_preprocessing.py and bias_detection.py first.")

if __name__ == "__main__":
    main() 