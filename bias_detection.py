"""
Bias Detection Module.
Trains baseline models and detects bias using SHAP and Fairlearn.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import shap
import fairlearn
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
from fairlearn.postprocessing import ThresholdOptimizer
from fairlearn.reductions import ExponentiatedGradient, DemographicParity, EqualizedOdds
import warnings
warnings.filterwarnings('ignore')

from utils import (
    save_model, load_model, plot_feature_importance, get_feature_importance,
    create_plot_dir, save_plot
)

class BiasDetector:
    """
    Comprehensive bias detection class using multiple techniques.
    Trains baseline models and analyzes bias using SHAP and Fairlearn.
    """
    
    def __init__(self, X_train: pd.DataFrame, X_test: pd.DataFrame, 
                 y_train: pd.Series, y_test: pd.Series, 
                 feature_names: List[str], sensitive_features: List[str]):
        """
        Initialize the bias detector.
        
        Args:
            X_train: Training features
            X_test: Test features
            y_train: Training targets
            y_test: Test targets
            feature_names: List of feature names
            sensitive_features: List of sensitive feature names
        """
        self.X_train = X_train
        self.X_test = X_test
        self.y_train = y_train
        self.y_test = y_test
        self.feature_names = feature_names
        self.sensitive_features = sensitive_features
        
        # Models
        self.baseline_model = None
        self.shap_explainer = None
        self.fairlearn_models = {}
        
        # Results
        self.bias_metrics = {}
        self.shap_values = None
        
    def train_baseline_model(self, model_type: str = 'random_forest') -> Any:
        """
        Train a baseline model.
        
        Args:
            model_type: Type of model ('random_forest' or 'logistic')
            
        Returns:
            Trained model
        """
        print(f"Training baseline {model_type} model...")
        
        if model_type == 'random_forest':
            model = RandomForestClassifier(
                n_estimators=100, 
                max_depth=10, 
                random_state=42,
                n_jobs=-1
            )
        elif model_type == 'logistic':
            model = LogisticRegression(
                random_state=42, 
                max_iter=1000
            )
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        # Train model
        model.fit(self.X_train, self.y_train)
        
        # Evaluate
        y_pred = model.predict(self.X_test)
        accuracy = accuracy_score(self.y_test, y_pred)
        
        print(f"Baseline model accuracy: {accuracy:.4f}")
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        self.baseline_model = model
        return model
    
    def analyze_shap_bias(self, sample_size: int = 1000) -> Dict:
        """
        Analyze bias using SHAP values.
        
        Args:
            sample_size: Number of samples to use for SHAP analysis
            
        Returns:
            Dictionary with SHAP bias analysis results
        """
        print("Analyzing bias using SHAP...")
        
        if self.baseline_model is None:
            raise ValueError("Baseline model must be trained first")
        
        # Sample data for SHAP analysis (for computational efficiency)
        if len(self.X_test) > sample_size:
            sample_indices = np.random.choice(len(self.X_test), sample_size, replace=False)
            X_sample = self.X_test.iloc[sample_indices]
            y_sample = self.y_test.iloc[sample_indices]
        else:
            X_sample = self.X_test
            y_sample = self.y_test
        
        # Create SHAP explainer
        if hasattr(self.baseline_model, 'feature_importances_'):
            # Tree-based model
            self.shap_explainer = shap.TreeExplainer(self.baseline_model)
        else:
            # Linear model
            self.shap_explainer = shap.LinearExplainer(self.baseline_model, self.X_train)
        
        # Calculate SHAP values
        self.shap_values = self.shap_explainer.shap_values(X_sample)
        
        # If SHAP values is a list (for classification), take the positive class
        if isinstance(self.shap_values, list):
            self.shap_values = self.shap_values[1]  # Positive class
        
        # Analyze bias by sensitive features
        bias_analysis = {}
        
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.feature_names:
                feature_idx = self.feature_names.index(sensitive_feature)
                
                # Calculate mean SHAP values by feature value
                feature_values = X_sample.iloc[:, feature_idx]
                unique_values = feature_values.unique()
                
                mean_shap_by_value = {}
                for value in unique_values:
                    mask = feature_values == value
                    mean_shap = np.mean(self.shap_values[mask, feature_idx])
                    mean_shap_by_value[value] = mean_shap
                
                bias_analysis[sensitive_feature] = mean_shap_by_value
        
        # Create SHAP plots
        plot_dir = create_plot_dir()
        
        # Summary plot
        fig = plt.figure(figsize=(12, 8))
        shap.summary_plot(self.shap_values, X_sample, feature_names=self.feature_names, show=False)
        save_plot(fig, 'shap_summary_plot.png', plot_dir)
        
        # Feature importance plot
        # SHAP values shape is (samples, features, classes), so we need to mean across samples and classes
        feature_importance = np.abs(self.shap_values).mean(axis=(0, 2))  # Mean across samples and classes
        print(f"SHAP values shape: {self.shap_values.shape}")
        print(f"Feature importance shape: {feature_importance.shape}")
        print(f"Feature names length: {len(self.feature_names)}")
        
        importance_df = pd.DataFrame({
            'feature': self.feature_names,
            'importance': feature_importance
        }).sort_values('importance', ascending=False)
        
        fig = plot_feature_importance(importance_df, "SHAP Feature Importance")
        save_plot(fig, 'shap_feature_importance.png', plot_dir)
        
        # Waterfall plot for a few samples
        for i in range(min(3, len(X_sample))):
            try:
                fig = plt.figure(figsize=(10, 6))
                # For multi-output models, we need to select a specific class
                shap_values_single = self.shap_values[i, :, 1]  # Use class 1 (positive class)
                shap.waterfall_plot(
                    shap.Explanation(
                        values=shap_values_single, 
                        base_values=self.shap_explainer.expected_value[1] if hasattr(self.shap_explainer.expected_value, '__len__') else self.shap_explainer.expected_value,
                        data=X_sample.iloc[i].values,
                        feature_names=self.feature_names
                    ),
                    show=False
                )
                save_plot(fig, f'shap_waterfall_sample_{i}.png', plot_dir)
            except Exception as e:
                print(f"Warning: Could not create waterfall plot for sample {i}: {e}")
                continue
        
        return bias_analysis
    
    def analyze_fairlearn_bias(self) -> Dict:
        """
        Analyze bias using Fairlearn metrics.
        
        Returns:
            Dictionary with Fairlearn bias analysis results
        """
        print("Analyzing bias using Fairlearn...")
        
        if self.baseline_model is None:
            raise ValueError("Baseline model must be trained first")
        
        # Get predictions
        y_pred = self.baseline_model.predict(self.X_test)
        y_pred_proba = self.baseline_model.predict_proba(self.X_test)[:, 1]
        
        # Convert string labels to binary for Fairlearn
        # Assuming 'Approved' is the positive class (1) and 'Rejected' is negative (0)
        y_test_binary = (self.y_test == 'Approved').astype(int)
        y_pred_binary = (y_pred == 'Approved').astype(int)
        
        # Calculate bias metrics for each sensitive feature
        bias_metrics = {}
        
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.feature_names:
                feature_idx = self.feature_names.index(sensitive_feature)
                sensitive_values = self.X_test.iloc[:, feature_idx]
                
                # Demographic parity difference
                dp_diff = demographic_parity_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=sensitive_values
                )
                
                # Equalized odds difference
                eo_diff = equalized_odds_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=sensitive_values
                )
                
                bias_metrics[sensitive_feature] = {
                    'demographic_parity_difference': dp_diff,
                    'equalized_odds_difference': eo_diff
                }
            else:
                print(f"Warning: Sensitive feature '{sensitive_feature}' not found in feature names")
        
        # Only calculate overall metrics if we have valid sensitive features
        if bias_metrics:
            # Overall bias metrics
            overall_metrics = {
                'overall_demographic_parity_difference': demographic_parity_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=self.X_test[self.sensitive_features]
                ),
                'overall_equalized_odds_difference': equalized_odds_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=self.X_test[self.sensitive_features]
                )
            }
            
            bias_metrics['overall'] = overall_metrics
        else:
            print("Warning: No valid sensitive features found for bias analysis")
            bias_metrics['overall'] = {
                'overall_demographic_parity_difference': 0.0,
                'overall_equalized_odds_difference': 0.0
            }
        

        
        self.bias_metrics = bias_metrics
        
        return bias_metrics
    
    def train_fairlearn_models(self) -> Dict:
        """
        Train Fairlearn models for bias mitigation.
        
        Returns:
            Dictionary with trained Fairlearn models
        """
        print("Training Fairlearn models for bias mitigation...")
        
        if self.baseline_model is None:
            raise ValueError("Baseline model must be trained first")
        
        # Get predictions from baseline model
        y_pred_proba = self.baseline_model.predict_proba(self.X_test)[:, 1]
        
        # Convert string labels to binary for Fairlearn
        y_train_binary = (self.y_train == 'Approved').astype(int)
        # y_test_binary = (self.y_test == 'Approved').astype(int)  # Not used in .fit(), but keep for reference
        
        # Train different Fairlearn models
        models = {}
        
        # Use only the first sensitive feature for Fairlearn postprocessing
        main_sensitive = self.sensitive_features[0]
        
        # 1. ThresholdOptimizer (Post-processing)
        print("Training ThresholdOptimizer...")
        threshold_optimizer = ThresholdOptimizer(
            estimator=self.baseline_model,
            constraints="demographic_parity"
        )
        threshold_optimizer.fit(self.X_train, y_train_binary, sensitive_features=self.X_train[main_sensitive])
        models['threshold_optimizer'] = threshold_optimizer
        
        # 2. ExponentiatedGradient with DemographicParity
        print("Training ExponentiatedGradient with DemographicParity...")
        try:
            exp_grad_dp = ExponentiatedGradient(
                estimator=LogisticRegression(random_state=42),
                constraints=DemographicParity()
            )
            exp_grad_dp.fit(self.X_train, y_train_binary, sensitive_features=self.X_train[main_sensitive])
            models['exponentiated_gradient_dp'] = exp_grad_dp
        except Exception as e:
            print(f"Could not train ExponentiatedGradient with DemographicParity: {e}")
        
        # 3. ExponentiatedGradient with EqualizedOdds
        print("Training ExponentiatedGradient with EqualizedOdds...")
        try:
            exp_grad_eo = ExponentiatedGradient(
                estimator=LogisticRegression(random_state=42),
                constraints=EqualizedOdds()
            )
            exp_grad_eo.fit(self.X_train, y_train_binary, sensitive_features=self.X_train[main_sensitive])
            models['exponentiated_gradient_eo'] = exp_grad_eo
        except Exception as e:
            print(f"Could not train ExponentiatedGradient with EqualizedOdds: {e}")
        
        self.fairlearn_models = models
        
        return models
    
    def evaluate_fairlearn_models(self) -> Dict:
        """
        Evaluate Fairlearn models and compare with baseline.
        
        Returns:
            Dictionary with evaluation results
        """
        print("Evaluating Fairlearn models...")
        
        if not self.fairlearn_models:
            raise ValueError("Fairlearn models must be trained first")
        
        results = {}
        
        # Use only the first sensitive feature for metrics
        main_sensitive = self.sensitive_features[0]
        
        # Convert string labels to binary for Fairlearn metrics
        y_test_binary = (self.y_test == 'Approved').astype(int)
        
        # Baseline model evaluation
        y_pred_baseline = self.baseline_model.predict(self.X_test)
        y_pred_baseline_binary = (y_pred_baseline == 'Approved').astype(int) if y_pred_baseline.dtype == object or y_pred_baseline.dtype == 'str' else y_pred_baseline
        baseline_accuracy = accuracy_score(y_test_binary, y_pred_baseline_binary)
        
        baseline_dp_diff = demographic_parity_difference(
            y_true=y_test_binary,
            y_pred=y_pred_baseline_binary,
            sensitive_features=self.X_test[main_sensitive]
        )
        
        baseline_eo_diff = equalized_odds_difference(
            y_true=y_test_binary,
            y_pred=y_pred_baseline_binary,
            sensitive_features=self.X_test[main_sensitive]
        )
        
        results['baseline'] = {
            'accuracy': baseline_accuracy,
            'demographic_parity_difference': baseline_dp_diff,
            'equalized_odds_difference': baseline_eo_diff
        }
        
        # Evaluate each Fairlearn model
        for model_name, model in self.fairlearn_models.items():
            try:
                # Handle different model types
                if model_name == 'threshold_optimizer':
                    # ThresholdOptimizer requires sensitive_features in predict
                    y_pred = model.predict(self.X_test, sensitive_features=self.X_test[main_sensitive])
                else:
                    # Other models don't need sensitive_features
                    y_pred = model.predict(self.X_test)
                
                # If the model returns string labels, convert to binary
                if hasattr(y_pred, 'dtype') and (y_pred.dtype == object or y_pred.dtype == 'str'):
                    y_pred_binary = (y_pred == 'Approved').astype(int)
                else:
                    y_pred_binary = y_pred
                accuracy = accuracy_score(y_test_binary, y_pred_binary)
                
                dp_diff = demographic_parity_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=self.X_test[main_sensitive]
                )
                
                eo_diff = equalized_odds_difference(
                    y_true=y_test_binary,
                    y_pred=y_pred_binary,
                    sensitive_features=self.X_test[main_sensitive]
                )
                
                results[model_name] = {
                    'accuracy': accuracy,
                    'demographic_parity_difference': dp_diff,
                    'equalized_odds_difference': eo_diff
                }
                
            except Exception as e:
                print(f"Error evaluating {model_name}: {e}")
                results[model_name] = {'error': str(e)}
        
        return results
    
    def run_bias_detection_pipeline(self) -> Dict:
        """
        Run complete bias detection pipeline.
        
        Returns:
            Dictionary with all bias detection results
        """
        print("=" * 50)
        print("STARTING BIAS DETECTION PIPELINE")
        print("=" * 50)
        
        # Train baseline model
        self.train_baseline_model('random_forest')
        
        # Analyze SHAP bias
        shap_bias = self.analyze_shap_bias()
        
        # Analyze Fairlearn bias
        fairlearn_bias = self.analyze_fairlearn_bias()
        
        # Train Fairlearn models
        fairlearn_models = self.train_fairlearn_models()
        
        # Evaluate Fairlearn models
        fairlearn_evaluation = self.evaluate_fairlearn_models()
        
        # Compile results
        results = {
            'shap_bias_analysis': shap_bias,
            'fairlearn_bias_metrics': fairlearn_bias,
            'fairlearn_models': fairlearn_models,
            'fairlearn_evaluation': fairlearn_evaluation,
            'baseline_model': self.baseline_model,
            'shap_explainer': self.shap_explainer,
            'shap_values': self.shap_values
        }
        
        # Save models
        save_model(self.baseline_model, 'models/baseline_model.pkl')
        
        print("\nBias detection completed successfully!")
        print("Results saved to models/ directory")
        
        return results

def main():
    """Main function to run the bias detection pipeline."""
    # Load preprocessed data
    from utils import load_results
    try:
        preprocessing_results = load_results('results/preprocessing_results.json')
        
        # Map sensitive features to encoded feature names
        sensitive_features = []
        for feature in preprocessing_results['sensitive_cols']:
            if feature == 'gender':
                sensitive_features.append('gender_encoded')
            elif feature == 'education':
                sensitive_features.append('education_encoded')
            elif feature == 'age':
                sensitive_features.append('age')
            else:
                sensitive_features.append(feature)
        
        # Initialize bias detector
        detector = BiasDetector(
            X_train=preprocessing_results['X_train'],
            X_test=preprocessing_results['X_test'],
            y_train=preprocessing_results['y_train'],
            y_test=preprocessing_results['y_test'],
            feature_names=preprocessing_results['feature_names'],
            sensitive_features=sensitive_features
        )
        
        # Run bias detection pipeline
        results = detector.run_bias_detection_pipeline()
        
        # Save results
        from utils import save_results
        save_results(results, 'results/bias_detection_results.json')
        
        print("\nBias detection results saved to 'results/bias_detection_results.json'")
        
    except FileNotFoundError:
        print("Preprocessing results not found. Please run eda_preprocessing.py first.")

if __name__ == "__main__":
    main() 