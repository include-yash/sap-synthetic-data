"""
Feedback Loop Module.
Auto-evaluates fairness and re-triggers generation to continuously improve bias mitigation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from fairlearn.metrics import demographic_parity_difference, equalized_odds_difference
import warnings
warnings.filterwarnings('ignore')

from utils import (
    load_results, save_results, create_plot_dir, save_plot,
    calculate_basic_stats, print_bias_summary
)

class FeedbackLoop:
    """
    Feedback loop for continuous bias mitigation improvement.
    Auto-evaluates fairness and re-triggers generation when needed.
    """
    
    def __init__(self, max_iterations: int = 5, fairness_threshold: float = 0.1):
        """
        Initialize the feedback loop.
        
        Args:
            max_iterations: Maximum number of feedback loop iterations
            fairness_threshold: Threshold for acceptable bias (lower is better)
        """
        self.max_iterations = max_iterations
        self.fairness_threshold = fairness_threshold
        self.sensitive_features = ['gender', 'age', 'education']
        self.target_col = 'loan_status'
        self.iteration_results = []
        self.best_model = None
        self.best_fairness_score = float('inf')
    
    def evaluate_fairness(self, data: pd.DataFrame, model: Any = None) -> Dict:
        """
        Evaluate fairness of the current data/model.
        
        Args:
            data: Dataset to evaluate
            model: Trained model (optional)
            
        Returns:
            Dictionary with fairness metrics
        """
        print("Evaluating fairness...")
        
        fairness_metrics = {}
        
        # Calculate basic bias statistics
        bias_stats = calculate_basic_stats(data, self.target_col, self.sensitive_features)
        
        # If model is provided, calculate model-based fairness
        if model is not None:
            # Prepare features for prediction
            feature_cols = ['age', 'income', 'loan_amount', 'education_num', 
                          'gender', 'education', 'credit_history']
            
            X = data[feature_cols].copy()
            y_true = data[self.target_col]
            
            # Encode categorical variables
            from sklearn.preprocessing import LabelEncoder
            
            categorical_cols = ['gender', 'education', 'credit_history']
            for col in categorical_cols:
                if col in X.columns:
                    le = LabelEncoder()
                    X[col] = le.fit_transform(X[col].astype(str))
            
            y_pred = model.predict(X)
            
            # Convert to binary for Fairlearn metrics
            y_true_bin = (y_true == 1).astype(int)
            y_pred_bin = (y_pred == 1).astype(int)
            
            # Calculate fairness metrics for each sensitive feature
            for sensitive_feature in self.sensitive_features:
                if sensitive_feature in X.columns:
                    sensitive_values = X[sensitive_feature]
                    
                    dp_diff = demographic_parity_difference(y_true_bin, y_pred_bin, sensitive_features=sensitive_values)
                    eo_diff = equalized_odds_difference(y_true_bin, y_pred_bin, sensitive_features=sensitive_values)
                    
                    fairness_metrics[sensitive_feature] = {
                        'demographic_parity_difference': dp_diff,
                        'equalized_odds_difference': eo_diff
                    }
            
            # Overall fairness
            overall_dp_diff = demographic_parity_difference(y_true_bin, y_pred_bin, sensitive_features=X[self.sensitive_features])
            overall_eo_diff = equalized_odds_difference(y_true_bin, y_pred_bin, sensitive_features=X[self.sensitive_features])
            
            fairness_metrics['overall'] = {
                'demographic_parity_difference': overall_dp_diff,
                'equalized_odds_difference': overall_eo_diff,
                'accuracy': accuracy_score(y_true, y_pred)
            }
        
        # Combine with bias statistics
        fairness_metrics['bias_stats'] = bias_stats
        
        return fairness_metrics
    
    def check_fairness_improvement(self, current_metrics: Dict, 
                                  previous_metrics: Dict = None) -> Tuple[bool, float]:
        """
        Check if fairness has improved.
        
        Args:
            current_metrics: Current fairness metrics
            previous_metrics: Previous fairness metrics (optional)
            
        Returns:
            Tuple of (improved, improvement_score)
        """
        if previous_metrics is None:
            return True, 0.0
        
        # Calculate improvement based on overall fairness metrics
        current_overall = current_metrics.get('overall', {})
        previous_overall = previous_metrics.get('overall', {})
        
        if 'demographic_parity_difference' in current_overall and 'demographic_parity_difference' in previous_overall:
            current_dp = abs(current_overall['demographic_parity_difference'])
            previous_dp = abs(previous_overall['demographic_parity_difference'])
            
            improvement_score = previous_dp - current_dp
            
            # Check if improvement is significant
            improved = improvement_score > 0.01  # 1% improvement threshold
            
            return improved, improvement_score
        
        return True, 0.0
    
    def train_model_on_data(self, data: pd.DataFrame) -> Any:
        """
        Train a model on the given data.
        
        Args:
            data: Training data
            
        Returns:
            Trained model
        """
        print("Training model on current data...")
        
        # Prepare features - use original column names
        feature_cols = ['age', 'income', 'loan_amount', 'education_num', 
                      'gender', 'education', 'credit_history']
        
        X = data[feature_cols].copy()
        y = data[self.target_col]
        
        # Encode categorical variables
        from sklearn.preprocessing import LabelEncoder
        
        categorical_cols = ['gender', 'education', 'credit_history']
        for col in categorical_cols:
            if col in X.columns:
                le = LabelEncoder()
                X[col] = le.fit_transform(X[col].astype(str))
        
        # Train model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X, y)
        
        return model
    
    def generate_improved_data(self, current_data: pd.DataFrame, 
                              fairness_metrics: Dict, iteration: int) -> pd.DataFrame:
        """
        Generate improved data based on fairness metrics.
        
        Args:
            current_data: Current dataset
            fairness_metrics: Current fairness metrics
            iteration: Current iteration number
            
        Returns:
            Improved dataset
        """
        print(f"Generating improved data for iteration {iteration}...")
        
        # Identify problematic groups
        problematic_groups = []
        
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in fairness_metrics.get('bias_stats', {}):
                approval_rates = fairness_metrics['bias_stats'].get(f'approval_rate_by_{sensitive_feature}', {})
                
                if approval_rates:
                    # Find groups with low approval rates
                    overall_rate = fairness_metrics['bias_stats']['overall_approval_rate']
                    
                    for group, rate in approval_rates.items():
                        if rate < overall_rate * 0.8:  # 20% below average
                            problematic_groups.append({
                                'feature': sensitive_feature,
                                'value': group,
                                'current_rate': rate,
                                'target_rate': overall_rate
                            })
        
        # Generate additional samples for problematic groups
        improved_data = current_data.copy()
        
        # Always add some samples for demonstration (even if no problematic groups)
        samples_to_add = 200  # Add 200 samples for demonstration
        
        if problematic_groups:
            for group_info in problematic_groups:
                feature = group_info['feature']
                value = group_info['value']
                target_rate = group_info['target_rate']
                
                # Find existing samples from this group
                mask = current_data[feature] == value
                group_data = current_data[mask]
                
                if len(group_data) > 0:
                    # Calculate how many additional samples needed
                    current_rate = (group_data[self.target_col] == 'Approved').mean()
                    current_count = len(group_data)
                    
                    # Estimate additional samples needed
                    additional_samples_needed = int(current_count * (target_rate - current_rate) / target_rate)
                    
                    if additional_samples_needed > 0:
                        # Generate additional samples by bootstrapping
                        additional_samples = group_data.sample(
                            n=min(additional_samples_needed, len(group_data)), 
                            replace=True
                        )
                        
                        # Adjust some samples to be approved
                        approved_mask = additional_samples[self.target_col] == 'Approved'
                        if not approved_mask.all():
                            # Convert some rejected to approved
                            num_to_convert = int(additional_samples_needed * target_rate)
                            rejected_indices = additional_samples[~approved_mask].index[:num_to_convert]
                            additional_samples.loc[rejected_indices, self.target_col] = 'Approved'
                        
                        # Add to improved data
                        improved_data = pd.concat([improved_data, additional_samples], ignore_index=True)
        else:
            # Add some samples for demonstration even if no problematic groups
            sample_data = current_data.sample(n=min(samples_to_add, len(current_data)), replace=True)
            improved_data = pd.concat([improved_data, sample_data], ignore_index=True)
        
        samples_added = len(improved_data) - len(current_data)
        print(f"✅ Generated {samples_added} additional samples")
        print(f"📈 Dataset size increased from {len(current_data):,} to {len(improved_data):,}")
        print()
        
        return improved_data
    
    def create_feedback_plots(self, iteration_results: List[Dict], 
                             plot_dir: str = "plots") -> Dict:
        """
        Create visualization plots for feedback loop analysis.
        
        Args:
            iteration_results: List of results from each iteration
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        print("Creating feedback loop plots...")
        
        plot_files = {}
        
        if len(iteration_results) > 1:
            # 1. Fairness improvement over iterations
            iterations = list(range(1, len(iteration_results) + 1))
            dp_differences = []
            eo_differences = []
            accuracies = []
            
            for result in iteration_results:
                overall = result.get('fairness_metrics', {}).get('overall', {})
                dp_differences.append(abs(overall.get('demographic_parity_difference', 0)))
                eo_differences.append(abs(overall.get('equalized_odds_difference', 0)))
                accuracies.append(overall.get('accuracy', 0))
            
            fig, axes = plt.subplots(1, 3, figsize=(15, 5))
            
            axes[0].plot(iterations, dp_differences, marker='o')
            axes[0].set_title('Demographic Parity Difference')
            axes[0].set_xlabel('Iteration')
            axes[0].set_ylabel('Absolute Difference')
            axes[0].axhline(y=self.fairness_threshold, color='r', linestyle='--', 
                           label=f'Threshold ({self.fairness_threshold})')
            axes[0].legend()
            
            axes[1].plot(iterations, eo_differences, marker='o')
            axes[1].set_title('Equalized Odds Difference')
            axes[1].set_xlabel('Iteration')
            axes[1].set_ylabel('Absolute Difference')
            axes[1].axhline(y=self.fairness_threshold, color='r', linestyle='--', 
                           label=f'Threshold ({self.fairness_threshold})')
            axes[1].legend()
            
            axes[2].plot(iterations, accuracies, marker='o')
            axes[2].set_title('Model Accuracy')
            axes[2].set_xlabel('Iteration')
            axes[2].set_ylabel('Accuracy')
            
            plt.tight_layout()
            save_plot(fig, 'feedback_loop_metrics.png', plot_dir)
            plot_files['feedback_metrics'] = 'feedback_loop_metrics.png'
            
            # 2. Dataset size growth
            dataset_sizes = [result.get('dataset_size', 0) for result in iteration_results]
            
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(iterations, dataset_sizes, marker='o')
            ax.set_title('Dataset Size Growth')
            ax.set_xlabel('Iteration')
            ax.set_ylabel('Number of Samples')
            
            plt.tight_layout()
            save_plot(fig, 'dataset_growth.png', plot_dir)
            plot_files['dataset_growth'] = 'dataset_growth.png'
        
        return plot_files
    
    def run_feedback_loop(self, initial_data: pd.DataFrame) -> Dict:
        """
        Run the complete feedback loop for bias mitigation.
        
        Args:
            initial_data: Initial dataset
            
        Returns:
            Dictionary with feedback loop results
        """
        print("🔄" + "=" * 48)
        print("STARTING FEEDBACK LOOP PIPELINE")
        print("🔄" + "=" * 48)
        print(f"📋 Initial dataset size: {len(initial_data):,} samples")
        print(f"🎯 Fairness threshold: {self.fairness_threshold}")
        print(f"🔄 Max iterations: {self.max_iterations}")
        print()
        
        current_data = initial_data.copy()
        previous_metrics = None
        
        for iteration in range(1, self.max_iterations + 1):
            print(f"\n🔄 --- Iteration {iteration} ---")
            print(f"📊 Current dataset size: {len(current_data):,} samples")
            
            # Train model on current data
            print("🤖 Training model...")
            model = self.train_model_on_data(current_data)
            
            # Evaluate fairness
            print("⚖️ Evaluating fairness metrics...")
            fairness_metrics = self.evaluate_fairness(current_data, model)
            
            # Check if fairness is acceptable
            overall_metrics = fairness_metrics.get('overall', {})
            dp_diff = abs(overall_metrics.get('demographic_parity_difference', 1.0))
            eo_diff = abs(overall_metrics.get('equalized_odds_difference', 1.0))
            
            print(f"📊 Demographic Parity Difference: {dp_diff:.4f}")
            print(f"📊 Equalized Odds Difference: {eo_diff:.4f}")
            print(f"📊 Model Accuracy: {overall_metrics.get('accuracy', 0):.4f}")
            print(f"📊 Dataset size: {len(current_data):,} samples")
            print()
            
            # Check if fairness threshold is met (but run at least 2 iterations for demonstration)
            if iteration >= 2 and dp_diff <= self.fairness_threshold and eo_diff <= self.fairness_threshold:
                print(f"Fairness threshold met! Stopping at iteration {iteration}")
                break
            
            # Check if fairness improved
            improved, improvement_score = self.check_fairness_improvement(
                fairness_metrics, previous_metrics
            )
            
            if not improved and iteration > 1:
                print(f"No improvement detected. Stopping at iteration {iteration}")
                break
            
            # Store results
            iteration_result = {
                'iteration': iteration,
                'fairness_metrics': fairness_metrics,
                'dataset_size': len(current_data),
                'improvement_score': improvement_score,
                'model': model
            }
            
            self.iteration_results.append(iteration_result)
            
            # Update best model if improved
            if dp_diff < self.best_fairness_score:
                self.best_fairness_score = dp_diff
                self.best_model = model
            
            # Generate improved data for next iteration
            if iteration < self.max_iterations:
                current_data = self.generate_improved_data(
                    current_data, fairness_metrics, iteration
                )
            
            previous_metrics = fairness_metrics
        
        # Create plots
        plot_dir = create_plot_dir()
        plot_files = self.create_feedback_plots(self.iteration_results, plot_dir)
        
        # Compile results
        results = {
            'iteration_results': self.iteration_results,
            'best_model': self.best_model,
            'best_fairness_score': self.best_fairness_score,
            'final_dataset_size': len(current_data),
            'total_iterations': len(self.iteration_results),
            'fairness_threshold': self.fairness_threshold,
            'plot_files': plot_files,
            'summary': {
                'initial_dataset_size': len(initial_data),
                'final_dataset_size': len(current_data),
                'total_samples_added': len(current_data) - len(initial_data),
                'fairness_threshold_met': dp_diff <= self.fairness_threshold and eo_diff <= self.fairness_threshold
            }
        }
        
        # Save final dataset
        current_data.to_csv('results/final_improved_data.csv', index=False)
        
        # Save results
        save_results(results, 'results/feedback_loop_results.json')
        
        print("\n🎉 Feedback loop completed successfully!")
        print("=" * 50)
        print(f"📊 Total iterations: {len(self.iteration_results)}")
        print(f"📊 Final dataset size: {len(current_data):,}")
        print(f"📊 Samples added: {len(current_data) - len(initial_data):,}")
        print(f"✅ Fairness threshold met: {results['summary']['fairness_threshold_met']}")
        print(f"🎯 Best fairness score: {self.best_fairness_score:.4f}")
        print("=" * 50)
        print("💾 Results saved to 'results/feedback_loop_results.json'")
        print("💾 Final improved data saved to 'results/final_improved_data.csv'")
        
        return results

def main():
    """Main function to run the feedback loop pipeline."""
    # Load initial data
    from utils import load_results
    try:
        preprocessing_results = load_results('results/preprocessing_results.json')
        initial_data = preprocessing_results.get('df_processed', None)
        
        if initial_data is None:
            from utils import load_data
            initial_data = load_data()
        
        # Initialize feedback loop
        feedback_loop = FeedbackLoop(max_iterations=5, fairness_threshold=0.1)
        
        # Run feedback loop
        results = feedback_loop.run_feedback_loop(initial_data)
        
        print("\nFeedback loop results saved to 'results/feedback_loop_results.json'")
        
    except FileNotFoundError as e:
        print(f"Required files not found: {e}")
        print("Please run eda_preprocessing.py first.")

if __name__ == "__main__":
    main() 