"""
Synthetic Data Generator Module.
Uses SDV and GaussianCopula to generate de-biased synthetic data for bias mitigation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional, Any
from sdv.single_table import GaussianCopulaSynthesizer
import warnings
warnings.filterwarnings('ignore')

from utils import (
    load_results, save_results, create_plot_dir, save_plot,
    calculate_basic_stats, print_bias_summary
)

class SyntheticDataGenerator:
    """
    Synthetic data generator using SDV for bias mitigation.
    Generates de-biased synthetic data to improve fairness.
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize the synthetic data generator.
        
        Args:
            data_path: Path to original data
        """
        self.original_data = None
        self.synthetic_data = None
        self.synthesizer = None
        self.sensitive_features = ['gender', 'age', 'education']
        self.target_col = 'loan_status'
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path: str):
        """
        Load original data for synthetic generation.
        
        Args:
            data_path: Path to data file
        """
        print("Loading data for synthetic generation...")
        
        try:
            # Try to load from preprocessing results
            preprocessing_results = load_results(data_path)
            self.original_data = preprocessing_results.get('df_processed', None)
            if self.original_data is None:
                # Load from utils if preprocessing results not available
                from utils import load_data
                self.original_data = load_data()
        except FileNotFoundError:
            # Load from utils
            from utils import load_data
            self.original_data = load_data()
        
        print(f"Loaded data shape: {self.original_data.shape}")
        print(f"Columns: {list(self.original_data.columns)}")
    
    def analyze_original_bias(self) -> Dict:
        """
        Analyze bias in original data.
        
        Returns:
            Dictionary with bias analysis
        """
        print("Analyzing bias in original data...")
        
        bias_stats = calculate_basic_stats(
            self.original_data, 
            self.target_col, 
            self.sensitive_features
        )
        
        print_bias_summary(bias_stats)
        
        return bias_stats
    
    def create_fair_synthesizer(self, method: str = 'gaussian_copula', 
                               fairness_constraints: Dict = None) -> Any:
        """
        Create a fair synthetic data generator.
        
        Args:
            method: Synthesis method ('gaussian_copula' or 'ctgan')
            fairness_constraints: Dictionary with fairness constraints
            
        Returns:
            Trained synthesizer
        """
        print(f"Creating {method} synthesizer...")
        
        # Prepare data for synthesis
        synthesis_data = self.original_data.copy()
        
        # Handle categorical variables
        categorical_columns = synthesis_data.select_dtypes(include=['object']).columns
        for col in categorical_columns:
            synthesis_data[col] = synthesis_data[col].astype('category')
        
        if method == 'gaussian_copula':
            # Create metadata for SDV
            from sdv.metadata import SingleTableMetadata
            
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(data=synthesis_data)
            
            # Gaussian Copula
            self.synthesizer = GaussianCopulaSynthesizer(
                metadata=metadata,
                enforce_min_max_values=True,
                enforce_rounding=True
            )
        elif method == 'ctgan':
            # Create metadata for SDV
            from sdv.metadata import SingleTableMetadata
            from sdv.single_table import CTGANSynthesizer
            
            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(data=synthesis_data)
            
            # CTGAN
            self.synthesizer = CTGANSynthesizer(
                metadata=metadata,
                enforce_min_max_values=True,
                enforce_rounding=True
            )
        else:
            raise ValueError(f"Unknown synthesis method: {method}. Supported methods: 'gaussian_copula', 'ctgan'")
        
        # Fit the synthesizer
        print("Fitting synthesizer...")
        self.synthesizer.fit(synthesis_data)
        
        return self.synthesizer
    
    def generate_synthetic_data(self, num_samples: int = None, 
                               fairness_target: Dict = None) -> pd.DataFrame:
        """
        Generate synthetic data with fairness considerations.
        
        Args:
            num_samples: Number of synthetic samples to generate
            fairness_target: Target fairness metrics
            
        Returns:
            Generated synthetic data
        """
        print("Generating synthetic data...")
        
        if self.synthesizer is None:
            raise ValueError("Synthesizer must be created first")
        
        if num_samples is None:
            num_samples = len(self.original_data)
        
        # Generate synthetic data
        self.synthetic_data = self.synthesizer.sample(num_samples)
        
        # Apply balanced gender distribution
        self.synthetic_data = self.apply_balanced_gender_distribution(self.synthetic_data)
        
        # Apply fairness corrections if targets provided
        if fairness_target:
            self.synthetic_data = self.apply_fairness_corrections(
                self.synthetic_data, fairness_target
            )
        
        print(f"Generated synthetic data shape: {self.synthetic_data.shape}")
        
        return self.synthetic_data
    
    def apply_balanced_gender_distribution(self, synthetic_data: pd.DataFrame) -> pd.DataFrame:
        """
        Apply balanced gender distribution to synthetic data.
        
        Args:
            synthetic_data: Generated synthetic data
            
        Returns:
            Synthetic data with balanced gender distribution
        """
        print("Applying balanced gender distribution...")
        
        if 'gender' not in synthetic_data.columns:
            print("Warning: Gender column not found in synthetic data")
            return synthetic_data
        
        # Get current gender distribution
        gender_dist = synthetic_data['gender'].value_counts()
        total_samples = len(synthetic_data)
        
        print(f"Original gender distribution: {gender_dist.to_dict()}")
        
        # Calculate target distribution (realistic imbalance: 54% Male, 46% Female)
        target_male = int(total_samples * 0.54)  # 54% Male
        target_female = total_samples - target_male  # 46% Female
        
        # Get current counts
        current_male = gender_dist.get('Male', 0)
        current_female = gender_dist.get('Female', 0)
        
        print(f"Target: Male={target_male}, Female={target_female}")
        print(f"Current: Male={current_male}, Female={current_female}")
        
        # Create balanced dataset
        balanced_data = []
        
        # Add male samples
        male_samples = synthetic_data[synthetic_data['gender'] == 'Male']
        if len(male_samples) > target_male:
            # Sample target number of male samples
            male_samples = male_samples.sample(n=target_male, random_state=42)
        else:
            # Duplicate male samples to reach target
            while len(male_samples) < target_male:
                needed = min(target_male - len(male_samples), len(male_samples))
                additional = male_samples.sample(n=needed, random_state=42)
                male_samples = pd.concat([male_samples, additional])
            male_samples = male_samples.head(target_male)
        
        # Add female samples
        female_samples = synthetic_data[synthetic_data['gender'] == 'Female']
        if len(female_samples) > target_female:
            # Sample target number of female samples
            female_samples = female_samples.sample(n=target_female, random_state=42)
        else:
            # Duplicate female samples to reach target
            while len(female_samples) < target_female:
                needed = min(target_female - len(female_samples), len(female_samples))
                additional = female_samples.sample(n=needed, random_state=42)
                female_samples = pd.concat([female_samples, additional])
            female_samples = female_samples.head(target_female)
        
        # Combine balanced samples
        balanced_data = pd.concat([male_samples, female_samples], ignore_index=True)
        
        # Shuffle the data
        balanced_data = balanced_data.sample(frac=1, random_state=42).reset_index(drop=True)
        
        print(f"Balanced gender distribution: {balanced_data['gender'].value_counts().to_dict()}")
        print(f"✅ Gender balance applied: {balanced_data['gender'].value_counts(normalize=True).to_dict()}")
        
        return balanced_data
    
    def apply_fairness_corrections(self, synthetic_data: pd.DataFrame, 
                                  fairness_target: Dict) -> pd.DataFrame:
        """
        Apply fairness corrections to synthetic data.
        
        Args:
            synthetic_data: Generated synthetic data
            fairness_target: Target fairness metrics
            
        Returns:
            Corrected synthetic data
        """
        print("Applying fairness corrections...")
        
        corrected_data = synthetic_data.copy()
        
        # Apply corrections for each sensitive feature
        for feature in self.sensitive_features:
            if feature in fairness_target:
                target_rates = fairness_target[feature]
                
                # Get current approval rates by feature value
                current_rates = {}
                for value in corrected_data[feature].unique():
                    mask = corrected_data[feature] == value
                    current_rates[value] = (corrected_data[mask][self.target_col] == 'Approved').mean()
                
                # Adjust approval rates to match targets
                for value, target_rate in target_rates.items():
                    if value in current_rates:
                        current_rate = current_rates[value]
                        mask = corrected_data[feature] == value
                        
                        if target_rate > current_rate:
                            # Need to increase approval rate
                            # Find samples to change from Rejected to Approved
                            rejected_mask = mask & (corrected_data[self.target_col] == 'Rejected')
                            num_to_change = int((target_rate - current_rate) * mask.sum())
                            
                            if rejected_mask.sum() >= num_to_change:
                                # Randomly select samples to approve
                                indices_to_change = np.random.choice(
                                    rejected_mask[rejected_mask].index,
                                    min(num_to_change, rejected_mask.sum()),
                                    replace=False
                                )
                                corrected_data.loc[indices_to_change, self.target_col] = 'Approved'
                        
                        elif target_rate < current_rate:
                            # Need to decrease approval rate
                            # Find samples to change from Approved to Rejected
                            approved_mask = mask & (corrected_data[self.target_col] == 'Approved')
                            num_to_change = int((current_rate - target_rate) * mask.sum())
                            
                            if approved_mask.sum() >= num_to_change:
                                # Randomly select samples to reject
                                indices_to_change = np.random.choice(
                                    approved_mask[approved_mask].index,
                                    min(num_to_change, approved_mask.sum()),
                                    replace=False
                                )
                                corrected_data.loc[indices_to_change, self.target_col] = 'Rejected'
        
        return corrected_data
    
    def evaluate_synthetic_quality(self, synthetic_data: pd.DataFrame = None) -> Dict:
        """
        Evaluate the quality of synthetic data.
        
        Args:
            synthetic_data: Synthetic data to evaluate
            
        Returns:
            Dictionary with quality metrics
        """
        print("Evaluating synthetic data quality...")
        
        if synthetic_data is None:
            synthetic_data = self.synthetic_data
        
        if synthetic_data is None:
            raise ValueError("No synthetic data available for evaluation")
        
        # Basic quality metrics
        quality_metrics = {
            'shape': synthetic_data.shape,
            'missing_values': synthetic_data.isnull().sum().sum(),
            'data_types': synthetic_data.dtypes.to_dict()
        }
        
        # Statistical similarity
        for col in self.original_data.columns:
            if col in synthetic_data.columns:
                if self.original_data[col].dtype in ['int64', 'float64']:
                    # Numerical columns
                    original_mean = self.original_data[col].mean()
                    synthetic_mean = synthetic_data[col].mean()
                    original_std = self.original_data[col].std()
                    synthetic_std = synthetic_data[col].std()
                    
                    quality_metrics[f'{col}_mean_diff'] = abs(original_mean - synthetic_mean)
                    quality_metrics[f'{col}_std_diff'] = abs(original_std - synthetic_std)
                else:
                    # Categorical columns
                    original_dist = self.original_data[col].value_counts(normalize=True)
                    synthetic_dist = synthetic_data[col].value_counts(normalize=True)
                    
                    # Calculate distribution similarity
                    common_values = set(original_dist.index) & set(synthetic_dist.index)
                    if common_values:
                        dist_diff = sum(abs(original_dist.get(val, 0) - synthetic_dist.get(val, 0)) 
                                      for val in common_values)
                        quality_metrics[f'{col}_dist_diff'] = dist_diff
        
        # Fairness comparison
        original_bias = self.analyze_original_bias()
        synthetic_bias = calculate_basic_stats(
            synthetic_data, self.target_col, self.sensitive_features
        )
        
        quality_metrics['fairness_comparison'] = {
            'original': original_bias,
            'synthetic': synthetic_bias
        }
        
        return quality_metrics
    
    def create_synthetic_plots(self, synthetic_data: pd.DataFrame = None, 
                              plot_dir: str = "plots") -> Dict:
        """
        Create visualization plots for synthetic data.
        
        Args:
            synthetic_data: Synthetic data to plot
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        print("Creating synthetic data plots...")
        
        if synthetic_data is None:
            synthetic_data = self.synthetic_data
        
        if synthetic_data is None:
            raise ValueError("No synthetic data available for plotting")
        
        plot_files = {}
        
        # 1. Distribution comparison plots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        axes = axes.flatten()
        
        numerical_cols = ['age', 'income', 'loan_amount']
        for i, col in enumerate(numerical_cols):
            if col in self.original_data.columns and col in synthetic_data.columns:
                axes[i].hist(self.original_data[col], alpha=0.7, label='Original', bins=30)
                axes[i].hist(synthetic_data[col], alpha=0.7, label='Synthetic', bins=30)
                axes[i].set_title(f'{col} Distribution')
                axes[i].legend()
        
        # Categorical distributions
        categorical_cols = ['gender', 'education', 'credit_history']
        for i, col in enumerate(categorical_cols):
            if col in self.original_data.columns and col in synthetic_data.columns:
                original_counts = self.original_data[col].value_counts()
                synthetic_counts = synthetic_data[col].value_counts()
                
                x = np.arange(len(original_counts))
                width = 0.35
                
                axes[i+3].bar(x - width/2, original_counts.values, width, label='Original', alpha=0.7)
                axes[i+3].bar(x + width/2, synthetic_counts.values, width, label='Synthetic', alpha=0.7)
                axes[i+3].set_title(f'{col} Distribution')
                axes[i+3].set_xticks(x)
                axes[i+3].set_xticklabels(original_counts.index, rotation=45)
                axes[i+3].legend()
        
        plt.tight_layout()
        save_plot(fig, 'synthetic_distribution_comparison.png', plot_dir)
        plot_files['distribution_comparison'] = 'synthetic_distribution_comparison.png'
        
        # 2. Fairness comparison plot
        fig, axes = plt.subplots(1, len(self.sensitive_features), figsize=(15, 5))
        if len(self.sensitive_features) == 1:
            axes = [axes]
        
        for i, feature in enumerate(self.sensitive_features):
            if feature in self.original_data.columns and feature in synthetic_data.columns:
                # Original approval rates
                original_rates = self.original_data.groupby(feature)[self.target_col].apply(
                    lambda x: (x == 'Approved').mean()
                )
                
                # Synthetic approval rates
                synthetic_rates = synthetic_data.groupby(feature)[self.target_col].apply(
                    lambda x: (x == 'Approved').mean()
                )
                
                # Align indices to ensure same length
                all_values = set(original_rates.index) | set(synthetic_rates.index)
                original_rates = original_rates.reindex(all_values, fill_value=0)
                synthetic_rates = synthetic_rates.reindex(all_values, fill_value=0)
                
                x = np.arange(len(original_rates))
                width = 0.35
                
                axes[i].bar(x - width/2, original_rates.values, width, label='Original', alpha=0.7)
                axes[i].bar(x + width/2, synthetic_rates.values, width, label='Synthetic', alpha=0.7)
                axes[i].set_title(f'Approval Rates by {feature}')
                axes[i].set_ylabel('Approval Rate')
                axes[i].set_xticks(x)
                axes[i].set_xticklabels(original_rates.index, rotation=45)
                axes[i].legend()
        
        plt.tight_layout()
        save_plot(fig, 'synthetic_fairness_comparison.png', plot_dir)
        plot_files['fairness_comparison'] = 'synthetic_fairness_comparison.png'
        
        return plot_files
    
    def run_synthetic_generation_pipeline(self, method: str = 'gaussian_copula', 
                                        num_samples: int = None,
                                        fairness_target: Dict = None) -> Dict:
        """
        Run complete synthetic data generation pipeline.
        
        Args:
            method: Synthesis method
            num_samples: Number of samples to generate
            fairness_target: Target fairness metrics
            
        Returns:
            Dictionary with synthetic generation results
        """
        print("=" * 50)
        print("STARTING SYNTHETIC DATA GENERATION PIPELINE")
        print("=" * 50)
        
        # Load data if not already loaded
        if self.original_data is None:
            self.load_data('results/preprocessing_results.json')
        
        # Analyze original bias
        original_bias = self.analyze_original_bias()
        
        # Create synthesizer
        synthesizer = self.create_fair_synthesizer(method)
        
        # Generate synthetic data
        synthetic_data = self.generate_synthetic_data(num_samples, fairness_target)
        
        # Evaluate quality
        quality_metrics = self.evaluate_synthetic_quality(synthetic_data)
        
        # Create plots
        plot_dir = create_plot_dir()
        plot_files = self.create_synthetic_plots(synthetic_data, plot_dir)
        
        # Compile results
        results = {
            'original_bias': original_bias,
            'synthetic_data_shape': synthetic_data.shape,
            'quality_metrics': quality_metrics,
            'plot_files': plot_files,
            'synthesis_method': method,
            'fairness_target': fairness_target,
            'summary': {
                'original_samples': len(self.original_data),
                'synthetic_samples': len(synthetic_data),
                'sensitive_features': self.sensitive_features,
                'target_column': self.target_col
            }
        }
        
        # Save synthetic data
        synthetic_data.to_csv('results/synthetic_data.csv', index=False)
        
        # Save results
        save_results(results, 'results/synthetic_generation_results.json')
        
        print("\nSynthetic data generation completed successfully!")
        print(f"Generated {len(synthetic_data)} synthetic samples")
        print("Results saved to 'results/synthetic_generation_results.json'")
        print("Synthetic data saved to 'results/synthetic_data.csv'")
        
        return results

def main():
    """Main function to run the synthetic data generation pipeline."""
    # Initialize synthetic generator
    generator = SyntheticDataGenerator()
    
    # Define fairness targets (optional)
    fairness_target = {
        'gender': {'Male': 0.5, 'Female': 0.5},  # Equal approval rates
        'education': {'HS': 0.4, 'Bachelor': 0.5, 'Master': 0.6},  # Progressive rates
        'age': {0: 0.4, 1: 0.5, 2: 0.5, 3: 0.4}  # Age group rates
    }
    
    # Run synthetic generation pipeline
    results = generator.run_synthetic_generation_pipeline(
        method='gaussian_copula',
        num_samples=10000,
        fairness_target=fairness_target
    )
    
    print("\nSynthetic data generation results saved to 'results/synthetic_generation_results.json'")

if __name__ == "__main__":
    main() 