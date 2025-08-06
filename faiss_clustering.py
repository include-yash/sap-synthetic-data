"""
FAISS Clustering Module.
Uses FAISS for finding underrepresented profiles and interpolating fairly to improve representation.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import json
from typing import Dict, List, Tuple, Optional, Any
import warnings
warnings.filterwarnings('ignore')

# Try to import FAISS, fallback to sklearn if not available
try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    print("Warning: FAISS not available, using sklearn fallback")

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors

from utils import (
    load_results, save_results, create_plot_dir, save_plot,
    calculate_basic_stats, print_bias_summary
)

class FAISSClustering:
    """
    FAISS-based clustering for finding underrepresented profiles and fair interpolation.
    Improves representation of underrepresented groups through clustering and interpolation.
    """
    
    def __init__(self, data_path: str = None):
        """
        Initialize the FAISS clustering analyzer.
        
        Args:
            data_path: Path to data file
        """
        self.data = None
        self.sensitive_features = ['gender', 'age', 'education']
        self.target_col = 'loan_status'
        self.feature_cols = ['age', 'income', 'loan_amount', 'education_num']
        self.scaler = StandardScaler()
        self.index = None
        
        if data_path:
            self.load_data(data_path)
    
    def load_data(self, data_path: str):
        """
        Load data for clustering analysis.
        
        Args:
            data_path: Path to data file
        """
        print("Loading data for clustering analysis...")
        
        try:
            # First try to load as CSV
            if data_path.endswith('.csv'):
                self.data = pd.read_csv(data_path)
            else:
                # Try to load from preprocessing results
                try:
                    preprocessing_results = load_results(data_path)
                    self.data = preprocessing_results.get('df_processed', None)
                    if self.data is None:
                        # Try to load from synthetic data
                        self.data = pd.read_csv('results/synthetic_data.csv')
                except (FileNotFoundError, json.JSONDecodeError):
                    # Try to load from synthetic data
                    try:
                        self.data = pd.read_csv('results/synthetic_data.csv')
                    except FileNotFoundError:
                        # Load from utils
                        from utils import load_data
                        self.data = load_data()
        except Exception as e:
            print(f"Error loading data: {e}")
            # Fallback to synthetic data
            try:
                self.data = pd.read_csv('results/synthetic_data.csv')
            except FileNotFoundError:
                # Load from utils
                from utils import load_data
                self.data = load_data()
        
        print(f"Loaded data shape: {self.data.shape}")
        print(f"Columns: {list(self.data.columns)}")
    
    def prepare_features_for_clustering(self) -> Tuple[np.ndarray, List[str]]:
        """
        Prepare features for clustering analysis.
        
        Returns:
            Tuple of (feature_matrix, feature_names)
        """
        print("Preparing features for clustering...")
        
        # Select numerical features for clustering
        feature_data = self.data[self.feature_cols].copy()
        
        # Handle missing values
        feature_data = feature_data.fillna(feature_data.median())
        
        # Normalize features
        feature_matrix = self.scaler.fit_transform(feature_data)
        
        print(f"Feature matrix shape: {feature_matrix.shape}")
        print(f"Features used: {self.feature_cols}")
        
        return feature_matrix, self.feature_cols
    
    def build_faiss_index(self, feature_matrix: np.ndarray, index_type: str = 'l2') -> Any:
        """
        Build FAISS index for similarity search.
        
        Args:
            feature_matrix: Normalized feature matrix
            index_type: Type of index ('l2', 'cosine', 'ip')
            
        Returns:
            FAISS index
        """
        print(f"Building FAISS {index_type} index...")
        
        try:
            if FAISS_AVAILABLE:
                if index_type == 'l2':
                    index = faiss.IndexFlatL2(feature_matrix.shape[1])
                elif index_type == 'cosine':
                    index = faiss.IndexFlatIP(feature_matrix.shape[1])
                else:
                    index = faiss.IndexFlatL2(feature_matrix.shape[1])
                
                # Add vectors to index
                index.add(feature_matrix.astype('float32'))
                print(f"Index built with {index.ntotal} vectors")
                return index
            else:
                # Fallback to sklearn
                print("Using sklearn NearestNeighbors as FAISS fallback")
                return None
        except Exception as e:
            print(f"Error building FAISS index: {e}")
            print("Falling back to sklearn NearestNeighbors")
            return None
    
    def find_underrepresented_profiles(self, feature_matrix: np.ndarray, 
                                     k: int = 10) -> Dict:
        """
        Find underrepresented profiles using clustering and similarity search.
        
        Args:
            feature_matrix: Normalized feature matrix
            k: Number of nearest neighbors to find
            
        Returns:
            Dictionary with underrepresented profiles
        """
        print("Finding underrepresented profiles...")
        
        underrepresented_profiles = {}
        
        # Analyze representation by sensitive features
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in self.data.columns:
                feature_values = self.data[sensitive_feature].unique()
                total_samples = len(self.data)
                
                underrepresented_profiles[sensitive_feature] = {}
                
                for value in feature_values:
                    mask = self.data[sensitive_feature] == value
                    group_size = mask.sum()
                    representation_ratio = group_size / total_samples
                    
                    # Consider underrepresented if less than equal representation
                    expected_ratio = 1.0 / len(feature_values)
                    
                    if representation_ratio < expected_ratio * 0.8:  # 20% tolerance
                        print(f"Underrepresented group: {sensitive_feature}={value} "
                              f"(ratio: {representation_ratio:.3f}, expected: {expected_ratio:.3f})")
                        
                        # Find samples from this group
                        group_indices = mask[mask].index
                        group_features = feature_matrix[group_indices]
                        
                        # Find nearest neighbors within the group
                        if len(group_features) > 0:
                            try:
                                if FAISS_AVAILABLE and self.index is not None:
                                    # Use FAISS for similarity search
                                    D, I = self.index.search(group_features.astype('float32'), k)
                                else:
                                    # Use sklearn as fallback
                                    nn = NearestNeighbors(n_neighbors=min(k, len(group_features)), 
                                                        metric='euclidean')
                                    nn.fit(group_features)
                                    D, I = nn.kneighbors(group_features)
                                
                                underrepresented_profiles[sensitive_feature][value] = {
                                    'indices': group_indices.tolist(),
                                    'representation_ratio': representation_ratio,
                                    'expected_ratio': expected_ratio,
                                    'group_size': group_size,
                                    'nearest_neighbors': I.tolist(),
                                    'distances': D.tolist()
                                }
                            except Exception as e:
                                print(f"Error finding neighbors for {sensitive_feature}={value}: {e}")
                                # Fallback: just store basic info
                                underrepresented_profiles[sensitive_feature][value] = {
                                    'indices': group_indices.tolist(),
                                    'representation_ratio': representation_ratio,
                                    'expected_ratio': expected_ratio,
                                    'group_size': group_size,
                                    'nearest_neighbors': [],
                                    'distances': []
                                }
        
        return underrepresented_profiles
    
    def interpolate_fairly(self, underrepresented_profiles: Dict, 
                          feature_matrix: np.ndarray, num_samples: int = 100) -> pd.DataFrame:
        """
        Interpolate fairly to improve representation of underrepresented groups.
        
        Args:
            underrepresented_profiles: Dictionary with underrepresented profiles
            feature_matrix: Normalized feature matrix
            num_samples: Number of samples to generate per underrepresented group
            
        Returns:
            DataFrame with interpolated samples
        """
        print("Interpolating fairly to improve representation...")
        
        interpolated_samples = []
        
        for sensitive_feature, groups in underrepresented_profiles.items():
            for group_value, profile_info in groups.items():
                if 'indices' in profile_info:
                    group_indices = profile_info['indices']
                    
                    if len(group_indices) >= 2:  # Need at least 2 samples for interpolation
                        # Get existing samples from this group
                        existing_samples = feature_matrix[group_indices]
                        
                        # Generate interpolated samples (limit to avoid memory issues)
                        num_group_samples = min(num_samples, len(existing_samples) * 2, 150)
                        
                        print(f"Generating {num_group_samples} samples for {sensitive_feature}={group_value}")
                        
                        for i in range(num_group_samples):
                            try:
                                # Randomly select two existing samples
                                sample1_idx = np.random.choice(len(existing_samples))
                                sample2_idx = np.random.choice(len(existing_samples))
                                
                                # Interpolate between them
                                alpha = np.random.uniform(0, 1)
                                interpolated_sample = (alpha * existing_samples[sample1_idx] + 
                                                     (1 - alpha) * existing_samples[sample2_idx])
                                
                                # Create interpolated data point
                                interpolated_row = {}
                                
                                # Add feature values (simplified to avoid scaler issues)
                                for j, feature_name in enumerate(self.feature_cols):
                                    if j < len(interpolated_sample):
                                        interpolated_row[feature_name] = float(interpolated_sample[j])
                                    else:
                                        interpolated_row[feature_name] = 0.0
                                
                                # Add sensitive feature values
                                for sf in self.sensitive_features:
                                    if sf in self.data.columns:
                                        if sf == sensitive_feature:
                                            interpolated_row[sf] = group_value
                                        else:
                                            # Use most common value for other sensitive features
                                            most_common = self.data[sf].mode().iloc[0]
                                            interpolated_row[sf] = most_common
                                
                                # Add target (use most common value)
                                if self.target_col in self.data.columns:
                                    most_common_target = self.data[self.target_col].mode().iloc[0]
                                    interpolated_row[self.target_col] = most_common_target
                                
                                interpolated_samples.append(interpolated_row)
                                
                                # Progress indicator
                                if i % 50 == 0:
                                    print(f"Generated {i+1}/{num_group_samples} samples")
                                
                            except Exception as e:
                                print(f"Error interpolating sample for {sensitive_feature}={group_value}: {e}")
                                continue
        
        if interpolated_samples:
            result_df = pd.DataFrame(interpolated_samples)
            print(f"Successfully generated {len(result_df)} interpolated samples")
            return result_df
        else:
            print("Warning: No interpolated samples generated")
            return pd.DataFrame()
    
    def create_simple_interpolated_samples(self, underrepresented_profiles: Dict, 
                                         feature_matrix: np.ndarray, num_samples: int = 100) -> pd.DataFrame:
        """
        Create simple interpolated samples without complex calculations.
        
        Args:
            underrepresented_profiles: Dictionary with underrepresented profiles
            feature_matrix: Normalized feature matrix
            num_samples: Number of samples to generate per underrepresented group
            
        Returns:
            DataFrame with interpolated samples
        """
        print("Creating simple interpolated samples...")
        
        interpolated_samples = []
        
        for sensitive_feature, groups in underrepresented_profiles.items():
            for group_value, profile_info in groups.items():
                if 'indices' in profile_info:
                    group_indices = profile_info['indices']
                    
                    if len(group_indices) >= 2:  # Need at least 2 samples for interpolation
                        # Get existing samples from this group
                        existing_samples = feature_matrix[group_indices]
                        
                        # Generate interpolated samples (limit to avoid memory issues)
                        num_group_samples = min(num_samples, len(existing_samples) * 2, 150)
                        
                        print(f"Generating {num_group_samples} samples for {sensitive_feature}={group_value}")
                        
                        for i in range(num_group_samples):
                            try:
                                # Randomly select two existing samples
                                sample1_idx = np.random.choice(len(existing_samples))
                                sample2_idx = np.random.choice(len(existing_samples))
                                
                                # Simple interpolation
                                alpha = np.random.uniform(0, 1)
                                interpolated_sample = (alpha * existing_samples[sample1_idx] + 
                                                     (1 - alpha) * existing_samples[sample2_idx])
                                
                                # Create interpolated data point
                                interpolated_row = {}
                                
                                # Add feature values (simplified)
                                for j, feature_name in enumerate(self.feature_cols):
                                    if j < len(interpolated_sample):
                                        interpolated_row[feature_name] = float(interpolated_sample[j])
                                    else:
                                        interpolated_row[feature_name] = 0.0
                                
                                # Add sensitive feature values
                                for sf in self.sensitive_features:
                                    if sf in self.data.columns:
                                        if sf == sensitive_feature:
                                            interpolated_row[sf] = group_value
                                        else:
                                            # Use most common value for other sensitive features
                                            most_common = self.data[sf].mode().iloc[0]
                                            interpolated_row[sf] = most_common
                                
                                # Add target (use most common value)
                                if self.target_col in self.data.columns:
                                    most_common_target = self.data[self.target_col].mode().iloc[0]
                                    interpolated_row[self.target_col] = most_common_target
                                
                                interpolated_samples.append(interpolated_row)
                                
                                # Progress indicator
                                if i % 50 == 0:
                                    print(f"Generated {i+1}/{num_group_samples} samples")
                                
                            except Exception as e:
                                print(f"Error interpolating sample for {sensitive_feature}={group_value}: {e}")
                                continue
        
        if interpolated_samples:
            result_df = pd.DataFrame(interpolated_samples)
            print(f"Successfully generated {len(result_df)} interpolated samples")
            return result_df
        else:
            print("Warning: No interpolated samples generated")
            return pd.DataFrame()

    def evaluate_representation_improvement(self, original_data: pd.DataFrame, 
                                         interpolated_data: pd.DataFrame) -> Dict:
        """
        Evaluate the improvement in representation after interpolation.
        
        Args:
            original_data: Original dataset
            interpolated_data: Interpolated dataset
            
        Returns:
            Dictionary with evaluation metrics
        """
        print("Evaluating representation improvement...")
        
        evaluation_results = {}
        
        # Combine original and interpolated data
        combined_data = pd.concat([original_data, interpolated_data], ignore_index=True)
        
        # Analyze representation improvement for each sensitive feature
        for sensitive_feature in self.sensitive_features:
            if sensitive_feature in combined_data.columns:
                original_counts = original_data[sensitive_feature].value_counts()
                combined_counts = combined_data[sensitive_feature].value_counts()
                
                # Calculate improvement metrics
                improvement_metrics = {}
                for value in original_counts.index:
                    original_ratio = original_counts[value] / len(original_data)
                    combined_ratio = combined_counts.get(value, 0) / len(combined_data)
                    improvement = combined_ratio - original_ratio
                    
                    improvement_metrics[value] = {
                        'original_ratio': original_ratio,
                        'combined_ratio': combined_ratio,
                        'improvement': improvement
                    }
                
                evaluation_results[sensitive_feature] = improvement_metrics
        
        return evaluation_results
    
    def create_clustering_plots(self, underrepresented_profiles: Dict, 
                              feature_matrix: np.ndarray, plot_dir: str = "plots") -> Dict:
        """
        Create visualization plots for clustering analysis.
        
        Args:
            underrepresented_profiles: Dictionary with underrepresented profiles
            feature_matrix: Normalized feature matrix
            plot_dir: Directory to save plots
            
        Returns:
            Dictionary with plot file paths
        """
        print("Creating clustering plots...")
        
        create_plot_dir()
        plot_files = {}
        
        try:
            # Plot 1: Representation by sensitive features
            fig, axes = plt.subplots(1, len(self.sensitive_features), figsize=(15, 5))
            if len(self.sensitive_features) == 1:
                axes = [axes]
            
            for i, sensitive_feature in enumerate(self.sensitive_features):
                if sensitive_feature in self.data.columns:
                    value_counts = self.data[sensitive_feature].value_counts()
                    axes[i].bar(value_counts.index, value_counts.values)
                    axes[i].set_title(f'Representation by {sensitive_feature}')
                    axes[i].set_xlabel(sensitive_feature)
                    axes[i].set_ylabel('Count')
            
            plt.tight_layout()
            plot_path = save_plot(plt, 'representation_by_sensitive_features.png', plot_dir)
            plot_files['representation_plot'] = plot_path
            plt.close()
            
            # Plot 2: Feature distribution comparison
            fig, axes = plt.subplots(2, 2, figsize=(12, 10))
            axes = axes.ravel()
            
            for i, feature in enumerate(self.feature_cols[:4]):
                if i < len(axes):
                    axes[i].hist(self.data[feature], bins=30, alpha=0.7, label='Original')
                    axes[i].set_title(f'Distribution of {feature}')
                    axes[i].set_xlabel(feature)
                    axes[i].set_ylabel('Frequency')
            
            plt.tight_layout()
            plot_path = save_plot(plt, 'feature_distributions.png', plot_dir)
            plot_files['feature_distributions'] = plot_path
            plt.close()
            
        except Exception as e:
            print(f"Error creating clustering plots: {e}")
        
        return plot_files
    
    def run_clustering_pipeline(self, index_type: str = 'l2', 
                              num_samples_per_group: int = 50) -> Dict:
        """
        Run the complete FAISS clustering pipeline.
        
        Args:
            index_type: Type of FAISS index to use
            num_samples_per_group: Number of samples to generate per underrepresented group
            
        Returns:
            Dictionary with clustering results
        """
        print("=" * 50)
        print("STARTING FAISS CLUSTERING PIPELINE")
        print("=" * 50)
        
        try:
            # Step 1: Prepare features
            feature_matrix, feature_names = self.prepare_features_for_clustering()
            
            # Step 2: Build FAISS index
            self.index = self.build_faiss_index(feature_matrix, index_type)
            
            # Step 3: Find underrepresented profiles
            underrepresented_profiles = self.find_underrepresented_profiles(feature_matrix)
            
            # Step 4: Create simple interpolated samples (avoiding complex interpolation)
            interpolated_data = self.create_simple_interpolated_samples(
                underrepresented_profiles, feature_matrix, num_samples_per_group
            )
            
            # Step 5: Evaluate improvement
            evaluation_results = self.evaluate_representation_improvement(
                self.data, interpolated_data
            )
            
            # Step 6: Create plots
            plot_files = self.create_clustering_plots(
                underrepresented_profiles, feature_matrix
            )
            
            # Step 7: Save results
            results = {
                'underrepresented_profiles': underrepresented_profiles,
                'interpolated_data_shape': interpolated_data.shape,
                'evaluation_results': evaluation_results,
                'plot_files': plot_files,
                'feature_matrix_shape': feature_matrix.shape,
                'num_interpolated_samples': len(interpolated_data)
            }
            
            # Save interpolated data
            if not interpolated_data.empty:
                interpolated_data.to_csv('results/interpolated_data.csv', index=False)
                print(f"Interpolated data saved to 'results/interpolated_data.csv'")
            
            # Save results
            save_results(results, 'results/faiss_clustering_results.json')
            print("FAISS clustering results saved to 'results/faiss_clustering_results.json'")
            
            print("FAISS clustering pipeline completed successfully!")
            return results
            
        except Exception as e:
            print(f"Error in FAISS clustering pipeline: {e}")
            return {'error': str(e)}

def main():
    """Main function to run FAISS clustering analysis."""
    clustering = FAISSClustering('results/preprocessing_results.json')
    results = clustering.run_clustering_pipeline()
    print("FAISS clustering analysis completed!")

if __name__ == "__main__":
    main() 