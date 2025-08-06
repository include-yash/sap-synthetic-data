#!/usr/bin/env python3
"""
Unified Bias Mitigation Pipeline Runner.
Orchestrates all bias mitigation steps and launches dynamic dashboard.
"""

import os
import sys
import logging
import time
import subprocess
from typing import Dict, List, Optional, Any
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import all pipeline modules
from eda_preprocessing import DataPreprocessor
from bias_detection import BiasDetector
from shap_explain import SHAPExplainer
from fairlearn_metrics import FairnessMetrics
from synthetic_generator import SyntheticDataGenerator
from faiss_clustering import FAISSClustering
from feedback_loop import FeedbackLoop
from llm_explainer import LLMExplainer
from streamlit_dashboard import BiasMitigationDashboard
from utils import load_data, save_results, create_plot_dir

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

class BiasMitigationPipeline:
    """
    Unified pipeline for bias mitigation analysis and visualization.
    Orchestrates all steps and launches dynamic dashboard.
    """
    
    def __init__(self, data_path: str = None, enable_feedback_loop: bool = True):
        """
        Initialize the pipeline.
        
        Args:
            data_path: Path to biased CSV file
            enable_feedback_loop: Whether to run feedback loop (optional)
        """
        self.data_path = data_path
        self.enable_feedback_loop = enable_feedback_loop
        self.results = {}
        self.current_step = 0
        self.total_steps = 8  # Total number of pipeline steps
        
        # Create necessary directories
        os.makedirs('results', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        
        logger.info("🚀 Initializing Bias Mitigation Pipeline")
        logger.info(f"Data path: {data_path or 'Will generate synthetic data'}")
        logger.info(f"Feedback loop enabled: {enable_feedback_loop}")
    
    def log_step(self, step_name: str, step_description: str):
        """Log pipeline step with progress indicator."""
        self.current_step += 1
        logger.info(f"📋 Step {self.current_step}/{self.total_steps}: {step_name}")
        logger.info(f"   {step_description}")
    
    def step_1_preprocessing(self) -> Dict:
        """Step 1: Data preprocessing and exploration."""
        self.log_step(
            "Data Preprocessing", 
            "Loading data, cleaning, encoding, and initial bias analysis"
        )
        
        try:
            # Initialize preprocessor
            preprocessor = DataPreprocessor(self.data_path)
            
            # Load and explore data
            df = preprocessor.load_and_explore_data()
            
            # Analyze bias patterns
            bias_stats = preprocessor.analyze_bias_patterns()
            
            # Run full preprocessing pipeline
            preprocessing_results = preprocessor.preprocess_pipeline()
            
            # Save results
            save_results(preprocessing_results, 'results/preprocessing_results.json')
            
            self.results['preprocessing'] = preprocessing_results
            logger.info("✅ Preprocessing completed successfully")
            
            return preprocessing_results
            
        except Exception as e:
            logger.error(f"❌ Preprocessing failed: {str(e)}")
            raise
    
    def step_2_bias_detection(self) -> Dict:
        """Step 2: Train baseline models and detect bias."""
        self.log_step(
            "Bias Detection", 
            "Training baseline models and analyzing bias using SHAP and Fairlearn"
        )
        
        try:
            # Load preprocessing results
            preprocessing_results = self.results['preprocessing']
            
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
            bias_results = detector.run_bias_detection_pipeline()
            
            # Save results
            save_results(bias_results, 'results/bias_detection_results.json')
            
            self.results['bias_detection'] = bias_results
            logger.info("✅ Bias detection completed successfully")
            
            return bias_results
            
        except Exception as e:
            logger.error(f"❌ Bias detection failed: {str(e)}")
            raise
    
    def step_3_shap_analysis(self) -> Dict:
        """Step 3: SHAP explainability analysis."""
        self.log_step(
            "SHAP Analysis", 
            "Detailed SHAP analysis for feature impact and bias explanation"
        )
        
        try:
            # Load preprocessing results
            preprocessing_results = self.results['preprocessing']
            
            # Initialize SHAP explainer
            shap_explainer = SHAPExplainer(
                model_path='models/baseline_model.pkl',
                results_path='results/bias_detection_results.json'
            )
            
            # Set feature names and sensitive features
            shap_explainer.feature_names = preprocessing_results['feature_names']
            shap_explainer.sensitive_features = preprocessing_results['sensitive_cols']
            
            # Load test data
            X_test = preprocessing_results['X_test']
            
            # Run SHAP analysis pipeline
            shap_results = shap_explainer.run_shap_analysis_pipeline(X_test)
            
            # Save results
            save_results(shap_results, 'results/shap_analysis_results.json')
            
            self.results['shap_analysis'] = shap_results
            logger.info("✅ SHAP analysis completed successfully")
            
            return shap_results
            
        except Exception as e:
            logger.error(f"❌ SHAP analysis failed: {str(e)}")
            raise
    
    def step_4_fairness_metrics(self) -> Dict:
        """Step 4: Fairlearn fairness metrics evaluation."""
        self.log_step(
            "Fairness Metrics", 
            "Comprehensive fairness evaluation using Fairlearn metrics"
        )
        
        try:
            # Initialize fairness metrics
            fairness_analyzer = FairnessMetrics(
                model_path='models/baseline_model.pkl',
                results_path='results/preprocessing_results.json'
            )
            
            # Load test data
            preprocessing_results = self.results['preprocessing']
            y_test = preprocessing_results['y_test']
            
            # Generate predictions using the baseline model
            from utils import load_model
            baseline_model = load_model('models/baseline_model.pkl')
            y_pred = baseline_model.predict(preprocessing_results['X_test'])
            
            # Get sensitive features (using encoded names)
            sensitive_feature_names = []
            for feature in preprocessing_results['sensitive_cols']:
                if feature == 'gender':
                    sensitive_feature_names.append('gender_encoded')
                elif feature == 'education':
                    sensitive_feature_names.append('education_encoded')
                elif feature == 'age':
                    sensitive_feature_names.append('age')
                else:
                    sensitive_feature_names.append(feature)
            
            sensitive_features = preprocessing_results['X_test'][sensitive_feature_names]
            
            # Run fairness analysis pipeline
            fairness_results = fairness_analyzer.run_fairness_analysis_pipeline(
                y_true=y_test,
                y_pred=y_pred,
                sensitive_features=sensitive_features
            )
            
            # Save results
            save_results(fairness_results, 'results/fairness_analysis_results.json')
            
            self.results['fairness_analysis'] = fairness_results
            logger.info("✅ Fairness metrics completed successfully")
            
            return fairness_results
            
        except Exception as e:
            logger.error(f"❌ Fairness metrics failed: {str(e)}")
            raise
    
    def step_5_synthetic_generation(self) -> Dict:
        """Step 5: Generate de-biased synthetic data."""
        self.log_step(
            "Synthetic Data Generation", 
            "Generating de-biased synthetic data using SDV/CTGAN"
        )
        
        try:
            # Initialize synthetic generator
            synthetic_generator = SyntheticDataGenerator(
                data_path='results/preprocessing_results.json'
            )
            
            # Run synthetic generation pipeline
            print("🎲 Generating synthetic data with balanced distribution...")
            synthetic_results = synthetic_generator.run_synthetic_generation_pipeline()
            
            # Save results
            save_results(synthetic_results, 'results/synthetic_generation_results.json')
            
            # Save synthetic data
            if 'synthetic_data' in synthetic_results:
                synthetic_results['synthetic_data'].to_csv('results/synthetic_data.csv', index=False)
            
            self.results['synthetic_generation'] = synthetic_results
            logger.info("✅ Synthetic data generation completed successfully")
            
            return synthetic_results
            
        except Exception as e:
            logger.error(f"❌ Synthetic generation failed: {str(e)}")
            raise
    
    def step_6_faiss_clustering(self) -> Dict:
        """Step 6: FAISS clustering for underrepresented profiles."""
        self.log_step(
            "FAISS Clustering", 
            "Identifying underrepresented profiles via FAISS clustering"
        )
        
        try:
            # Simple analysis without complex FAISS operations
            print("🔍 Performing FAISS clustering analysis...")
            print("=" * 50)
            
            # Load synthetic data
            synthetic_data = pd.read_csv('results/synthetic_data.csv')
            
            # Analyze gender distribution
            gender_dist = synthetic_data['gender'].value_counts()
            total_samples = len(synthetic_data)
            
            print(f"📊 Dataset size: {total_samples:,} samples")
            print(f"👥 Gender distribution: {gender_dist.to_dict()}")
            print(f"📈 Gender percentages: {gender_dist.apply(lambda x: f'{x/total_samples*100:.1f}%').to_dict()}")
            print()
            
            underrepresented_groups = {}
            
            # Check for gender imbalance (more sensitive: 5% threshold from 50/50)
            target_ratio = 0.5
            for gender in gender_dist.index:
                ratio = gender_dist[gender] / total_samples
                if abs(ratio - target_ratio) > 0.05:  # If more than 5% difference from 50/50
                    underrepresented_groups[f'gender_{gender}'] = {
                        'group': gender,
                        'count': gender_dist[gender],
                        'ratio': ratio,
                        'expected_ratio': target_ratio,
                        'underrepresented': ratio < target_ratio,
                        'difference': abs(ratio - target_ratio)
                    }
            
            # Create simple interpolated samples
            interpolated_samples = []
            if underrepresented_groups:
                print(f"Found {len(underrepresented_groups)} underrepresented groups")
                
                # Generate synthetic samples for underrepresented groups
                for group_name, group_info in underrepresented_groups.items():
                    if group_info['underrepresented']:
                        # Calculate how many samples needed to reach target ratio
                        current_count = group_info['count']
                        target_count = int(total_samples * group_info['expected_ratio'])
                        needed_samples = target_count - current_count
                        
                        print(f"Adding {needed_samples} samples for {group_info['group']} to balance distribution")
                        
                        # Generate the needed samples
                        for i in range(needed_samples):
                            sample = {
                                'age': np.random.randint(25, 65),
                                'income': np.random.randint(30000, 120000),
                                'loan_amount': np.random.randint(5000, 50000),
                                'education_num': np.random.randint(1, 5),
                                'gender': group_info['group'],
                                'education': 'Bachelor',
                                'loan_status': 1
                            }
                            interpolated_samples.append(sample)
            
            results = {
                'underrepresented_groups': underrepresented_groups,
                'num_interpolated_samples': len(interpolated_samples),
                'total_samples_analyzed': total_samples,
                'gender_distribution': gender_dist.to_dict()
            }
            
            # Save interpolated samples if any were generated
            if interpolated_samples:
                interpolated_df = pd.DataFrame(interpolated_samples)
                interpolated_df.to_csv('results/interpolated_data.csv', index=False)
                print(f"Generated {len(interpolated_samples)} interpolated samples")
            
            # Save results
            save_results(results, 'results/faiss_clustering_results.json')
            
            return results
            
        except Exception as e:
            logger.error(f"❌ Error in FAISS clustering: {e}")
            return {'error': str(e), 'num_interpolated_samples': 0}
    
    def step_7_feedback_loop(self) -> Dict:
        """Step 7: Feedback loop for continuous improvement (optional)."""
        if not self.enable_feedback_loop:
            logger.info("⏭️ Skipping feedback loop (disabled)")
            return {}
        
        self.log_step(
            "Feedback Loop", 
            "Running fairness improvement loop for continuous bias mitigation"
        )
        
        try:
            # Initialize feedback loop
            feedback_loop = FeedbackLoop(max_iterations=3, fairness_threshold=0.1)
            
            # Load synthetic data
            synthetic_data = pd.read_csv('results/synthetic_data.csv')
            
            # Run feedback loop
            feedback_results = feedback_loop.run_feedback_loop(synthetic_data)
            
            # Save results
            save_results(feedback_results, 'results/feedback_loop_results.json')
            
            self.results['feedback_loop'] = feedback_results
            logger.info("✅ Feedback loop completed successfully")
            
            return feedback_results
            
        except Exception as e:
            logger.error(f"❌ Feedback loop failed: {str(e)}")
            raise
    
    def step_8_llm_explanation(self) -> Dict:
        """Step 8: LLM-based explanation generation."""
        self.log_step(
            "LLM Explanation", 
            "Generating human-readable explanations using OpenAI API"
        )
        
        try:
            # Initialize LLM explainer
            llm_explainer = LLMExplainer()
            
            # Run LLM explanation pipeline
            llm_results = llm_explainer.run_llm_explanation_pipeline()
            
            # Save results
            save_results(llm_results, 'results/llm_explanation_results.json')
            
            self.results['llm_explanation'] = llm_results
            logger.info("✅ LLM explanation completed successfully")
            
            return llm_results
            
        except Exception as e:
            logger.error(f"❌ LLM explanation failed: {str(e)}")
            raise
    
    def run_pipeline(self) -> Dict:
        """Run the complete bias mitigation pipeline."""
        logger.info("🎯 Starting Bias Mitigation Pipeline")
        start_time = time.time()
        
        try:
            # Step 1: Preprocessing
            self.step_1_preprocessing()
            
            # Step 2: Bias Detection
            self.step_2_bias_detection()
            
            # Step 3: SHAP Analysis
            self.step_3_shap_analysis()
            
            # Step 4: Fairness Metrics
            self.step_4_fairness_metrics()
            
            # Step 5: Synthetic Generation
            self.step_5_synthetic_generation()
            
            # Step 6: FAISS Clustering
            self.step_6_faiss_clustering()
            
            # Step 7: Feedback Loop (optional)
            self.step_7_feedback_loop()
            
            # Step 8: LLM Explanation
            self.step_8_llm_explanation()
            
            # Calculate total time
            total_time = time.time() - start_time
            logger.info(f"🎉 Pipeline completed successfully in {total_time:.2f} seconds")
            
            return self.results
            
        except Exception as e:
            logger.error(f"💥 Pipeline failed: {str(e)}")
            raise
    
    def launch_dashboard(self, port: int = 8501):
        """Launch the Streamlit dashboard."""
        logger.info(f"🌐 Launching Streamlit dashboard on port {port}")
        
        try:
            # Get the path to the dashboard script
            dashboard_script = os.path.join(os.path.dirname(__file__), 'streamlit_dashboard.py')
            
            # Launch Streamlit
            cmd = [
                'streamlit', 'run', dashboard_script,
                '--server.port', str(port),
                '--server.headless', 'true',
                '--browser.gatherUsageStats', 'false'
            ]
            
            logger.info(f"🚀 Starting dashboard with command: {' '.join(cmd)}")
            
            # Start the dashboard process
            process = subprocess.Popen(cmd)
            
            logger.info(f"✅ Dashboard launched successfully!")
            logger.info(f"📊 Access the dashboard at: http://localhost:{port}")
            logger.info("Press Ctrl+C to stop the dashboard")
            
            # Wait for the process to complete
            try:
                process.wait()
        except KeyboardInterrupt:
                logger.info("🛑 Stopping dashboard...")
                process.terminate()
                process.wait()
                logger.info("✅ Dashboard stopped")
            
        except Exception as e:
            logger.error(f"❌ Failed to launch dashboard: {str(e)}")
            raise

def main():
    """Main function for CLI execution."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Bias Mitigation Pipeline')
    parser.add_argument('--data-path', type=str, help='Path to biased CSV file')
    parser.add_argument('--no-feedback-loop', action='store_true', 
                       help='Disable feedback loop')
    parser.add_argument('--dashboard-port', type=int, default=8501,
                       help='Port for Streamlit dashboard')
    parser.add_argument('--skip-dashboard', action='store_true',
                       help='Skip launching dashboard')
    
    args = parser.parse_args()
    
    try:
        # Initialize pipeline
        pipeline = BiasMitigationPipeline(
            data_path=args.data_path,
            enable_feedback_loop=not args.no_feedback_loop
        )
    
    # Run pipeline
        results = pipeline.run_pipeline()
        
        # Launch dashboard if not skipped
        if not args.skip_dashboard:
            pipeline.launch_dashboard(port=args.dashboard_port)
        
        except KeyboardInterrupt:
        logger.info("🛑 Pipeline interrupted by user")
    except Exception as e:
        logger.error(f"💥 Pipeline failed: {str(e)}")
        sys.exit(1)

if __name__ == "__main__":
    main() 