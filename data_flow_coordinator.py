"""
Data Flow Coordinator Module.
Ensures proper synchronization and data flow between all pipeline components.
"""

import pandas as pd
import numpy as np
import os
import json
from typing import Dict, List, Any, Optional
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from utils import load_results, save_results, load_data, save_plot, create_plot_dir
from eda_preprocessing import DataPreprocessor
from bias_detection import BiasDetector
from shap_explain import SHAPExplainer
from fairlearn_metrics import FairnessMetrics
from synthetic_generator import SyntheticDataGenerator
from faiss_clustering import FAISSClustering
from feedback_loop import FeedbackLoop
from llm_explainer import LLMExplainer

class DataFlowCoordinator:
    """
    Coordinates data flow between all pipeline components.
    Ensures proper synchronization and data consistency.
    """
    
    def __init__(self):
        """Initialize the data flow coordinator."""
        self.pipeline_state = {
            'preprocessing': {'completed': False, 'data': None},
            'bias_detection': {'completed': False, 'data': None},
            'shap_analysis': {'completed': False, 'data': None},
            'fairness_metrics': {'completed': False, 'data': None},
            'synthetic_generation': {'completed': False, 'data': None},
            'faiss_clustering': {'completed': False, 'data': None},
            'feedback_loop': {'completed': False, 'data': None},
            'llm_explanation': {'completed': False, 'data': None}
        }
        
        self.data_flow_log = []
        self.start_time = None
        
    def log_step(self, step_name: str, status: str, details: str = ""):
        """Log a pipeline step execution."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        log_entry = {
            'timestamp': timestamp,
            'step': step_name,
            'status': status,
            'details': details
        }
        self.data_flow_log.append(log_entry)
        print(f"[{timestamp}] {step_name}: {status} - {details}")
    
    def check_dependencies(self, step_name: str) -> bool:
        """Check if dependencies for a step are met."""
        dependencies = {
            'preprocessing': [],
            'bias_detection': ['preprocessing'],
            'shap_analysis': ['bias_detection'],
            'fairness_metrics': ['preprocessing'],
            'synthetic_generation': ['preprocessing'],
            'faiss_clustering': ['synthetic_generation'],
            'feedback_loop': ['synthetic_generation', 'faiss_clustering'],
            'llm_explanation': ['bias_detection', 'fairness_metrics']
        }
        
        required_steps = dependencies.get(step_name, [])
        for step in required_steps:
            if not self.pipeline_state[step]['completed']:
                self.log_step(step_name, 'FAILED', f"Missing dependency: {step}")
                return False
        return True
    
    def run_preprocessing(self) -> Dict:
        """Run data preprocessing step."""
        if not self.check_dependencies('preprocessing'):
            return None
        
        self.log_step('preprocessing', 'STARTED', 'Initializing data preprocessing')
        
        try:
            # Initialize preprocessor
            preprocessor = DataPreprocessor()
            
            # Run preprocessing pipeline
            results = preprocessor.preprocess_pipeline()
            
            # Store results
            self.pipeline_state['preprocessing']['data'] = results
            self.pipeline_state['preprocessing']['completed'] = True
            
            # Save results
            save_results(results, 'results/preprocessing_results.json')
            
            self.log_step('preprocessing', 'COMPLETED', 
                         f"Processed {results['X_train'].shape[0]} training samples")
            
            return results
            
        except Exception as e:
            self.log_step('preprocessing', 'FAILED', str(e))
            return None
    
    def run_bias_detection(self) -> Dict:
        """Run bias detection step."""
        if not self.check_dependencies('bias_detection'):
            return None
        
        self.log_step('bias_detection', 'STARTED', 'Initializing bias detection')
        
        try:
            # Load preprocessing results
            preprocessing_results = self.pipeline_state['preprocessing']['data']
            
            # Get sensitive feature indices in the encoded feature space
            sensitive_feature_indices = []
            for sensitive_feature in preprocessing_results['sensitive_cols']:
                if sensitive_feature in preprocessing_results['feature_names']:
                    sensitive_feature_indices.append(sensitive_feature)
                elif f"{sensitive_feature}_encoded" in preprocessing_results['feature_names']:
                    sensitive_feature_indices.append(f"{sensitive_feature}_encoded")
            
            # Initialize bias detector
            detector = BiasDetector(
                X_train=preprocessing_results['X_train'],
                X_test=preprocessing_results['X_test'],
                y_train=preprocessing_results['y_train'],
                y_test=preprocessing_results['y_test'],
                feature_names=preprocessing_results['feature_names'],
                sensitive_features=sensitive_feature_indices
            )
            
            # Run bias detection pipeline
            results = detector.run_bias_detection_pipeline()
            
            # Store results
            self.pipeline_state['bias_detection']['data'] = results
            self.pipeline_state['bias_detection']['completed'] = True
            
            # Save results
            save_results(results, 'results/bias_detection_results.json')
            
            self.log_step('bias_detection', 'COMPLETED', 
                         f"Baseline accuracy: {results['fairlearn_evaluation']['baseline']['accuracy']:.4f}")
            
            return results
            
        except Exception as e:
            self.log_step('bias_detection', 'FAILED', str(e))
            return None
    
    def run_shap_analysis(self) -> Dict:
        """Run SHAP analysis step."""
        if not self.check_dependencies('shap_analysis'):
            return None
        
        self.log_step('shap_analysis', 'STARTED', 'Initializing SHAP analysis')
        
        try:
            # Get preprocessing results from pipeline state
            preprocessing_data = self.pipeline_state['preprocessing']['data']
            
            # Initialize SHAP explainer
            explainer = SHAPExplainer(
                model_path='models/baseline_model.pkl',
                results_path='results/bias_detection_results.json'
            )
            
            # Set feature names and sensitive features from preprocessing results
            explainer.feature_names = preprocessing_data['feature_names']
            explainer.sensitive_features = preprocessing_data['sensitive_cols']
            
            # Run SHAP analysis
            results = explainer.run_shap_analysis_pipeline(
                X=preprocessing_data['X_test']
            )
            
            # Store results
            self.pipeline_state['shap_analysis']['data'] = results
            self.pipeline_state['shap_analysis']['completed'] = True
            
            # Save results
            save_results(results, 'results/shap_analysis_results.json')
            
            self.log_step('shap_analysis', 'COMPLETED', 
                         f"Generated {len(results.get('feature_importance', []))} feature importance scores")
            
            return results
            
        except Exception as e:
            self.log_step('shap_analysis', 'FAILED', str(e))
            return None
    
    def run_fairness_metrics(self) -> Dict:
        """Run fairness metrics step."""
        if not self.check_dependencies('fairness_metrics'):
            return None
        
        self.log_step('fairness_metrics', 'STARTED', 'Initializing fairness analysis')
        
        try:
            # Get preprocessing results from pipeline state
            preprocessing_data = self.pipeline_state['preprocessing']['data']
            
            # Initialize fairness analyzer
            fairness_analyzer = FairnessMetrics(
                model_path='models/baseline_model.pkl',
                results_path='results/preprocessing_results.json'
            )
            
            # Set data from preprocessing results
            fairness_analyzer.X_train = preprocessing_data['X_train']
            fairness_analyzer.X_test = preprocessing_data['X_test']
            fairness_analyzer.y_train = preprocessing_data['y_train']
            fairness_analyzer.y_test = preprocessing_data['y_test']
            fairness_analyzer.feature_names = preprocessing_data['feature_names']
            fairness_analyzer.sensitive_features = preprocessing_data['sensitive_cols']
            
            # Run fairness analysis
            results = fairness_analyzer.run_fairness_analysis_pipeline()
            
            # Store results
            self.pipeline_state['fairness_metrics']['data'] = results
            self.pipeline_state['fairness_metrics']['completed'] = True
            
            # Save results
            save_results(results, 'results/fairness_analysis_results.json')
            
            self.log_step('fairness_metrics', 'COMPLETED', 
                         f"Analyzed fairness for {len(results.get('fairness_metrics', {}))} sensitive features")
            
            return results
            
        except Exception as e:
            self.log_step('fairness_metrics', 'FAILED', str(e))
            return None
    
    def run_synthetic_generation(self) -> Dict:
        """Run synthetic data generation step."""
        if not self.check_dependencies('synthetic_generation'):
            return None
        
        self.log_step('synthetic_generation', 'STARTED', 'Initializing synthetic data generation')
        
        try:
            # Get preprocessing results from pipeline state
            preprocessing_data = self.pipeline_state['preprocessing']['data']
            
            # Create original data for synthetic generation
            original_data = preprocessing_data['X_train'].copy()
            original_data['target'] = preprocessing_data['y_train']
            
            # Initialize synthetic generator with original data
            generator = SyntheticDataGenerator()
            generator.original_data = original_data
            
            # Run synthetic generation pipeline
            results = generator.run_synthetic_generation_pipeline(
                method='gaussian_copula',  # Use gaussian_copula as CTGAN is not available
                num_samples=10000,
                fairness_target={
                    'gender': {'Male': 0.5, 'Female': 0.5},
                    'education': {'HS': 0.4, 'Bachelor': 0.5, 'Master': 0.6}
                }
            )
            
            # Store results
            self.pipeline_state['synthetic_generation']['data'] = results
            self.pipeline_state['synthetic_generation']['completed'] = True
            
            # Save results
            save_results(results, 'results/synthetic_generation_results.json')
            
            self.log_step('synthetic_generation', 'COMPLETED', 
                         f"Generated {results['synthetic_data_shape'][0]} synthetic samples")
            
            return results
            
        except Exception as e:
            self.log_step('synthetic_generation', 'FAILED', str(e))
            return None
    
    def run_faiss_clustering(self) -> Dict:
        """Run FAISS clustering step."""
        if not self.check_dependencies('faiss_clustering'):
            return None
        
        self.log_step('faiss_clustering', 'STARTED', 'Initializing FAISS clustering')
        
        try:
            # Get synthetic data for clustering
            synthetic_data = pd.read_csv('results/synthetic_data.csv')
            
            # Initialize FAISS clustering
            clustering = FAISSClustering()
            clustering.data = synthetic_data
            
            # Run clustering pipeline
            results = clustering.run_clustering_pipeline(
                index_type='l2',
                num_samples_per_group=25
            )
            
            # Store results
            self.pipeline_state['faiss_clustering']['data'] = results
            self.pipeline_state['faiss_clustering']['completed'] = True
            
            # Save results
            save_results(results, 'results/faiss_clustering_results.json')
            
            self.log_step('faiss_clustering', 'COMPLETED', 
                         f"Generated {results['interpolated_data_shape'][0]} interpolated samples")
            
            return results
            
        except Exception as e:
            self.log_step('faiss_clustering', 'FAILED', str(e))
            return None
    
    def run_feedback_loop(self) -> Dict:
        """Run feedback loop step."""
        if not self.check_dependencies('feedback_loop'):
            return None
        
        self.log_step('feedback_loop', 'STARTED', 'Initializing feedback loop')
        
        try:
            # Load synthetic data
            synthetic_data = pd.read_csv('results/synthetic_data.csv')
            
            # Initialize feedback loop
            feedback_loop = FeedbackLoop(max_iterations=3, fairness_threshold=0.15)
            
            # Run feedback loop
            results = feedback_loop.run_feedback_loop(synthetic_data)
            
            # Store results
            self.pipeline_state['feedback_loop']['data'] = results
            self.pipeline_state['feedback_loop']['completed'] = True
            
            # Save results
            save_results(results, 'results/feedback_loop_results.json')
            
            self.log_step('feedback_loop', 'COMPLETED', 
                         f"Final dataset size: {results['final_dataset_size']}")
            
            return results
            
        except Exception as e:
            self.log_step('feedback_loop', 'FAILED', str(e))
            return None
    
    def run_llm_explanation(self) -> Dict:
        """Run LLM explanation step."""
        if not self.check_dependencies('llm_explanation'):
            return None
        
        self.log_step('llm_explanation', 'STARTED', 'Initializing LLM explanation')
        
        try:
            # Initialize LLM explainer
            explainer = LLMExplainer()
            
            # Run LLM explanation pipeline
            results = explainer.run_llm_explanation_pipeline()
            
            # Store results
            self.pipeline_state['llm_explanation']['data'] = results
            self.pipeline_state['llm_explanation']['completed'] = True
            
            # Save results
            save_results(results, 'results/llm_explanation_results.json')
            
            self.log_step('llm_explanation', 'COMPLETED', 
                         f"Generated explanations: {results['summary']['explanation_generated']}")
            
            return results
            
        except Exception as e:
            self.log_step('llm_explanation', 'FAILED', str(e))
            return None
    
    def run_complete_pipeline(self) -> Dict:
        """Run the complete pipeline with proper data flow coordination."""
        self.start_time = datetime.now()
        
        print("=" * 80)
        print("🚀 STARTING BIAS MITIGATION PIPELINE WITH DATA FLOW COORDINATION")
        print("=" * 80)
        
        # Create necessary directories
        os.makedirs('results', exist_ok=True)
        os.makedirs('models', exist_ok=True)
        os.makedirs('plots', exist_ok=True)
        
        # Run pipeline steps in order
        steps = [
            ('preprocessing', self.run_preprocessing),
            ('bias_detection', self.run_bias_detection),
            ('shap_analysis', self.run_shap_analysis),
            ('fairness_metrics', self.run_fairness_metrics),
            ('synthetic_generation', self.run_synthetic_generation),
            ('faiss_clustering', self.run_faiss_clustering),
            ('feedback_loop', self.run_feedback_loop),
            ('llm_explanation', self.run_llm_explanation)
        ]
        
        pipeline_results = {}
        
        for step_name, step_function in steps:
            print(f"\n{'='*60}")
            print(f"STEP: {step_name.upper()}")
            print(f"{'='*60}")
            
            result = step_function()
            if result is not None:
                pipeline_results[step_name] = result
                print(f"✅ {step_name} completed successfully")
            else:
                print(f"❌ {step_name} failed")
                break
        
        # Generate pipeline summary
        self.generate_pipeline_summary(pipeline_results)
        
        return pipeline_results
    
    def generate_pipeline_summary(self, results: Dict):
        """Generate a comprehensive pipeline summary."""
        end_time = datetime.now()
        duration = end_time - self.start_time
        
        summary = {
            'pipeline_execution': {
                'start_time': self.start_time.strftime("%Y-%m-%d %H:%M:%S"),
                'end_time': end_time.strftime("%Y-%m-%d %H:%M:%S"),
                'duration_seconds': duration.total_seconds(),
                'total_steps': len(self.pipeline_state),
                'completed_steps': sum(1 for step in self.pipeline_state.values() if step['completed']),
                'success_rate': sum(1 for step in self.pipeline_state.values() if step['completed']) / len(self.pipeline_state)
            },
            'step_details': {},
            'data_flow_log': self.data_flow_log
        }
        
        # Add step details
        for step_name, step_state in self.pipeline_state.items():
            summary['step_details'][step_name] = {
                'completed': step_state['completed'],
                'has_data': step_state['data'] is not None
            }
        
        # Save summary
        with open('results/pipeline_summary.json', 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        
        # Print summary
        print("\n" + "=" * 80)
        print("📊 PIPELINE EXECUTION SUMMARY")
        print("=" * 80)
        print(f"Duration: {duration}")
        print(f"Steps completed: {summary['pipeline_execution']['completed_steps']}/{summary['pipeline_execution']['total_steps']}")
        print(f"Success rate: {summary['pipeline_execution']['success_rate']:.2%}")
        
        print("\nStep Status:")
        for step_name, step_state in self.pipeline_state.items():
            status = "✅ COMPLETED" if step_state['completed'] else "❌ FAILED"
            print(f"  {step_name}: {status}")
        
        print(f"\n📄 Summary saved to: results/pipeline_summary.json")
        print("🎯 Pipeline execution completed!")

def main():
    """Main function to run the coordinated pipeline."""
    coordinator = DataFlowCoordinator()
    results = coordinator.run_complete_pipeline()
    
    if results:
        print("\n🎉 Pipeline completed successfully!")
        print("To view results, run: streamlit run streamlit_dashboard.py")
    else:
        print("\n⚠️ Pipeline completed with errors. Check the logs above.")

if __name__ == "__main__":
    main() 