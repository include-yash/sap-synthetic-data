"""
Example usage script for the bias mitigation pipeline.
Demonstrates how to use individual components and the complete pipeline.
"""

import pandas as pd
import numpy as np
from typing import Dict, Any
import warnings
warnings.filterwarnings('ignore')

def example_basic_usage():
    """Example of basic pipeline usage."""
    print("=" * 60)
    print("BASIC PIPELINE USAGE EXAMPLE")
    print("=" * 60)
    
    # 1. Load and explore data
    print("\n1. Loading and exploring data...")
    from utils import load_data, calculate_basic_stats, print_bias_summary
    
    data = load_data()
    print(f"Dataset shape: {data.shape}")
    print(f"Columns: {list(data.columns)}")
    
    # 2. Basic bias analysis
    print("\n2. Basic bias analysis...")
    bias_stats = calculate_basic_stats(data, 'loan_status', ['gender', 'age', 'education'])
    print_bias_summary(bias_stats)
    
    # 3. Preprocessing
    print("\n3. Data preprocessing...")
    from eda_preprocessing import DataPreprocessor
    
    preprocessor = DataPreprocessor()
    preprocessing_results = preprocessor.preprocess_pipeline()
    
    print(f"Preprocessed data shape: {preprocessing_results['X_train'].shape}")
    print(f"Feature names: {preprocessing_results['feature_names']}")
    
    return preprocessing_results

def example_bias_detection():
    """Example of bias detection usage."""
    print("\n" + "=" * 60)
    print("BIAS DETECTION EXAMPLE")
    print("=" * 60)
    
    # Load preprocessed data
    preprocessing_results = example_basic_usage()
    
    # Initialize bias detector
    from bias_detection import BiasDetector
    
    detector = BiasDetector(
        X_train=preprocessing_results['X_train'],
        X_test=preprocessing_results['X_test'],
        y_train=preprocessing_results['y_train'],
        y_test=preprocessing_results['y_test'],
        feature_names=preprocessing_results['feature_names'],
        sensitive_features=preprocessing_results['sensitive_cols']
    )
    
    # Run bias detection pipeline
    print("\nRunning bias detection pipeline...")
    bias_results = detector.run_bias_detection_pipeline()
    
    print("Bias detection completed!")
    print(f"Baseline model accuracy: {bias_results['fairlearn_evaluation']['baseline']['accuracy']:.4f}")
    
    return bias_results

def example_shap_analysis():
    """Example of SHAP analysis usage."""
    print("\n" + "=" * 60)
    print("SHAP ANALYSIS EXAMPLE")
    print("=" * 60)
    
    # Load data and run bias detection
    bias_results = example_bias_detection()
    
    # Initialize SHAP explainer
    from shap_explain import SHAPExplainer
    
    explainer = SHAPExplainer(
        model_path='models/baseline_model.pkl',
        results_path='results/bias_detection_results.json'
    )
    
    # Run SHAP analysis
    print("\nRunning SHAP analysis...")
    shap_results = explainer.run_shap_analysis_pipeline(
        bias_results['X_test'] if 'X_test' in bias_results else None
    )
    
    print("SHAP analysis completed!")
    if 'feature_importance' in shap_results:
        top_features = shap_results['feature_importance'][:5]
        print("Top 5 most important features:")
        for feature in top_features:
            print(f"  - {feature['feature']}: {feature['importance']:.4f}")
    
    return shap_results

def example_fairness_metrics():
    """Example of fairness metrics usage."""
    print("\n" + "=" * 60)
    print("FAIRNESS METRICS EXAMPLE")
    print("=" * 60)
    
    # Load data
    preprocessing_results = example_basic_usage()
    
    # Initialize fairness analyzer
    from fairlearn_metrics import FairnessMetrics
    
    fairness_analyzer = FairnessMetrics(
        model_path='models/baseline_model.pkl',
        results_path='results/preprocessing_results.json'
    )
    
    # Run fairness analysis
    print("\nRunning fairness analysis...")
    fairness_results = fairness_analyzer.run_fairness_analysis_pipeline()
    
    print("Fairness analysis completed!")
    if 'fairness_metrics' in fairness_results:
        for feature, metrics in fairness_results['fairness_metrics'].items():
            if feature != 'overall':
                print(f"{feature}: DP={metrics['demographic_parity_difference']:.4f}, "
                      f"EO={metrics['equalized_odds_difference']:.4f}")
    
    return fairness_results

def example_synthetic_generation():
    """Example of synthetic data generation usage."""
    print("\n" + "=" * 60)
    print("SYNTHETIC DATA GENERATION EXAMPLE")
    print("=" * 60)
    
    # Initialize synthetic generator
    from synthetic_generator import SyntheticDataGenerator
    
    generator = SyntheticDataGenerator()
    
    # Run synthetic generation pipeline
    print("\nRunning synthetic data generation...")
    synth_results = generator.run_synthetic_generation_pipeline(
        method='ctgan',
        num_samples=5000,  # Smaller for example
        fairness_target={
            'gender': {'Male': 0.5, 'Female': 0.5},
            'education': {'HS': 0.4, 'Bachelor': 0.5, 'Master': 0.6}
        }
    )
    
    print("Synthetic data generation completed!")
    print(f"Generated {synth_results['synthetic_data_shape'][0]} synthetic samples")
    
    return synth_results

def example_faiss_clustering():
    """Example of FAISS clustering usage."""
    print("\n" + "=" * 60)
    print("FAISS CLUSTERING EXAMPLE")
    print("=" * 60)
    
    # Initialize FAISS clustering
    from faiss_clustering import FAISSClustering
    
    clustering = FAISSClustering()
    
    # Run clustering pipeline
    print("\nRunning FAISS clustering...")
    clustering_results = clustering.run_clustering_pipeline(
        index_type='l2',
        num_samples_per_group=25  # Smaller for example
    )
    
    print("FAISS clustering completed!")
    print(f"Found {clustering_results['summary']['total_underrepresented_groups']} underrepresented groups")
    print(f"Generated {clustering_results['interpolated_data_shape'][0]} interpolated samples")
    
    return clustering_results

def example_feedback_loop():
    """Example of feedback loop usage."""
    print("\n" + "=" * 60)
    print("FEEDBACK LOOP EXAMPLE")
    print("=" * 60)
    
    # Load data
    preprocessing_results = example_basic_usage()
    
    # Initialize feedback loop
    from feedback_loop import FeedbackLoop
    
    feedback_loop = FeedbackLoop(max_iterations=3, fairness_threshold=0.15)
    
    # Run feedback loop
    print("\nRunning feedback loop...")
    feedback_results = feedback_loop.run_feedback_loop(preprocessing_results['df_processed'])
    
    print("Feedback loop completed!")
    print(f"Total iterations: {feedback_results['total_iterations']}")
    print(f"Final dataset size: {feedback_results['final_dataset_size']}")
    print(f"Fairness threshold met: {feedback_results['summary']['fairness_threshold_met']}")
    
    return feedback_results

def example_llm_explanation():
    """Example of LLM explanation usage."""
    print("\n" + "=" * 60)
    print("LLM EXPLANATION EXAMPLE")
    print("=" * 60)
    
    # Run previous steps to get results
    bias_results = example_bias_detection()
    fairness_results = example_fairness_metrics()
    
    # Initialize LLM explainer
    from llm_explainer import LLMExplainer
    
    explainer = LLMExplainer()
    
    # Run LLM explanation pipeline
    print("\nRunning LLM explanation pipeline...")
    llm_results = explainer.run_llm_explanation_pipeline()
    
    print("LLM explanation completed!")
    print(f"API key available: {llm_results['summary']['has_api_key']}")
    print(f"Explanation generated: {llm_results['summary']['explanation_generated']}")
    print(f"Recommendations generated: {llm_results['summary']['recommendations_generated']}")
    
    return llm_results

def example_dashboard():
    """Example of dashboard usage."""
    print("\n" + "=" * 60)
    print("DASHBOARD EXAMPLE")
    print("=" * 60)
    
    # Initialize dashboard
    from streamlit_dashboard import BiasMitigationDashboard
    
    dashboard = BiasMitigationDashboard()
    
    print("Dashboard initialized!")
    print(f"Loaded {len(dashboard.results)} result files")
    
    # Show available results
    for result_name, result_data in dashboard.results.items():
        if result_data:
            print(f"✅ {result_name}: Available")
        else:
            print(f"❌ {result_name}: Not available")
    
    print("\nTo launch the dashboard, run:")
    print("streamlit run streamlit_dashboard.py")
    
    return dashboard

def example_complete_pipeline():
    """Example of complete pipeline usage."""
    print("\n" + "=" * 60)
    print("COMPLETE PIPELINE EXAMPLE")
    print("=" * 60)
    
    print("This example demonstrates running the complete pipeline...")
    print("In practice, you would run:")
    print("python run_pipeline.py")
    
    print("\nOr run individual steps:")
    print("python eda_preprocessing.py")
    print("python bias_detection.py")
    print("python shap_explain.py")
    print("python fairlearn_metrics.py")
    print("python llm_explainer.py")
    print("python synthetic_generator.py")
    print("python faiss_clustering.py")
    print("python feedback_loop.py")
    print("streamlit run streamlit_dashboard.py")

def main():
    """Main function to run examples."""
    print("🎯 BIAS MITIGATION PIPELINE - EXAMPLE USAGE")
    print("=" * 60)
    
    # Run basic usage example
    try:
        preprocessing_results = example_basic_usage()
        print("\n✅ Basic usage example completed successfully!")
    except Exception as e:
        print(f"❌ Basic usage example failed: {e}")
        return
    
    # Run bias detection example
    try:
        bias_results = example_bias_detection()
        print("\n✅ Bias detection example completed successfully!")
    except Exception as e:
        print(f"❌ Bias detection example failed: {e}")
    
    # Run SHAP analysis example
    try:
        shap_results = example_shap_analysis()
        print("\n✅ SHAP analysis example completed successfully!")
    except Exception as e:
        print(f"❌ SHAP analysis example failed: {e}")
    
    # Run fairness metrics example
    try:
        fairness_results = example_fairness_metrics()
        print("\n✅ Fairness metrics example completed successfully!")
    except Exception as e:
        print(f"❌ Fairness metrics example failed: {e}")
    
    # Run synthetic generation example
    try:
        synth_results = example_synthetic_generation()
        print("\n✅ Synthetic generation example completed successfully!")
    except Exception as e:
        print(f"❌ Synthetic generation example failed: {e}")
    
    # Run FAISS clustering example
    try:
        clustering_results = example_faiss_clustering()
        print("\n✅ FAISS clustering example completed successfully!")
    except Exception as e:
        print(f"❌ FAISS clustering example failed: {e}")
    
    # Run feedback loop example
    try:
        feedback_results = example_feedback_loop()
        print("\n✅ Feedback loop example completed successfully!")
    except Exception as e:
        print(f"❌ Feedback loop example failed: {e}")
    
    # Run LLM explanation example
    try:
        llm_results = example_llm_explanation()
        print("\n✅ LLM explanation example completed successfully!")
    except Exception as e:
        print(f"❌ LLM explanation example failed: {e}")
    
    # Run dashboard example
    try:
        dashboard = example_dashboard()
        print("\n✅ Dashboard example completed successfully!")
    except Exception as e:
        print(f"❌ Dashboard example failed: {e}")
    
    # Show complete pipeline example
    example_complete_pipeline()
    
    print("\n" + "=" * 60)
    print("EXAMPLE USAGE COMPLETED")
    print("=" * 60)
    print("🎉 All examples completed! The pipeline is ready to use.")
    print("\nFor production use, run:")
    print("python run_pipeline.py")

if __name__ == "__main__":
    main() 