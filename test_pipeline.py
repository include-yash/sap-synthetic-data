"""
Test script to verify the bias mitigation pipeline components.
"""

import sys
import os
import pandas as pd
import numpy as np
from typing import Dict, List

def test_utils():
    """Test utility functions."""
    print("Testing utility functions...")
    
    try:
        from utils import load_data, calculate_basic_stats, print_bias_summary
        
        # Test data loading
        data = load_data()
        assert isinstance(data, pd.DataFrame)
        assert len(data) > 0
        assert 'loan_status' in data.columns
        print("✅ Data loading successful")
        
        # Test bias statistics
        stats = calculate_basic_stats(data, 'loan_status', ['gender', 'age', 'education'])
        assert isinstance(stats, dict)
        assert 'overall_approval_rate' in stats
        print("✅ Bias statistics calculation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Utility test failed: {e}")
        return False

def test_preprocessing():
    """Test preprocessing module."""
    print("Testing preprocessing module...")
    
    try:
        from eda_preprocessing import DataPreprocessor
        
        # Initialize preprocessor
        preprocessor = DataPreprocessor()
        
        # Test data loading and exploration
        data = preprocessor.load_and_explore_data()
        assert isinstance(data, pd.DataFrame)
        print("✅ Data loading and exploration successful")
        
        # Test bias analysis
        bias_stats = preprocessor.analyze_bias_patterns()
        assert isinstance(bias_stats, dict)
        print("✅ Bias analysis successful")
        
        # Test data cleaning
        clean_data = preprocessor.clean_data()
        assert isinstance(clean_data, pd.DataFrame)
        print("✅ Data cleaning successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Preprocessing test failed: {e}")
        return False

def test_bias_detection():
    """Test bias detection module."""
    print("Testing bias detection module...")
    
    try:
        # Load test data
        from utils import load_data
        data = load_data()
        
        # Prepare features for testing
        feature_cols = ['age', 'income', 'loan_amount', 'education_num']
        X = data[feature_cols].copy()
        y = data['loan_status']
        
        # Split data
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Test bias detector
        from bias_detection import BiasDetector
        
        detector = BiasDetector(
            X_train, X_test, y_train, y_test,
            feature_names=feature_cols,
            sensitive_features=['gender', 'age', 'education']
        )
        
        # Test baseline model training
        model = detector.train_baseline_model('random_forest')
        assert model is not None
        print("✅ Baseline model training successful")
        
        # Test SHAP analysis
        shap_bias = detector.analyze_shap_bias()
        assert isinstance(shap_bias, dict)
        print("✅ SHAP analysis successful")
        
        # Test Fairlearn bias analysis
        fairlearn_bias = detector.analyze_fairlearn_bias()
        assert isinstance(fairlearn_bias, dict)
        print("✅ Fairlearn bias analysis successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Bias detection test failed: {e}")
        return False

def test_synthetic_generation():
    """Test synthetic data generation module."""
    print("Testing synthetic data generation module...")
    
    try:
        from synthetic_generator import SyntheticDataGenerator
        
        # Initialize generator
        generator = SyntheticDataGenerator()
        
        # Test data loading
        generator.load_data('results/preprocessing_results.json')
        assert generator.original_data is not None
        print("✅ Data loading successful")
        
        # Test bias analysis
        bias_stats = generator.analyze_original_bias()
        assert isinstance(bias_stats, dict)
        print("✅ Original bias analysis successful")
        
        # Test synthesizer creation
        synthesizer = generator.create_fair_synthesizer('ctgan')
        assert synthesizer is not None
        print("✅ Synthesizer creation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Synthetic generation test failed: {e}")
        return False

def test_faiss_clustering():
    """Test FAISS clustering module."""
    print("Testing FAISS clustering module...")
    
    try:
        from faiss_clustering import FAISSClustering
        
        # Initialize clustering
        clustering = FAISSClustering()
        
        # Test data loading
        clustering.load_data('results/preprocessing_results.json')
        assert clustering.data is not None
        print("✅ Data loading successful")
        
        # Test feature preparation
        feature_matrix, feature_names = clustering.prepare_features_for_clustering()
        assert isinstance(feature_matrix, np.ndarray)
        assert len(feature_names) > 0
        print("✅ Feature preparation successful")
        
        # Test FAISS index building
        index = clustering.build_faiss_index(feature_matrix)
        assert index is not None
        print("✅ FAISS index building successful")
        
        return True
        
    except Exception as e:
        print(f"❌ FAISS clustering test failed: {e}")
        return False

def test_feedback_loop():
    """Test feedback loop module."""
    print("Testing feedback loop module...")
    
    try:
        from feedback_loop import FeedbackLoop
        
        # Initialize feedback loop
        feedback_loop = FeedbackLoop(max_iterations=2, fairness_threshold=0.2)
        
        # Load test data
        from utils import load_data
        data = load_data()
        
        # Test fairness evaluation
        fairness_metrics = feedback_loop.evaluate_fairness(data)
        assert isinstance(fairness_metrics, dict)
        print("✅ Fairness evaluation successful")
        
        # Test model training
        model = feedback_loop.train_model_on_data(data)
        assert model is not None
        print("✅ Model training successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Feedback loop test failed: {e}")
        return False

def test_streamlit_dashboard():
    """Test Streamlit dashboard module."""
    print("Testing Streamlit dashboard module...")
    
    try:
        from streamlit_dashboard import BiasMitigationDashboard
        
        # Initialize dashboard
        dashboard = BiasMitigationDashboard()
        assert dashboard is not None
        print("✅ Dashboard initialization successful")
        
        # Test results loading
        assert isinstance(dashboard.results, dict)
        print("✅ Results loading successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Streamlit dashboard test failed: {e}")
        return False

def run_all_tests():
    """Run all tests."""
    print("=" * 50)
    print("RUNNING BIAS MITIGATION PIPELINE TESTS")
    print("=" * 50)
    
    tests = [
        ("Utility Functions", test_utils),
        ("Preprocessing", test_preprocessing),
        ("Bias Detection", test_bias_detection),
        ("Synthetic Generation", test_synthetic_generation),
        ("FAISS Clustering", test_faiss_clustering),
        ("Feedback Loop", test_feedback_loop),
        ("Streamlit Dashboard", test_streamlit_dashboard)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n--- Testing {test_name} ---")
        try:
            success = test_func()
            results[test_name] = success
        except Exception as e:
            print(f"❌ {test_name} test failed with exception: {e}")
            results[test_name] = False
    
    # Print summary
    print("\n" + "=" * 50)
    print("TEST RESULTS SUMMARY")
    print("=" * 50)
    
    passed = 0
    total = len(results)
    
    for test_name, success in results.items():
        status = "✅ PASSED" if success else "❌ FAILED"
        print(f"{test_name}: {status}")
        if success:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Pipeline is ready to use.")
    else:
        print("⚠️  Some tests failed. Check the output above for details.")
    
    return passed == total

if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1) 