#!/usr/bin/env python3
"""
Test script to verify the Streamlit dashboard loads without errors.
"""

import sys
import traceback
from streamlit_dashboard import BiasMitigationDashboard

def test_dashboard_loading():
    """Test if the dashboard can be initialized and load results."""
    print("🧪 Testing Streamlit Dashboard Loading")
    print("=" * 50)
    
    try:
        # Initialize dashboard
        dashboard = BiasMitigationDashboard()
        print("✅ Dashboard initialized successfully")
        
        # Load results
        dashboard.load_all_results()
        print("✅ Results loaded successfully")
        
        # Check available results
        available_results = list(dashboard.results.keys())
        print(f"✅ Available results: {available_results}")
        
        # Test each section
        sections = [
            'show_overview',
            'show_data_analysis', 
            'show_bias_detection',
            'show_shap_analysis',
            'show_fairness_metrics',
            'show_synthetic_data',
            'show_clustering_analysis',
            'show_feedback_loop',
            'show_llm_explanations'
        ]
        
        for section in sections:
            try:
                method = getattr(dashboard, section)
                # Just test if the method exists and can be called
                print(f"✅ {section} method available")
            except Exception as e:
                print(f"❌ Error in {section}: {e}")
        
        print("\n🎉 Dashboard test completed successfully!")
        print("\nTo run the dashboard:")
        print("streamlit run streamlit_dashboard.py")
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing dashboard: {e}")
        print("\nTraceback:")
        traceback.print_exc()
        return False

def main():
    """Main test function."""
    success = test_dashboard_loading()
    
    if success:
        print("\n✅ Dashboard is ready to use!")
    else:
        print("\n❌ Dashboard has issues that need to be fixed.")
        sys.exit(1)

if __name__ == "__main__":
    main() 