#!/usr/bin/env python3
"""
Test script for GPT-4o-mini API key configuration and LLM explainer functionality.
"""

import os
import sys
from llm_explainer import LLMExplainer

def test_api_key():
    """Test the API key configuration."""
    print("🔑 Testing OpenAI API Key Configuration")
    print("=" * 50)
    
    # Check if API key is set
    api_key = os.getenv('OPENAI_API_KEY')
    if not api_key:
        print("❌ OPENAI_API_KEY environment variable not set")
        print("Please set your API key using:")
        print("export OPENAI_API_KEY='your-api-key-here'")
        return False
    
    print(f"✅ API key found: {api_key[:10]}...{api_key[-4:]}")
    
    # Test LLM explainer initialization
    try:
        explainer = LLMExplainer(api_key=api_key)
        print(f"✅ LLM Explainer initialized with model: {explainer.model}")
        return True
    except Exception as e:
        print(f"❌ Error initializing LLM explainer: {e}")
        return False

def test_llm_functionality():
    """Test basic LLM functionality."""
    print("\n🧪 Testing LLM Functionality")
    print("=" * 50)
    
    try:
        explainer = LLMExplainer()
        
        # Test with sample bias metrics
        sample_bias_metrics = {
            'overall': {
                'demographic_parity_difference': 0.15,
                'equalized_odds_difference': 0.08
            },
            'gender': {
                'demographic_parity_difference': 0.12,
                'equalized_odds_difference': 0.05
            },
            'education': {
                'demographic_parity_difference': 0.20,
                'equalized_odds_difference': 0.10
            }
        }
        
        # Test bias explanation generation
        print("📝 Testing bias explanation generation...")
        explanation = explainer.generate_bias_explanation(sample_bias_metrics)
        
        if explanation and "API key not available" not in explanation:
            print("✅ Bias explanation generated successfully")
            print(f"Explanation preview: {explanation[:100]}...")
        else:
            print("❌ Failed to generate bias explanation")
            return False
        
        # Test recommendations generation
        print("\n💡 Testing recommendations generation...")
        recommendations = explainer.generate_recommendations(sample_bias_metrics)
        
        if recommendations and "API key not available" not in recommendations:
            print("✅ Recommendations generated successfully")
            print(f"Recommendations preview: {recommendations[:100]}...")
        else:
            print("❌ Failed to generate recommendations")
            return False
        
        return True
        
    except Exception as e:
        print(f"❌ Error testing LLM functionality: {e}")
        return False

def main():
    """Main test function."""
    print("🚀 GPT-4o-mini API Key and LLM Explainer Test")
    print("=" * 60)
    
    # Test API key configuration
    api_key_ok = test_api_key()
    
    if not api_key_ok:
        print("\n❌ API key test failed. Please configure your API key first.")
        sys.exit(1)
    
    # Test LLM functionality
    llm_ok = test_llm_functionality()
    
    if llm_ok:
        print("\n🎉 All tests passed! Your GPT-4o-mini configuration is working correctly.")
        print("\nYou can now run the full pipeline:")
        print("python llm_explainer.py")
        print("streamlit run streamlit_dashboard.py")
    else:
        print("\n❌ LLM functionality test failed. Please check your API key and try again.")
        sys.exit(1)

if __name__ == "__main__":
    main() 