"""
LLM Explainer Module.
Uses OpenAI API to generate human-readable explanations of bias findings and recommendations.
"""

import pandas as pd
import numpy as np
import json
from typing import Dict, List, Tuple, Optional, Any
from openai import OpenAI
import os
from datetime import datetime
import warnings
from dotenv import load_dotenv
warnings.filterwarnings('ignore')

# Load environment variables from .env file
load_dotenv()

from utils import (
    load_results, save_results
)

class LLMExplainer:
    """
    LLM-based explanation generator for bias analysis.
    Uses OpenAI API to create human-readable explanations of bias findings.
    """
    
    def __init__(self, api_key: str = None):
        """
        Initialize the LLM explainer.
        
        Args:
            api_key: OpenAI API key (optional, can be set via environment variable or .env file)
        """
        self.api_key = api_key or os.getenv('OPENAI_API_KEY')
        if self.api_key:
            self.client = OpenAI(api_key=self.api_key)
            print(f"OpenAI API key configured successfully.")
            print(f"Using model: o4-mini-2025-04-16")
        else:
            print("Warning: OpenAI API key not provided. Set OPENAI_API_KEY environment variable or add it to .env file.")
            self.client = None
        
        self.model = "o4-mini-2025-04-16"  # Updated to use the model you have access to
        self.max_tokens = 1000
    
    def format_bias_metrics_for_prompt(self, bias_metrics: Dict) -> str:
        """
        Format bias metrics into a readable prompt for the LLM.
        
        Args:
            bias_metrics: Dictionary with bias metrics
            
        Returns:
            Formatted string for LLM prompt
        """
        prompt = "Bias Analysis Results:\n\n"
        
        # Add overall metrics
        if 'overall' in bias_metrics:
            overall = bias_metrics['overall']
            prompt += f"Overall Metrics:\n"
            
            dp_diff = overall.get('demographic_parity_difference', 'N/A')
            if isinstance(dp_diff, (int, float)):
                prompt += f"- Demographic Parity Difference: {dp_diff:.4f}\n"
            else:
                prompt += f"- Demographic Parity Difference: {dp_diff}\n"
                
            eo_diff = overall.get('equalized_odds_difference', 'N/A')
            if isinstance(eo_diff, (int, float)):
                prompt += f"- Equalized Odds Difference: {eo_diff:.4f}\n\n"
            else:
                prompt += f"- Equalized Odds Difference: {eo_diff}\n\n"
        
        # Add metrics by sensitive feature
        for feature, metrics in bias_metrics.items():
            if feature != 'overall':
                prompt += f"{feature} Bias Analysis:\n"
                if isinstance(metrics, dict):
                    for metric_name, value in metrics.items():
                        if isinstance(value, (int, float)):
                            prompt += f"- {metric_name}: {value:.4f}\n"
                        else:
                            prompt += f"- {metric_name}: {value}\n"
                prompt += "\n"
        
        return prompt
    
    def format_shap_analysis_for_prompt(self, shap_analysis: Dict) -> str:
        """
        Format SHAP analysis results for LLM prompt.
        
        Args:
            shap_analysis: Dictionary with SHAP analysis results
            
        Returns:
            Formatted string for LLM prompt
        """
        prompt = "SHAP Feature Importance Analysis:\n\n"
        
        # Add feature importance
        if 'feature_importance' in shap_analysis:
            prompt += "Top 10 Most Important Features:\n"
            for i, feature in enumerate(shap_analysis['feature_importance'][:10]):
                if isinstance(feature, dict):
                    prompt += f"{i+1}. {feature.get('feature', 'Unknown')}: {feature.get('importance', 0):.4f}\n"
                else:
                    prompt += f"{i+1}. {feature}\n"
            prompt += "\n"
        
        # Add sensitive feature bias
        if 'sensitive_feature_bias' in shap_analysis:
            prompt += "Sensitive Feature Bias Analysis:\n"
            for feature, bias_data in shap_analysis['sensitive_feature_bias'].items():
                prompt += f"{feature}:\n"
                for value, stats in bias_data.items():
                    if isinstance(stats, dict):
                        mean_shap = stats.get('mean_shap', 0)
                        prompt += f"  - {value}: Mean SHAP = {mean_shap:.4f}\n"
                prompt += "\n"
        
        return prompt
    
    def generate_bias_explanation(self, bias_metrics: Dict, shap_analysis: Dict = None) -> str:
        """
        Generate human-readable explanation of bias findings.
        
        Args:
            bias_metrics: Dictionary with bias metrics from bias detection
            shap_analysis: Dictionary with SHAP analysis results (optional)
            
        Returns:
            Generated explanation text
        """
        if not self.client:
            return "OpenAI API key not available. Cannot generate explanation."
        
        # Format the prompt
        prompt = "You are an AI fairness expert analyzing loan approval bias. "
        prompt += "Please provide a clear, non-technical explanation of the bias findings below. "
        prompt += "Focus on:\n"
        prompt += "1. What the bias means in practical terms\n"
        prompt += "2. Which groups are most affected\n"
        prompt += "3. Potential causes of the bias\n"
        prompt += "4. Recommendations for addressing the bias\n\n"
        
        prompt += self.format_bias_metrics_for_prompt(bias_metrics)
        
        if shap_analysis:
            prompt += self.format_shap_analysis_for_prompt(shap_analysis)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in AI fairness and bias detection. Provide clear, actionable explanations."},
                    {"role": "user", "content": prompt}
                ]
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating explanation: {str(e)}"
    
    def generate_recommendations(self, bias_metrics: Dict, fairness_metrics: Dict = None) -> str:
        """
        Generate specific recommendations for bias mitigation.
        
        Args:
            bias_metrics: Dictionary with bias metrics
            fairness_metrics: Dictionary with fairness metrics (optional)
            
        Returns:
            Generated recommendations text
        """
        if not self.client:
            return "OpenAI API key not available. Cannot generate recommendations."
        
        # Format the prompt
        prompt = "Based on the bias analysis below, provide specific, actionable recommendations for bias mitigation. "
        prompt += "Include:\n"
        prompt += "1. Immediate technical fixes\n"
        prompt += "2. Data collection improvements\n"
        prompt += "3. Model training adjustments\n"
        prompt += "4. Process changes\n"
        prompt += "5. Monitoring strategies\n\n"
        
        prompt += self.format_bias_metrics_for_prompt(bias_metrics)
        
        if fairness_metrics:
            prompt += "\nFairness Metrics:\n"
            for metric, value in fairness_metrics.items():
                prompt += f"- {metric}: {value}\n"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in AI fairness and bias mitigation. Provide specific, actionable recommendations."},
                    {"role": "user", "content": prompt}
                ]
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating recommendations: {str(e)}"
    
    def generate_case_explanation(self, case_data: Dict, prediction: str, shap_values: Dict = None) -> str:
        """
        Generate explanation for a specific case/prediction.
        
        Args:
            case_data: Dictionary with case features
            prediction: Model prediction for the case
            shap_values: SHAP values for the case (optional)
            
        Returns:
            Generated case explanation text
        """
        if not self.client:
            return "OpenAI API key not available. Cannot generate case explanation."
        
        # Format the prompt
        prompt = f"Explain why this loan application was {prediction}. "
        prompt += "Provide a clear, fair explanation that considers:\n"
        prompt += "1. Key factors influencing the decision\n"
        prompt += "2. How these factors contributed to the outcome\n"
        prompt += "3. Whether the decision appears fair and unbiased\n\n"
        
        prompt += "Case Details:\n"
        for feature, value in case_data.items():
            prompt += f"- {feature}: {value}\n"
        
        if shap_values:
            prompt += "\nFeature Importance:\n"
            for feature, importance in shap_values.items():
                prompt += f"- {feature}: {importance:.4f}\n"
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are an expert in explaining AI loan decisions fairly and transparently."},
                    {"role": "user", "content": prompt}
                ]
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            return f"Error generating case explanation: {str(e)}"
    
    def generate_fairness_report(self, bias_metrics: Dict, shap_analysis: Dict = None, 
                                fairness_metrics: Dict = None) -> Dict:
        """
        Generate comprehensive fairness report with LLM explanations.
        
        Args:
            bias_metrics: Dictionary with bias metrics
            shap_analysis: Dictionary with SHAP analysis (optional)
            fairness_metrics: Dictionary with fairness metrics (optional)
            
        Returns:
            Dictionary with comprehensive fairness report
        """
        print("Generating comprehensive fairness report with LLM explanations...")
        
        # Generate explanations
        bias_explanation = self.generate_bias_explanation(bias_metrics, shap_analysis)
        recommendations = self.generate_recommendations(bias_metrics, fairness_metrics)
        
        # Compile report
        report = {
            'timestamp': datetime.now().isoformat(),
            'bias_explanation': bias_explanation,
            'recommendations': recommendations,
            'bias_metrics': bias_metrics,
            'shap_analysis': shap_analysis,
            'fairness_metrics': fairness_metrics,
            'summary': {
                'has_api_key': bool(self.api_key),
                'model_used': self.model,
                'explanation_generated': bool(bias_explanation and 'Error' not in bias_explanation),
                'recommendations_generated': bool(recommendations and 'Error' not in recommendations)
            }
        }
        
        return report
    
    def run_llm_explanation_pipeline(self) -> Dict:
        """
        Run complete LLM explanation pipeline.
        
        Returns:
            Dictionary with all LLM explanation results
        """
        print("=" * 50)
        print("STARTING LLM EXPLANATION PIPELINE")
        print("=" * 50)
        
        # Load results from previous steps
        try:
            bias_results = load_results('results/bias_detection_results.json')
            shap_results = load_results('results/shap_analysis_results.json')
            fairness_results = load_results('results/fairness_analysis_results.json')
            
            # Extract relevant data
            bias_metrics = bias_results.get('fairlearn_bias_metrics', {})
            shap_analysis = shap_results
            fairness_metrics = fairness_results.get('fairness_metrics', {})
            
            # Generate comprehensive report
            report = self.generate_fairness_report(
                bias_metrics, shap_analysis, fairness_metrics
            )
            
            # Save results
            save_results(report, 'results/llm_explanation_results.json')
            
            # Print summary
            print("\nLLM Explanation Summary:")
            print(f"API Key Available: {report['summary']['has_api_key']}")
            print(f"Explanation Generated: {report['summary']['explanation_generated']}")
            print(f"Recommendations Generated: {report['summary']['recommendations_generated']}")
            
            if report['summary']['explanation_generated']:
                print("\nBias Explanation Preview:")
                explanation_preview = report['bias_explanation'][:200] + "..."
                print(explanation_preview)
            
            print("\nLLM explanation completed successfully!")
            print("Results saved to 'results/llm_explanation_results.json'")
            
            return report
            
        except FileNotFoundError as e:
            print(f"Required files not found: {e}")
            print("Please run the previous pipeline steps first.")
            return {}

def main():
    """Main function to run the LLM explanation pipeline."""
    # Initialize LLM explainer
    explainer = LLMExplainer()
    
    # Run LLM explanation pipeline
    results = explainer.run_llm_explanation_pipeline()
    
    if results:
        print("\nLLM explanation results saved to 'results/llm_explanation_results.json'")

if __name__ == "__main__":
    main() 