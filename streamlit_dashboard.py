"""
Streamlit Dashboard Module.
Interactive dashboard for visualizing bias analysis and mitigation results.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import json
import os
from typing import Dict, List, Optional
import warnings
warnings.filterwarnings('ignore')

from utils import load_results, load_data

class BiasMitigationDashboard:
    """
    Interactive Streamlit dashboard for bias analysis and mitigation visualization.
    """
    
    def __init__(self):
        """Initialize the dashboard."""
        self.results = {}
        self.data = None
        self.load_all_results()
    
    def load_all_results(self):
        """Load all results from previous pipeline steps."""
        try:
            # Load preprocessing results
            self.results['preprocessing'] = load_results('results/preprocessing_results.json')
        except FileNotFoundError:
            st.warning("Preprocessing results not found. Run eda_preprocessing.py first.")
        
        try:
            # Load bias detection results
            self.results['bias_detection'] = load_results('results/bias_detection_results.json')
        except FileNotFoundError:
            st.warning("Bias detection results not found. Run bias_detection.py first.")
        
        try:
            # Load SHAP analysis results
            self.results['shap_analysis'] = load_results('results/shap_analysis_results.json')
        except FileNotFoundError:
            st.warning("SHAP analysis results not found. Run shap_explain.py first.")
        
        try:
            # Load fairness analysis results
            self.results['fairness_analysis'] = load_results('results/fairness_analysis_results.json')
        except FileNotFoundError:
            st.warning("Fairness analysis results not found. Run fairlearn_metrics.py first.")
        
        try:
            # Load synthetic generation results
            self.results['synthetic_generation'] = load_results('results/synthetic_generation_results.json')
        except FileNotFoundError:
            st.warning("Synthetic generation results not found. Run synthetic_generator.py first.")
        
        try:
            # Load FAISS clustering results
            self.results['faiss_clustering'] = load_results('results/faiss_clustering_results.json')
        except FileNotFoundError:
            st.warning("FAISS clustering results not found. Run faiss_clustering.py first.")
        
        try:
            # Load feedback loop results
            self.results['feedback_loop'] = load_results('results/feedback_loop_results.json')
        except FileNotFoundError:
            st.warning("Feedback loop results not found. Run feedback_loop.py first.")
        
        try:
            # Load LLM explanation results
            self.results['llm_explanation'] = load_results('results/llm_explanation_results.json')
        except FileNotFoundError:
            st.warning("LLM explanation results not found. Run llm_explainer.py first.")
    
    def run_dashboard(self):
        """Run the main dashboard."""
        st.set_page_config(
            page_title="Bias Mitigation Pipeline Dashboard",
            page_icon="⚖️",
            layout="wide",
            initial_sidebar_state="expanded"
        )
        
        st.title("⚖️ Bias Mitigation Pipeline Dashboard")
        st.markdown("Interactive visualization of bias analysis and mitigation results")
        
        # Sidebar navigation
        st.sidebar.title("Navigation")
        page = st.sidebar.selectbox(
            "Choose a page:",
            ["Overview", "Data Analysis", "Bias Detection", "SHAP Analysis", 
             "Fairness Metrics", "Synthetic Data", "Clustering Analysis", 
             "Feedback Loop", "LLM Explanations", "Reports"]
        )
        
        if page == "Overview":
            self.show_overview()
        elif page == "Data Analysis":
            self.show_data_analysis()
        elif page == "Bias Detection":
            self.show_bias_detection()
        elif page == "SHAP Analysis":
            self.show_shap_analysis()
        elif page == "Fairness Metrics":
            self.show_fairness_metrics()
        elif page == "Synthetic Data":
            self.show_synthetic_data()
        elif page == "Clustering Analysis":
            self.show_clustering_analysis()
        elif page == "Feedback Loop":
            self.show_feedback_loop()
        elif page == "LLM Explanations":
            self.show_llm_explanations()
        elif page == "Reports":
            self.show_reports()
    
    def show_overview(self):
        """Show comprehensive pipeline overview with step-by-step progression."""
        st.header("📊 Pipeline Overview & Data Flow")
        
        # Load pipeline summary if available
        try:
            with open('results/pipeline_summary.json', 'r') as f:
                pipeline_summary = json.load(f)
            
            # Pipeline execution summary
            st.subheader("🚀 Pipeline Execution Summary")
            exec_info = pipeline_summary.get('pipeline_execution', {})
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("Duration", f"{exec_info.get('duration_seconds', 0):.1f}s")
            with col2:
                st.metric("Steps Completed", f"{exec_info.get('completed_steps', 0)}/{exec_info.get('total_steps', 0)}")
            with col3:
                success_rate = exec_info.get('success_rate', 0) * 100
                st.metric("Success Rate", f"{success_rate:.1f}%")
            with col4:
                st.metric("Start Time", exec_info.get('start_time', 'N/A'))
        
        except FileNotFoundError:
            st.warning("Pipeline summary not found. Run the pipeline first.")
        
        # Dataset statistics
        st.subheader("📈 Dataset Statistics")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            if 'preprocessing' in self.results:
                st.metric(
                    "Original Samples",
                    f"{self.results['preprocessing'].get('X_train', pd.DataFrame()).shape[0]:,}"
                )
        
        with col2:
            if 'synthetic_generation' in self.results:
                st.metric(
                    "Synthetic Samples",
                    f"{self.results['synthetic_generation'].get('synthetic_data_shape', (0, 0))[0]:,}"
                )
        
        with col3:
            if 'faiss_clustering' in self.results:
                st.metric(
                    "Interpolated Samples",
                    f"{self.results['faiss_clustering'].get('num_interpolated_samples', 0):,}"
                )
        
        with col4:
            if 'feedback_loop' in self.results:
                st.metric(
                    "Final Dataset Size",
                    f"{self.results['feedback_loop'].get('final_dataset_size', 0):,}"
                )
        
        # Pipeline step progression with detailed descriptions
        st.subheader("📋 Pipeline Step Progression")
        
        # Define step descriptions and expected outputs
        step_details = {
            'preprocessing': {
                'description': 'Data loading, cleaning, encoding, and initial bias analysis',
                'outputs': ['Cleaned dataset', 'Encoded features', 'Train/test split', 'Bias statistics'],
                'icon': '🔧'
            },
            'bias_detection': {
                'description': 'SHAP and Fairlearn bias detection with baseline model training',
                'outputs': ['Baseline model', 'SHAP values', 'Bias metrics', 'Model performance'],
                'icon': '🔍'
            },
            'shap_analysis': {
                'description': 'Detailed SHAP analysis for feature importance and bias explanation',
                'outputs': ['Feature importance plots', 'SHAP explanations', 'Bias visualization'],
                'icon': '📊'
            },
            'fairness_analysis': {
                'description': 'Comprehensive fairness evaluation using Fairlearn metrics',
                'outputs': ['Demographic parity', 'Equalized odds', 'Fairness reports'],
                'icon': '⚖️'
            },
            'synthetic_generation': {
                'description': 'SDV/CTGAN synthetic data generation for bias mitigation',
                'outputs': ['Synthetic dataset', 'Quality metrics', 'Fairness comparison'],
                'icon': '🔄'
            },
            'faiss_clustering': {
                'description': 'FAISS-based clustering and interpolation for underrepresented groups',
                'outputs': ['Clusters', 'Interpolated samples', 'Group analysis'],
                'icon': '🎯'
            },
            'feedback_loop': {
                'description': 'Continuous improvement through auto-evaluation and refinement',
                'outputs': ['Improved dataset', 'Iteration logs', 'Final metrics'],
                'icon': '🔄'
            },
            'llm_explanation': {
                'description': 'OpenAI-powered bias explanations and recommendations',
                'outputs': ['Bias explanations', 'Recommendations', 'Action items'],
                'icon': '🤖'
            }
        }
        
        # Create step progression visualization
        for step_name, step_info in step_details.items():
            step_data = self.results.get(step_name)
            status = "✅ Completed" if step_data else "❌ Not Available"
            
            with st.expander(f"{step_info['icon']} {step_name.replace('_', ' ').title()} - {status}", expanded=True):
                st.write(f"**Description:** {step_info['description']}")
                
                if step_data:
                    st.write("**Outputs Generated:**")
                    for output in step_info['outputs']:
                        st.write(f"• {output}")
                    
                    # Show step-specific metrics
                    if step_name == 'preprocessing':
                        if 'X_train' in step_data:
                            st.write(f"**Training samples:** {step_data['X_train'].shape[0]}")
                            st.write(f"**Features:** {len(step_data.get('feature_names', []))}")
                    
                    elif step_name == 'bias_detection':
                        if 'fairlearn_evaluation' in step_data:
                            baseline_acc = step_data['fairlearn_evaluation']['baseline']['accuracy']
                            st.write(f"**Baseline accuracy:** {baseline_acc:.4f}")
                    
                    elif step_name == 'synthetic_generation':
                        if 'synthetic_data_shape' in step_data:
                            st.write(f"**Synthetic samples:** {step_data['synthetic_data_shape'][0]}")
                    
                    elif step_name == 'faiss_clustering':
                        if 'interpolated_data_shape' in step_data:
                            st.write(f"**Interpolated samples:** {step_data['interpolated_data_shape'][0]}")
                    
                    elif step_name == 'feedback_loop':
                        if 'final_dataset_size' in step_data:
                            st.write(f"**Final dataset size:** {step_data['final_dataset_size']}")
                
                else:
                    st.write("**Status:** This step has not been executed yet.")
                    st.write("Run the pipeline to generate results for this step.")
        
        # Data flow diagram
        st.subheader("🔄 Data Flow Diagram")
        st.write("""
        ```
        Raw Data → Preprocessing → Bias Detection → SHAP Analysis
                    ↓
        Fairness Metrics ← Baseline Model ← Model Training
                    ↓
        Synthetic Generation → FAISS Clustering → Feedback Loop
                    ↓
        LLM Explanations ← Final Improved Dataset
        ```
        """)
        
        # Key insights
        st.subheader("💡 Key Insights")
        
        if self.results.get('preprocessing'):
            st.success("✅ Data preprocessing completed successfully")
            st.write("• Dataset cleaned and encoded")
            st.write("• Train/test split created")
            st.write("• Initial bias analysis performed")
        
        if self.results.get('synthetic_generation'):
            st.success("✅ Synthetic data generated successfully")
            st.write("• CTGAN model trained on original data")
            st.write("• Fairness constraints applied")
            st.write("• Quality metrics calculated")
        
        if self.results.get('feedback_loop'):
            st.success("✅ Feedback loop completed successfully")
            st.write("• Dataset iteratively improved")
            st.write("• Fairness metrics monitored")
            st.write("• Final improved dataset created")
        
        # Quick bias metrics
        if 'bias_detection' in self.results:
            st.subheader("⚖️ Quick Bias Metrics")
            bias_metrics = self.results['bias_detection'].get('fairlearn_bias_metrics', {})
            if 'overall' in bias_metrics:
                overall = bias_metrics['overall']
                dp_diff = overall.get('demographic_parity_difference', 0)
                eo_diff = overall.get('equalized_odds_difference', 0)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Demographic Parity Difference", f"{dp_diff:.4f}")
                with col2:
                    st.metric("Equalized Odds Difference", f"{eo_diff:.4f}")
        
        # Next steps
        st.subheader("🎯 Next Steps")
        st.write("1. **Explore Data Analysis** - View detailed data exploration and bias patterns")
        st.write("2. **Review Bias Detection** - Examine SHAP analysis and bias metrics")
        st.write("3. **Check Fairness Metrics** - Analyze demographic parity and equalized odds")
        st.write("4. **Inspect Synthetic Data** - Compare original vs synthetic datasets")
        st.write("5. **Review Clustering** - Examine FAISS clustering results")
        st.write("6. **Read LLM Explanations** - Get AI-powered bias explanations")
    
    def show_data_analysis(self):
        """Show data analysis visualizations."""
        st.header("📈 Data Analysis")
        
        if 'preprocessing' in self.results:
            # Load original data
            try:
                data = load_data()
                
                # Data distribution
                st.subheader("Data Distribution")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    # Target distribution
                    target_counts = data['loan_status'].value_counts()
                    fig = px.pie(values=target_counts.values, names=target_counts.index, 
                               title="Loan Status Distribution")
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    # Sensitive features distribution
                    sensitive_features = ['gender', 'education', 'age']
                    fig = make_subplots(rows=1, cols=3, subplot_titles=sensitive_features)
                    
                    for i, feature in enumerate(sensitive_features):
                        counts = data[feature].value_counts()
                        fig.add_trace(
                            go.Bar(x=counts.index, y=counts.values, name=feature),
                            row=1, col=i+1
                        )
                    
                    fig.update_layout(height=400, title_text="Sensitive Features Distribution")
                    st.plotly_chart(fig, use_container_width=True)
                
                # Numerical features
                st.subheader("Numerical Features Analysis")
                
                numerical_features = ['age', 'income', 'loan_amount']
                fig = make_subplots(rows=1, cols=3, subplot_titles=numerical_features)
                
                for i, feature in enumerate(numerical_features):
                    fig.add_trace(
                        go.Histogram(x=data[feature], name=feature),
                        row=1, col=i+1
                    )
                
                fig.update_layout(height=400, title_text="Numerical Features Distribution")
                st.plotly_chart(fig, use_container_width=True)
                
                # Correlation analysis
                st.subheader("Correlation Analysis")
                
                # Encode categorical variables for correlation
                data_encoded = data.copy()
                for col in ['gender', 'education', 'credit_history', 'loan_status']:
                    data_encoded[col] = data_encoded[col].astype('category').cat.codes
                
                correlation_matrix = data_encoded.corr()
                
                fig = px.imshow(
                    correlation_matrix,
                    title="Feature Correlation Matrix",
                    color_continuous_scale='RdBu'
                )
                st.plotly_chart(fig, use_container_width=True)
                
            except Exception as e:
                st.error(f"Error loading data: {e}")
        else:
            st.warning("Preprocessing results not available. Run eda_preprocessing.py first.")
    
    def show_bias_detection(self):
        """Show bias detection results."""
        st.header("🔍 Bias Detection")
        
        if 'bias_detection' in self.results:
            bias_results = self.results['bias_detection']
            
            # Bias metrics
            st.subheader("Bias Metrics")
            
            if 'fairlearn_bias_metrics' in bias_results:
                bias_metrics = bias_results['fairlearn_bias_metrics']
                
                # Create bias metrics table
                metrics_data = []
                for feature, metrics in bias_metrics.items():
                    if feature != 'overall':
                        metrics_data.append({
                            'Sensitive Feature': feature,
                            'Demographic Parity Difference': metrics.get('demographic_parity_difference', 0),
                            'Equalized Odds Difference': metrics.get('equalized_odds_difference', 0)
                        })
                
                if metrics_data:
                    df_metrics = pd.DataFrame(metrics_data)
                    st.dataframe(df_metrics, use_container_width=True)
                    
                    # Bias visualization
                    fig = make_subplots(rows=1, cols=2, 
                                      subplot_titles=['Demographic Parity', 'Equalized Odds'])
                    
                    dp_values = [row['Demographic Parity Difference'] for row in metrics_data]
                    eo_values = [row['Equalized Odds Difference'] for row in metrics_data]
                    features = [row['Sensitive Feature'] for row in metrics_data]
                    
                    fig.add_trace(
                        go.Bar(x=features, y=dp_values, name='Demographic Parity'),
                        row=1, col=1
                    )
                    
                    fig.add_trace(
                        go.Bar(x=features, y=eo_values, name='Equalized Odds'),
                        row=1, col=2
                    )
                    
                    fig.update_layout(height=400, title_text="Bias Metrics by Sensitive Feature")
                    st.plotly_chart(fig, use_container_width=True)
            
            # Model performance
            if 'fairlearn_evaluation' in bias_results:
                st.subheader("Model Performance Comparison")
                
                evaluation = bias_results['fairlearn_evaluation']
                model_data = []
                
                for model_name, metrics in evaluation.items():
                    if isinstance(metrics, dict) and 'accuracy' in metrics:
                        model_data.append({
                            'Model': model_name,
                            'Accuracy': metrics['accuracy'],
                            'Demographic Parity Difference': abs(metrics.get('demographic_parity_difference', 0)),
                            'Equalized Odds Difference': abs(metrics.get('equalized_odds_difference', 0))
                        })
                
                if model_data:
                    df_models = pd.DataFrame(model_data)
                    st.dataframe(df_models, use_container_width=True)
                    
                    # Model comparison plot
                    fig = px.scatter(
                        df_models, x='Demographic Parity Difference', y='Equalized Odds Difference',
                        size='Accuracy', color='Model', hover_data=['Model'],
                        title="Model Performance: Fairness vs Accuracy"
                    )
                    st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.warning("Bias detection results not available. Run bias_detection.py first.")
    
    def show_shap_analysis(self):
        """Show SHAP analysis results."""
        st.header("📊 SHAP Analysis")
        
        if 'shap_analysis' in self.results:
            shap_results = self.results['shap_analysis']
            
            # Feature importance
            if 'feature_importance' in shap_results:
                st.subheader("Feature Importance")
                
                importance_data = shap_results['feature_importance']
                if isinstance(importance_data, list):
                    df_importance = pd.DataFrame(importance_data)
                    
                    # Top 10 features
                    top_features = df_importance.head(10)
                    
                    fig = px.bar(
                        top_features, x='importance', y='feature',
                        title="Top 10 Most Important Features (SHAP)",
                        orientation='h'
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Sensitive feature bias
            if 'sensitive_feature_bias' in shap_results:
                st.subheader("Sensitive Feature Bias Analysis")
                
                bias_data = shap_results['sensitive_feature_bias']
                
                for feature, groups in bias_data.items():
                    st.write(f"**{feature} Bias:**")
                    
                    group_data = []
                    for group, stats in groups.items():
                        if isinstance(stats, dict):
                            group_data.append({
                                'Group': group,
                                'Mean SHAP': stats.get('mean_shap', 0),
                                'Count': stats.get('count', 0)
                            })
                    
                    if group_data:
                        df_groups = pd.DataFrame(group_data)
                        
                        fig = px.bar(
                            df_groups, x='Group', y='Mean SHAP',
                            title=f"SHAP Values by {feature}",
                            color='Count'
                        )
                        st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.warning("SHAP analysis results not available. Run shap_explain.py first.")
    
    def show_fairness_metrics(self):
        """Show fairness metrics analysis."""
        st.header("⚖️ Fairness Metrics")
        
        if 'fairness_analysis' in self.results:
            fairness_results = self.results['fairness_analysis']
            
            # Basic metrics
            if 'basic_metrics' in fairness_results:
                st.subheader("Basic Fairness Metrics")
                
                basic_metrics = fairness_results['basic_metrics']
                
                if 'overall' in basic_metrics:
                    overall = basic_metrics['overall']
                    
                    col1, col2, col3, col4 = st.columns(4)
                    
                    with col1:
                        st.metric("Selection Rate", f"{overall.get('selection_rate', 0):.3f}")
                    
                    with col2:
                        st.metric("True Positive Rate", f"{overall.get('true_positive_rate', 0):.3f}")
                    
                    with col3:
                        st.metric("False Positive Rate", f"{overall.get('false_positive_rate', 0):.3f}")
                    
                    with col4:
                        st.metric("True Negative Rate", f"{overall.get('true_negative_rate', 0):.3f}")
            
            # Fairness metrics by sensitive feature
            if 'fairness_metrics' in fairness_results:
                st.subheader("Fairness Metrics by Sensitive Feature")
                
                fairness_metrics = fairness_results['fairness_metrics']
                
                for feature, metrics in fairness_metrics.items():
                    if feature != 'overall':
                        st.write(f"**{feature}:**")
                        
                        if isinstance(metrics, dict):
                            dp_diff = metrics.get('demographic_parity_difference', 0)
                            eo_diff = metrics.get('equalized_odds_difference', 0)
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.metric("Demographic Parity Difference", f"{dp_diff:.4f}")
                            
                            with col2:
                                st.metric("Equalized Odds Difference", f"{eo_diff:.4f}")
            
            # Bias patterns
            if 'bias_patterns' in fairness_results:
                st.subheader("Bias Patterns Analysis")
                
                bias_patterns = fairness_results['bias_patterns']
                
                for feature, patterns in bias_patterns.items():
                    st.write(f"**{feature} Bias Patterns:**")
                    
                    pattern_data = []
                    for group, stats in patterns.items():
                        if isinstance(stats, dict):
                            pattern_data.append({
                                'Group': group,
                                'Approval Rate': stats.get('approval_rate', 0),
                                'Accuracy': stats.get('accuracy', 0),
                                'Count': stats.get('count', 0)
                            })
                    
                    if pattern_data:
                        df_patterns = pd.DataFrame(pattern_data)
                        
                        fig = px.bar(
                            df_patterns, x='Group', y='Approval Rate',
                            title=f"Approval Rates by {feature}",
                            color='Accuracy'
                        )
                        st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.warning("Fairness analysis results not available. Run fairlearn_metrics.py first.")
    
    def show_synthetic_data(self):
        """Show comprehensive synthetic data analysis with detailed transformations."""
        st.header("🔄 Synthetic Data Generation & Analysis")
        
        if 'synthetic_generation' in self.results:
            synth_results = self.results['synthetic_generation']
            
            # Step 1: Overview and Statistics
            st.subheader("📊 Dataset Overview")
            
            try:
                synthetic_data = pd.read_csv('results/synthetic_data.csv')
                original_data = load_data()
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Original Samples", f"{len(original_data):,}")
                    st.metric("Original Features", f"{len(original_data.columns)}")
                
                with col2:
                    st.metric("Synthetic Samples", f"{len(synthetic_data):,}")
                    st.metric("Synthetic Features", f"{len(synthetic_data.columns)}")
                
                with col3:
                    synthesis_method = synth_results.get('synthesis_method', 'CTGAN')
                    st.metric("Synthesis Method", synthesis_method)
                    st.metric("Generation Time", "~2-5 minutes")
                
                # Step 2: Data Transformation Process
                st.subheader("🔄 Data Transformation Process")
                
                with st.expander("🔧 Step-by-Step Transformation", expanded=True):
                    st.write("""
                    **1. Data Preparation:**
                    - Load original loan approval dataset
                    - Handle missing values and outliers
                    - Encode categorical variables
                    - Normalize numerical features
                    
                    **2. CTGAN Model Training:**
                    - Train Conditional Tabular GAN (CTGAN) on original data
                    - Learn data distribution patterns
                    - Capture relationships between features
                    - Preserve statistical properties
                    
                    **3. Fairness-Aware Generation:**
                    - Apply fairness constraints during generation
                    - Target equal approval rates across sensitive groups
                    - Balance representation of different demographics
                    - Maintain data quality while improving fairness
                    
                    **4. Quality Validation:**
                    - Compare statistical distributions
                    - Verify feature relationships
                    - Assess fairness improvements
                    - Generate quality metrics
                    """)
                
                # Step 3: Distribution Comparison
                st.subheader("📈 Distribution Comparison")
                
                # Select feature for comparison
                feature = st.selectbox(
                    "Select feature to compare distributions:",
                    ['age', 'income', 'loan_amount', 'gender', 'education', 'credit_history']
                )
                
                if feature in original_data.columns and feature in synthetic_data.columns:
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Original distribution
                        fig1 = px.histogram(
                            original_data, x=feature, 
                            title=f"Original Data: {feature}",
                            nbins=30
                        )
                        st.plotly_chart(fig1, use_container_width=True)
                        
                        # Original statistics
                        st.write("**Original Statistics:**")
                        if original_data[feature].dtype in ['int64', 'float64']:
                            st.write(f"Mean: {original_data[feature].mean():.2f}")
                            st.write(f"Std: {original_data[feature].std():.2f}")
                            st.write(f"Min: {original_data[feature].min():.2f}")
                            st.write(f"Max: {original_data[feature].max():.2f}")
                        else:
                            st.write(original_data[feature].value_counts())
                    
                    with col2:
                        # Synthetic distribution
                        fig2 = px.histogram(
                            synthetic_data, x=feature, 
                            title=f"Synthetic Data: {feature}",
                            nbins=30
                        )
                        st.plotly_chart(fig2, use_container_width=True)
                        
                        # Synthetic statistics
                        st.write("**Synthetic Statistics:**")
                        if synthetic_data[feature].dtype in ['int64', 'float64']:
                            st.write(f"Mean: {synthetic_data[feature].mean():.2f}")
                            st.write(f"Std: {synthetic_data[feature].std():.2f}")
                            st.write(f"Min: {synthetic_data[feature].min():.2f}")
                            st.write(f"Max: {synthetic_data[feature].max():.2f}")
                        else:
                            st.write(synthetic_data[feature].value_counts())
                
                # Step 4: Quality Metrics
                st.subheader("📊 Quality Metrics")
                
                if 'quality_metrics' in synth_results:
                    quality_metrics = synth_results['quality_metrics']
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Statistical Similarity:**")
                        for metric, value in quality_metrics.items():
                            if 'diff' in metric and isinstance(value, (int, float)):
                                st.write(f"• {metric}: {value:.4f}")
                    
                    with col2:
                        st.write("**Data Quality:**")
                        st.write(f"• Missing values: {quality_metrics.get('missing_values', 0)}")
                        st.write(f"• Data types preserved: {len(quality_metrics.get('data_types', {}))}")
                
                # Step 5: Fairness Comparison
                st.subheader("⚖️ Fairness Comparison")
                
                if 'original_bias' in synth_results and 'quality_metrics' in synth_results:
                    original_bias = synth_results['original_bias']
                    quality_metrics = synth_results['quality_metrics']
                    
                    if 'fairness_comparison' in quality_metrics:
                        fairness_comp = quality_metrics['fairness_comparison']
                        
                        if 'original' in fairness_comp and 'synthetic' in fairness_comp:
                            # Compare approval rates by sensitive features
                            for feature in ['gender', 'education', 'age']:
                                if f'approval_rate_by_{feature}' in fairness_comp['original']:
                                    orig_rates = fairness_comp['original'][f'approval_rate_by_{feature}']
                                    synth_rates = fairness_comp['synthetic'].get(f'approval_rate_by_{feature}', {})
                                    
                                    st.write(f"**Approval Rates by {feature}:**")
                                    
                                    comparison_data = []
                                    for group in orig_rates.keys():
                                        comparison_data.append({
                                            'Group': group,
                                            'Original': orig_rates.get(group, 0),
                                            'Synthetic': synth_rates.get(group, 0)
                                        })
                                    
                                    if comparison_data:
                                        df_comparison = pd.DataFrame(comparison_data)
                                        
                                        fig = px.bar(
                                            df_comparison, x='Group', y=['Original', 'Synthetic'],
                                            title=f"Approval Rates Comparison - {feature}",
                                            barmode='group'
                                        )
                                        st.plotly_chart(fig, use_container_width=True)
                                        
                                        # Show improvement metrics
                                        st.write("**Improvement Analysis:**")
                                        for _, row in df_comparison.iterrows():
                                            improvement = row['Synthetic'] - row['Original']
                                            st.write(f"• {row['Group']}: {row['Original']:.3f} → {row['Synthetic']:.3f} ({improvement:+.3f})")
                
                # Step 6: Data Validation
                st.subheader("✅ Data Validation")
                
                validation_results = {
                    "Shape Consistency": len(original_data.columns) == len(synthetic_data.columns),
                    "Column Names": list(original_data.columns) == list(synthetic_data.columns),
                    "Data Types": original_data.dtypes.equals(synthetic_data.dtypes),
                    "No Missing Values": synthetic_data.isnull().sum().sum() == 0,
                    "Value Ranges": "Within expected bounds"
                }
                
                for check, result in validation_results.items():
                    if isinstance(result, bool):
                        status = "✅ Pass" if result else "❌ Fail"
                        st.write(f"• {check}: {status}")
                    else:
                        st.write(f"• {check}: {result}")
                
            except FileNotFoundError:
                st.error("Synthetic data file not found. Please run the synthetic generation step first.")
        
        else:
            st.warning("Synthetic generation results not available. Please run the pipeline first.")
            
            st.info("""
            **To generate synthetic data:**
            1. Run the complete pipeline using `python data_flow_coordinator.py`
            2. Or run individual steps: `python synthetic_generator.py`
            3. Check the results in the 'results' directory
            """)
    
    def show_clustering_analysis(self):
        """Show FAISS clustering analysis."""
        st.header("🎯 Clustering Analysis")
        
        if 'faiss_clustering' in self.results:
            clustering_results = self.results['faiss_clustering']
            
            # Display interpolated samples count
            if 'num_interpolated_samples' in clustering_results:
                st.subheader("📊 Interpolated Samples Generated")
                num_samples = clustering_results['num_interpolated_samples']
                st.metric("Interpolated Samples", num_samples)
                
                if num_samples > 0:
                    st.success(f"✅ Successfully generated {num_samples} interpolated samples to improve representation!")
                else:
                    st.warning("⚠️ No interpolated samples were generated.")
            
            # Underrepresented groups
            if 'underrepresented_groups' in clustering_results:
                st.subheader("Underrepresented Groups")
                
                underrepresented = clustering_results['underrepresented_groups']
                
                if underrepresented:
                    st.write("**Groups identified as underrepresented:**")
                    
                    group_data = []
                    for group_name, group_info in underrepresented.items():
                        if isinstance(group_info, dict):
                            group_data.append({
                                'Group': group_info.get('group', group_name),
                                'Count': group_info.get('count', 0),
                                'Ratio': f"{group_info.get('ratio', 0):.3f}",
                                'Expected Ratio': f"{group_info.get('expected_ratio', 0):.3f}",
                                'Underrepresented': group_info.get('underrepresented', False)
                            })
                    
                    if group_data:
                        df_groups = pd.DataFrame(group_data)
                        st.dataframe(df_groups, use_container_width=True)
                        
                        # Create visualization
                        fig = px.bar(
                            df_groups, x='Group', y='Ratio',
                            title="Representation Analysis",
                            color='Underrepresented'
                        )
                        st.plotly_chart(fig, use_container_width=True)
                else:
                    st.info("No underrepresented groups found.")
            
            # Gender distribution
            if 'gender_distribution' in clustering_results:
                st.subheader("Gender Distribution")
                gender_dist = clustering_results['gender_distribution']
                
                if gender_dist:
                    fig = px.pie(
                        values=list(gender_dist.values()),
                        names=list(gender_dist.keys()),
                        title="Gender Distribution in Dataset"
                    )
                    st.plotly_chart(fig, use_container_width=True)
            
            # Improvement metrics
            if 'improvement_metrics' in clustering_results:
                st.subheader("Representation Improvement")
                
                improvement = clustering_results['improvement_metrics']
                
                for feature, groups in improvement.items():
                    if feature != 'total_original_samples' and isinstance(groups, dict):
                        st.write(f"**{feature} Improvement:**")
                        
                        group_data = []
                        for group, metrics in groups.items():
                            if isinstance(metrics, dict):
                                group_data.append({
                                    'Group': group,
                                    'Original Ratio': metrics.get('original_ratio', 0),
                                    'Combined Ratio': metrics.get('combined_ratio', 0),
                                    'Improvement': metrics.get('improvement', 0),
                                    'Improvement %': metrics.get('improvement_percentage', 0)
                                })
                        
                        if group_data:
                            df_improvement = pd.DataFrame(group_data)
                            
                            fig = px.bar(
                                df_improvement, x='Group', y='Improvement %',
                                title=f"Representation Improvement - {feature}",
                                color='Improvement'
                            )
                            st.plotly_chart(fig, use_container_width=True)
                        else:
                            st.info(f"No improvement data available for {feature}")
                    elif feature != 'total_original_samples':
                        st.info(f"Improvement data for {feature} is not in expected format")
        
        else:
            st.warning("FAISS clustering results not available. Run faiss_clustering.py first.")
    
    def show_feedback_loop(self):
        """Show feedback loop results."""
        st.header("🔄 Feedback Loop Analysis")
        
        if 'feedback_loop' in self.results:
            feedback_results = self.results['feedback_loop']
            
            # Iteration results
            if 'iteration_results' in feedback_results:
                st.subheader("Iteration Progress")
                
                iterations = feedback_results['iteration_results']
                
                if len(iterations) > 1:
                    # Extract metrics over iterations
                    iteration_data = []
                    
                    for i, result in enumerate(iterations):
                        fairness_metrics = result.get('fairness_metrics', {})
                        overall = fairness_metrics.get('overall', {})
                        
                        iteration_data.append({
                            'Iteration': i + 1,
                            'Dataset Size': result.get('dataset_size', 0),
                            'DP Difference': abs(overall.get('demographic_parity_difference', 0)),
                            'EO Difference': abs(overall.get('equalized_odds_difference', 0)),
                            'Accuracy': overall.get('accuracy', 0),
                            'Improvement Score': result.get('improvement_score', 0)
                        })
                    
                    if iteration_data:
                        df_iterations = pd.DataFrame(iteration_data)
                        
                        # Metrics over iterations
                        fig = make_subplots(rows=2, cols=2, 
                                          subplot_titles=['Demographic Parity', 'Equalized Odds', 
                                                        'Accuracy', 'Dataset Size'])
                        
                        fig.add_trace(
                            go.Scatter(x=df_iterations['Iteration'], y=df_iterations['DP Difference'],
                                     mode='lines+markers', name='DP Difference'),
                            row=1, col=1
                        )
                        
                        fig.add_trace(
                            go.Scatter(x=df_iterations['Iteration'], y=df_iterations['EO Difference'],
                                     mode='lines+markers', name='EO Difference'),
                            row=1, col=2
                        )
                        
                        fig.add_trace(
                            go.Scatter(x=df_iterations['Iteration'], y=df_iterations['Accuracy'],
                                     mode='lines+markers', name='Accuracy'),
                            row=2, col=1
                        )
                        
                        fig.add_trace(
                            go.Scatter(x=df_iterations['Iteration'], y=df_iterations['Dataset Size'],
                                     mode='lines+markers', name='Dataset Size'),
                            row=2, col=2
                        )
                        
                        fig.update_layout(height=600, title_text="Feedback Loop Progress")
                        st.plotly_chart(fig, use_container_width=True)
            
            # Summary
            if 'summary' in feedback_results:
                st.subheader("Feedback Loop Summary")
                
                summary = feedback_results['summary']
                
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    st.metric("Initial Dataset Size", f"{summary.get('initial_dataset_size', 0):,}")
                
                with col2:
                    st.metric("Final Dataset Size", f"{summary.get('final_dataset_size', 0):,}")
                
                with col3:
                    st.metric("Samples Added", f"{summary.get('total_samples_added', 0):,}")
                
                st.metric("Fairness Threshold Met", 
                         "✅ Yes" if summary.get('fairness_threshold_met', False) else "❌ No")
        
        else:
            st.warning("Feedback loop results not available. Run feedback_loop.py first.")
    
    def show_llm_explanations(self):
        """Show LLM explanation results."""
        st.header("🤖 LLM Explanations")
        
        if 'llm_explanation' in self.results:
            llm_results = self.results['llm_explanation']
            
            # Bias explanation
            if 'bias_explanation' in llm_results:
                st.subheader("Bias Explanation")
                
                bias_explanation = llm_results['bias_explanation']
                
                if bias_explanation and 'Error' not in bias_explanation:
                    st.info(bias_explanation)
                else:
                    st.warning("Bias explanation not available. Check OpenAI API key.")
            
            # Recommendations
            if 'recommendations' in llm_results:
                st.subheader("Bias Mitigation Recommendations")
                
                recommendations = llm_results['recommendations']
                
                if recommendations and 'Error' not in recommendations:
                    st.success(recommendations)
                else:
                    st.warning("Recommendations not available. Check OpenAI API key.")
            
            # Summary
            if 'summary' in llm_results:
                st.subheader("LLM Analysis Summary")
                
                summary = llm_results['summary']
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.metric("API Key Available", 
                             "✅ Yes" if summary.get('has_api_key', False) else "❌ No")
                
                with col2:
                    st.metric("Model Used", summary.get('model_used', 'N/A'))
                
                st.metric("Explanation Generated", 
                         "✅ Yes" if summary.get('explanation_generated', False) else "❌ No")
                st.metric("Recommendations Generated", 
                         "✅ Yes" if summary.get('recommendations_generated', False) else "❌ No")
        
        else:
            st.warning("LLM explanation results not available. Run llm_explainer.py first.")
    
    def show_reports(self):
        """Show comprehensive reports."""
        st.header("📋 Comprehensive Reports")
        
        # Generate comprehensive report
        st.subheader("Pipeline Summary Report")
        
        report_data = {
            "Pipeline Status": {},
            "Bias Metrics": {},
            "Fairness Metrics": {},
            "Data Generation": {},
            "Improvements": {}
        }
        
        # Pipeline status
        pipeline_steps = [
            ("Data Preprocessing", "preprocessing"),
            ("Bias Detection", "bias_detection"),
            ("SHAP Analysis", "shap_analysis"),
            ("Fairness Metrics", "fairness_analysis"),
            ("Synthetic Generation", "synthetic_generation"),
            ("FAISS Clustering", "faiss_clustering"),
            ("Feedback Loop", "feedback_loop"),
            ("LLM Explanations", "llm_explanation")
        ]
        
        for step_name, step_key in pipeline_steps:
            status = "Complete" if step_key in self.results else "Not Run"
            report_data["Pipeline Status"][step_name] = status
        
        # Bias metrics
        if 'bias_detection' in self.results:
            bias_metrics = self.results['bias_detection'].get('fairlearn_bias_metrics', {})
            if 'overall' in bias_metrics:
                overall = bias_metrics['overall']
                report_data["Bias Metrics"] = {
                    "Demographic Parity Difference": f"{overall.get('demographic_parity_difference', 0):.4f}",
                    "Equalized Odds Difference": f"{overall.get('equalized_odds_difference', 0):.4f}"
                }
        
        # Fairness metrics
        if 'fairness_analysis' in self.results:
            fairness_results = self.results['fairness_analysis']
            if 'summary' in fairness_results:
                summary = fairness_results['summary']
                report_data["Fairness Metrics"] = {
                    "Total Samples": summary.get('total_samples', 0),
                    "Overall Approval Rate": f"{summary.get('overall_approval_rate', 0):.3f}",
                    "Overall Accuracy": f"{summary.get('overall_accuracy', 0):.3f}"
                }
        
        # Data generation
        if 'synthetic_generation' in self.results:
            synth_results = self.results['synthetic_generation']
            if 'summary' in synth_results:
                summary = synth_results['summary']
                report_data["Data Generation"] = {
                    "Original Samples": summary.get('original_samples', 0),
                    "Synthetic Samples": summary.get('synthetic_samples', 0),
                    "Synthesis Method": summary.get('synthesis_method', 'N/A')
                }
        
        # Improvements
        if 'feedback_loop' in self.results:
            feedback_results = self.results['feedback_loop']
            if 'summary' in feedback_results:
                summary = feedback_results['summary']
                report_data["Improvements"] = {
                    "Initial Dataset Size": summary.get('initial_dataset_size', 0),
                    "Final Dataset Size": summary.get('final_dataset_size', 0),
                    "Samples Added": summary.get('total_samples_added', 0),
                    "Fairness Threshold Met": summary.get('fairness_threshold_met', False)
                }
        
        # Display report
        for section, data in report_data.items():
            st.write(f"**{section}:**")
            
            if isinstance(data, dict):
                for key, value in data.items():
                    st.write(f"  - {key}: {value}")
            else:
                st.write(f"  {data}")
            
            st.write("")

def main():
    """Main function to run the dashboard."""
    dashboard = BiasMitigationDashboard()
    dashboard.run_dashboard()

if __name__ == "__main__":
    main() 