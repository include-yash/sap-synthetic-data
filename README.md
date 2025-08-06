# Bias Mitigation Pipeline

A comprehensive, production-ready pipeline for bias detection, explanation, correction, and visualization in tabular data, specifically designed for loan approval systems.

## 🎯 Project Overview

This pipeline implements an end-to-end fairness analysis and mitigation system for loan approval data, featuring:

- **Bias Detection**: Using SHAP and Fairlearn for comprehensive bias analysis
- **LLM Explanations**: Human-readable explanations of bias findings via OpenAI API
- **Synthetic Data Generation**: De-biased data generation using SDV/CTGAN
- **FAISS Clustering**: Finding underrepresented profiles and fair interpolation
- **Feedback Loop**: Continuous improvement through auto-evaluation
- **Interactive Dashboard**: Streamlit-based visualization and reporting

## 📊 Dataset Description

The pipeline works with loan approval data containing the following features:

- `age`: numeric (18-80)
- `income`: numeric ($20K-$200K)
- `credit_history`: categorical (`Good`, `Poor`, `Excellent`)
- `loan_amount`: numeric ($5K-$500K)
- `gender`: categorical (`Male`, `Female`)
- `education`: categorical (`HS`, `Bachelor`, `Master`)
- `education_num`: numeric (9, 13, 16)
- `loan_status`: target label (`Approved`, `Rejected`)

## 🏗️ Architecture

```
bias_mitigation_pipeline/
├── 📄 eda_preprocessing.py      # Data exploration and preprocessing
├── 📄 bias_detection.py         # SHAP and Fairlearn bias detection
├── 📄 shap_explain.py          # Detailed SHAP analysis and visualization
├── 📄 fairlearn_metrics.py     # Comprehensive fairness evaluation
├── 📄 llm_explainer.py         # OpenAI-powered bias explanations
├── 📄 synthetic_generator.py    # SDV/CTGAN synthetic data generation
├── 📄 faiss_clustering.py      # FAISS-based clustering and interpolation
├── 📄 feedback_loop.py         # Auto-evaluation and continuous improvement
├── 📄 streamlit_dashboard.py   # Interactive visualization dashboard
├── 📄 utils.py                 # Helper functions and utilities
├── 📄 requirements.txt         # All dependencies
└── 📄 README.md               # This file
```

## 🚀 Quick Start

### 1. Installation

```bash
# Clone the repository
git clone <repository-url>
cd bias_mitigation_pipeline

# Install dependencies
pip install -r requirements.txt

# Set up OpenAI API key (optional, for LLM explanations)
export OPENAI_API_KEY="your-api-key-here"
```

### 2. Run the Complete Pipeline

```bash
# Step 1: Data preprocessing and exploration
python eda_preprocessing.py

# Step 2: Bias detection using SHAP and Fairlearn
python bias_detection.py

# Step 3: Detailed SHAP analysis
python shap_explain.py

# Step 4: Fairness metrics evaluation
python fairlearn_metrics.py

# Step 5: LLM-powered bias explanations
python llm_explainer.py

# Step 6: Synthetic data generation
python synthetic_generator.py

# Step 7: FAISS clustering for underrepresented groups
python faiss_clustering.py

# Step 8: Feedback loop for continuous improvement
python feedback_loop.py

# Step 9: Launch interactive dashboard
streamlit run streamlit_dashboard.py
```

## 📋 Detailed Module Descriptions

### 1. EDA & Preprocessing (`eda_preprocessing.py`)

**Purpose**: Data loading, cleaning, encoding, and initial bias analysis.

**Key Features**:
- Synthetic data generation with inherent bias
- Comprehensive data cleaning and preprocessing
- Initial bias pattern analysis
- Feature encoding and normalization
- Train/test split with stratification

**Output**: Preprocessed data, bias statistics, and visualization plots.

### 2. Bias Detection (`bias_detection.py`)

**Purpose**: Train baseline models and detect bias using multiple techniques.

**Key Features**:
- Random Forest and Logistic Regression baseline models
- SHAP-based bias analysis
- Fairlearn bias metrics calculation
- Fairlearn model training (ThresholdOptimizer, ExponentiatedGradient)
- Comprehensive model evaluation

**Output**: Trained models, bias metrics, and SHAP explainers.

### 3. SHAP Analysis (`shap_explain.py`)

**Purpose**: Detailed feature impact analysis and bias explanation.

**Key Features**:
- SHAP value computation and analysis
- Feature importance ranking
- Sensitive feature bias analysis
- Individual prediction explanations
- Group comparison analysis
- Comprehensive visualization plots

**Output**: SHAP analysis results and detailed bias reports.

### 4. Fairness Metrics (`fairlearn_metrics.py`)

**Purpose**: Comprehensive fairness evaluation using Fairlearn.

**Key Features**:
- Demographic parity and equalized odds calculations
- Basic fairness metrics (selection rate, TPR, FPR, etc.)
- Bias pattern analysis across sensitive features
- Fairness visualization plots
- Comprehensive fairness reporting

**Output**: Detailed fairness metrics and bias analysis reports.

### 5. LLM Explainer (`llm_explainer.py`)

**Purpose**: Generate human-readable explanations of bias findings.

**Key Features**:
- OpenAI API integration for natural language explanations
- Bias explanation generation
- Mitigation recommendations
- Individual case explanations
- Comprehensive fairness reports

**Output**: Human-readable bias explanations and recommendations.

### 6. Synthetic Data Generator (`synthetic_generator.py`)

**Purpose**: Generate de-biased synthetic data using SDV/CTGAN.

**Key Features**:
- CTGAN, Gaussian Copula, and Copula synthesis methods
- Fairness-constrained data generation
- Quality evaluation and comparison
- Fairness correction algorithms
- Comprehensive visualization

**Output**: Synthetic datasets and quality evaluation reports.

### 7. FAISS Clustering (`faiss_clustering.py`)

**Purpose**: Find underrepresented profiles and interpolate fairly.

**Key Features**:
- FAISS-based similarity search
- Underrepresented group identification
- Fair interpolation algorithms
- Representation improvement evaluation
- Feature space visualization

**Output**: Interpolated data and representation improvement metrics.

### 8. Feedback Loop (`feedback_loop.py`)

**Purpose**: Auto-evaluate fairness and continuously improve.

**Key Features**:
- Continuous fairness evaluation
- Automatic data generation for problematic groups
- Improvement tracking
- Convergence detection
- Comprehensive progress visualization

**Output**: Improved datasets and convergence reports.

### 9. Streamlit Dashboard (`streamlit_dashboard.py`)

**Purpose**: Interactive visualization and reporting.

**Key Features**:
- Multi-page interactive dashboard
- Real-time data visualization
- Bias metrics display
- Fairness comparison charts
- Comprehensive reporting

**Output**: Interactive web-based dashboard.

## 📈 Key Metrics and Evaluations

### Bias Metrics
- **Demographic Parity Difference**: Measures selection rate differences across groups
- **Equalized Odds Difference**: Measures TPR/FPR differences across groups
- **SHAP Feature Importance**: Quantifies feature impact on predictions
- **Group-wise Approval Rates**: Approval rate disparities across sensitive features

### Fairness Metrics
- **Selection Rate**: Overall positive prediction rate
- **True/False Positive Rates**: Performance across different groups
- **Accuracy**: Overall model performance
- **Representation Ratios**: Data distribution across sensitive features

### Quality Metrics
- **Statistical Similarity**: Comparison of original vs synthetic data distributions
- **Fairness Improvement**: Reduction in bias metrics
- **Data Quality**: Missing values, outliers, and data integrity

## 🎨 Visualization Features

### Interactive Plots
- **Distribution Comparisons**: Original vs synthetic data distributions
- **Bias Heatmaps**: Fairness metrics across sensitive features
- **SHAP Plots**: Feature importance and individual explanations
- **Progress Tracking**: Fairness improvement over iterations
- **Group Analysis**: Performance comparison across demographic groups

### Dashboard Pages
1. **Overview**: Pipeline status and summary metrics
2. **Data Analysis**: Distribution analysis and correlation matrices
3. **Bias Detection**: Bias metrics and model performance
4. **SHAP Analysis**: Feature importance and explanations
5. **Fairness Metrics**: Comprehensive fairness evaluation
6. **Synthetic Data**: Quality comparison and fairness improvement
7. **Clustering Analysis**: Underrepresented group identification
8. **Feedback Loop**: Continuous improvement tracking
9. **LLM Explanations**: Human-readable bias explanations
10. **Reports**: Comprehensive pipeline reports

## 🔧 Configuration

### Environment Variables
```bash
# Set your OpenAI API key for o4-mini-2025-04-16
export OPENAI_API_KEY="your-api-key-here"

# Test the API key configuration
python test_llm.py
```

### API Key Setup for o4-mini-2025-04-16

1. **Get your OpenAI API key**:
   - Visit [OpenAI Platform](https://platform.openai.com/api-keys)
   - Create a new API key
   - Copy the key (starts with `sk-`)

2. **Set the environment variable or .env file**:
   ```bash
   export OPENAI_API_KEY="sk-your-api-key-here"
   ```
   
   Or create a `.env` file:
   ```
   OPENAI_API_KEY=sk-your-api-key-here
   ```

3. **Test the configuration**:
   ```bash
   python test_llm.py
   ```

4. **Run the LLM explainer**:
   ```bash
   python llm_explainer.py
   ```

### Key Parameters
- **Fairness Threshold**: 0.1 (configurable in feedback_loop.py)
- **Max Iterations**: 5 (configurable in feedback_loop.py)
- **Synthetic Samples**: 10,000 (configurable in synthetic_generator.py)
- **SHAP Sample Size**: 1,000 (configurable in shap_explain.py)
- **LLM Model**: o4-mini-2025-04-16 (configurable in llm_explainer.py)

## 📊 Expected Results

### Bias Reduction
- **Demographic Parity Difference**: Target < 0.1
- **Equalized Odds Difference**: Target < 0.1
- **Group-wise Approval Rates**: Within 20% of overall rate

### Data Quality
- **Statistical Similarity**: > 0.8 correlation with original data
- **Missing Values**: 0% in synthetic data
- **Outlier Handling**: Properly capped/removed

### Performance
- **Model Accuracy**: Maintained or improved
- **Fairness**: Significantly improved across all sensitive features
- **Representation**: Balanced across demographic groups

## 🛠️ Troubleshooting

### Common Issues

1. **OpenAI API Errors**
   - Ensure API key is set correctly: `export OPENAI_API_KEY="sk-your-key"`
   - Check API quota and billing for o4-mini-2025-04-16
   - Verify internet connectivity
   - Test with: `python test_llm.py`

2. **o4-mini-2025-04-16 Specific Issues**
   - Model not available: Ensure you have access to o4-mini-2025-04-16
   - Rate limiting: Check your OpenAI account limits
   - Parameter errors: This model has specific parameter requirements (no max_tokens, temperature)
   - Cost optimization: o4-mini models are generally more cost-effective

3. **Memory Issues**
   - Reduce SHAP sample size
   - Use smaller synthetic dataset
   - Increase system memory

4. **FAISS Installation Issues**
   - Install faiss-cpu for CPU-only systems
   - Use conda for GPU support: `conda install -c conda-forge faiss-gpu`

5. **Fairlearn Compatibility**
   - Ensure compatible versions of scikit-learn and fairlearn
   - Update to latest fairlearn version

### Performance Optimization

1. **Large Datasets**
   - Use sampling for SHAP analysis
   - Reduce synthetic data size
   - Use GPU acceleration where available

2. **Memory Management**
   - Clear variables between steps
   - Use generators for large data processing
   - Monitor memory usage

## 🤝 Contributing

### Development Setup
```bash
# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install development dependencies
pip install -r requirements.txt
pip install black flake8 pytest

# Run tests
pytest tests/

# Format code
black .
```

### Code Style
- Follow PEP 8 guidelines
- Use type hints
- Add comprehensive docstrings
- Include error handling

## 📚 References

### Papers and Research
- [SHAP: A Unified Approach to Interpreting Model Predictions](https://arxiv.org/abs/1705.07874)
- [Fairlearn: A toolkit for assessing and improving fairness in machine learning](https://arxiv.org/abs/2008.07433)
- [CTGAN: Conditional Tabular GANs for Tabular Data Synthesis](https://arxiv.org/abs/1907.00503)
- [FAISS: A library for efficient similarity search](https://arxiv.org/abs/1702.08734)

### Libraries and Tools
- [Fairlearn](https://fairlearn.org/)
- [SHAP](https://shap.readthedocs.io/)
- [SDV](https://sdv.dev/)
- [FAISS](https://github.com/facebookresearch/faiss)
- [Streamlit](https://streamlit.io/)

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- Fairlearn team for comprehensive fairness tools
- SHAP developers for explainable AI capabilities
- SDV team for synthetic data generation
- FAISS developers for efficient similarity search
- Streamlit team for interactive dashboard capabilities

---

**Note**: This pipeline is designed for educational and research purposes. For production use, ensure proper validation, testing, and compliance with relevant regulations and ethical guidelines. 