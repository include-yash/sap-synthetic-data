# Bias Mitigation Pipeline - Unified Runner

This unified pipeline orchestrates all bias mitigation steps and launches a dynamic dashboard.

## 🚀 Quick Start

### 1. Generate Biased Data
```bash
python generate_biased_data.py
```

### 2. Run Complete Pipeline
```bash
python run_pipeline.py --data-path data/biased_loan_data.csv
```

### 3. Run Pipeline Without Dashboard
```bash
python run_pipeline.py --data-path data/biased_loan_data.csv --skip-dashboard
```

### 4. Run Pipeline Without Feedback Loop
```bash
python run_pipeline.py --data-path data/biased_loan_data.csv --no-feedback-loop
```

## 📋 Pipeline Steps

The unified pipeline runs the following steps in order:

1. **Data Preprocessing** - Load, clean, encode, and analyze bias patterns
2. **Bias Detection** - Train baseline models and detect bias using SHAP and Fairlearn
3. **SHAP Analysis** - Detailed SHAP analysis for feature impact and bias explanation
4. **Fairness Metrics** - Comprehensive fairness evaluation using Fairlearn metrics
5. **Synthetic Generation** - Generate de-biased synthetic data using SDV/CTGAN
6. **FAISS Clustering** - Identify underrepresented profiles via FAISS clustering
7. **Feedback Loop** - Run fairness improvement loop (optional)
8. **LLM Explanation** - Generate human-readable explanations using OpenAI API
9. **Dashboard Launch** - Launch dynamic Streamlit dashboard

## 🎯 Features

- **Unified Execution**: All steps run automatically in the correct order
- **Dynamic Dashboard**: Interactive Streamlit dashboard with all results
- **Comprehensive Logging**: Detailed progress logging with timestamps
- **Error Handling**: Robust error handling with informative messages
- **Configurable**: Options to skip steps or customize behavior
- **Results Persistence**: All results saved to JSON files for dashboard access

## 📊 Dashboard Features

The dynamic dashboard includes:

- **Overview**: Pipeline summary and key metrics
- **Data Analysis**: Exploratory data analysis and bias patterns
- **Bias Detection**: Model performance and bias analysis
- **SHAP Analysis**: Feature importance and individual predictions
- **Fairness Metrics**: Comprehensive fairness evaluation
- **Synthetic Data**: Generated data quality and bias comparison
- **Clustering Analysis**: Underrepresented profile identification
- **Feedback Loop**: Continuous improvement results
- **LLM Explanations**: Human-readable bias explanations

## 🔧 Command Line Options

```bash
python run_pipeline.py [OPTIONS]

Options:
  --data-path PATH        Path to biased CSV file
  --no-feedback-loop      Disable feedback loop
  --dashboard-port PORT   Port for Streamlit dashboard (default: 8501)
  --skip-dashboard        Skip launching dashboard
  -h, --help             Show help message
```

## 📁 Output Structure

```
bias_mitigation_pipeline/
├── results/
│   ├── preprocessing_results.json
│   ├── bias_detection_results.json
│   ├── shap_analysis_results.json
│   ├── fairness_analysis_results.json
│   ├── synthetic_generation_results.json
│   ├── faiss_clustering_results.json
│   ├── feedback_loop_results.json
│   ├── llm_explanation_results.json
│   └── synthetic_data.csv
├── plots/
│   ├── gender_bias_analysis.png
│   ├── age_bias_analysis.png
│   └── ... (other visualization files)
├── models/
│   └── baseline_model.pkl
└── pipeline.log
```

## 🛠️ Requirements

Make sure you have all required dependencies installed:

```bash
pip install -r requirements.txt
```

## 🔍 Monitoring

- **Logs**: Check `pipeline.log` for detailed execution logs
- **Progress**: Real-time progress indicators in console
- **Results**: All results saved to JSON files for analysis
- **Dashboard**: Interactive visualization of all results

## 🚨 Troubleshooting

### Common Issues:

1. **Import Errors**: Make sure you're in the correct directory
2. **Missing Dependencies**: Install all requirements from `requirements.txt`
3. **API Key Issues**: Set `OPENAI_API_KEY` environment variable for LLM explanations
4. **Port Conflicts**: Use `--dashboard-port` to specify different port
5. **Memory Issues**: Reduce sample sizes in individual modules if needed

### Debug Mode:

For detailed debugging, check the log file:
```bash
tail -f pipeline.log
```

## 🎉 Success Indicators

When the pipeline runs successfully, you should see:

- ✅ All 8 steps completed with success messages
- 📊 Dashboard accessible at `http://localhost:8501`
- 📁 Results saved in `results/` directory
- 📈 Plots generated in `plots/` directory
- 🤖 Models saved in `models/` directory

## 🔄 Customization

You can customize the pipeline by:

1. **Modifying individual modules**: Edit the specific `.py` files
2. **Adjusting parameters**: Modify parameters in each step method
3. **Adding new steps**: Extend the `BiasMitigationPipeline` class
4. **Customizing dashboard**: Modify `streamlit_dashboard.py`

## 📞 Support

For issues or questions:
1. Check the log file for error details
2. Verify all dependencies are installed
3. Ensure data file exists and is properly formatted
4. Check API keys for LLM functionality 