# Quick Start Guide - Advanced Autonomous Data Analysis Agent

## Installation

```bash
cd "C:\Users\Admin\OneDrive\Desktop\ANALYSIS AGENT"
pip install -r requirements.txt
```

## Basic Usage

### 1. Generate Sample Data (Optional)
```bash
python generate_sample_data.py
```

### 2. Run Analysis

```bash
# Basic analysis
python main.py sample_customer_data.csv

# With target variable for ML recommendations
python main.py sample_customer_data.csv --target churned

# Force full dataset load (disable ScaleDown)
python main.py data.csv --force-full

# Quiet mode (minimal console output)
python main.py data.csv --quiet
```

## Supported File Formats

- **CSV** (`.csv`) - Automatic delimiter detection
- **Parquet** (`.parquet`) - Efficient columnar format
- **SQLite** (`.db`, `.sqlite`, `.sqlite3`) - Database files

## Output Locations

After running analysis, check:

- **HTML Report**: `outputs/reports/analysis_report_YYYYMMDD_HHMMSS.html`
- **JSON Report**: `outputs/reports/analysis_report_YYYYMMDD_HHMMSS.json`
- **Charts**: `outputs/charts/*.png`
- **Logs**: `outputs/analysis.log`

## What You Get

### 1. Executive Summary
High-level findings and recommendations for stakeholders

### 2. Data Profile
- Dataset size and memory usage
- Data quality issues
- Missing values analysis
- Distribution characteristics

### 3. Visualizations
- Correlation heatmaps
- Distribution plots
- Box plots for outliers
- Time series (if datetime columns exist)
- Scatter plots for relationships

### 4. Anomaly Detection
- Z-score outliers
- Isolation Forest anomalies
- Detailed explanations

### 5. Feature Engineering Suggestions
- Datetime feature extraction
- Log transformations for skewed data
- Binning recommendations
- Interaction features
- Encoding strategies

### 6. Model Recommendations
Top 3 models based on your data:
- Problem type detection (classification/regression)
- Model scoring and reasoning
- Hyperparameter suggestions

## Example Output

```
================================================================================
ANALYSIS COMPLETE!
================================================================================

Reports generated:
  📄 HTML: outputs/reports/analysis_report_20260201_200530.html
  📄 JSON: outputs/reports/analysis_report_20260201_200530.json

📊 Charts saved in: outputs/charts
📝 Logs saved in: outputs/analysis.log
```

## Configuration

Edit `config.py` to customize:

- **ScaleDown thresholds** (when to sample large datasets)
- **Sample sizes** (how many rows to analyze)
- **Anomaly detection thresholds**
- **Visualization settings**
- **Model preferences**

## Troubleshooting

### Missing Dependencies
```bash
pip install -r requirements.txt
```

### File Not Found
Ensure the file path is correct and the file exists

### Memory Issues
Use `--force-full` flag carefully with large datasets, or adjust `sample_size` in `config.py`

## Advanced Usage

### Programmatic Access

```python
from main import DataAnalysisAgent

# Create agent
agent = DataAnalysisAgent(verbose=True)

# Run analysis
results = agent.analyze(
    file_path="data.csv",
    target_column="target_variable"
)

# Access results
print(results["executive_summary"])
print(results["model_recommendations"])
```

## Need Help?

Check the comprehensive documentation:
- [README.md](file:///C:/Users/Admin/OneDrive/Desktop/ANALYSIS%20AGENT/README.md) - Full documentation
- [walkthrough.md](file:///C:/Users/Admin/.gemini/antigravity/brain/ba2eddfd-835a-4f6c-bc92-6bdfc8f38567/walkthrough.md) - Detailed walkthrough
