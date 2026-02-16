"""
Configuration settings for the Advanced Autonomous Data Analysis Agent
"""
import os
from pathlib import Path

# Project Paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "outputs"
REPORTS_DIR = OUTPUT_DIR / "reports"
CHARTS_DIR = OUTPUT_DIR / "charts"
TEMP_DIR = OUTPUT_DIR / "temp"

# Create directories if they don't exist
for directory in [OUTPUT_DIR, REPORTS_DIR, CHARTS_DIR, TEMP_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

# ScaleDown Settings
SCALEDOWN_CONFIG = {
    "large_file_threshold": 100_000,  # Rows - trigger ScaleDown for datasets larger than this
    "sample_size": 50_000,  # Number of rows to sample for large datasets
    "chunk_size": 10_000,  # Rows per chunk for processing
    "memory_limit_mb": 500,  # Maximum memory usage for data loading
    "enable_sampling": True,  # Enable intelligent sampling
    "stratified_sampling": True,  # Use stratified sampling when target variable exists
}

# Profiler Settings
PROFILER_CONFIG = {
    "missing_threshold": 0.05,  # Flag columns with >5% missing values
    "cardinality_threshold": 50,  # Threshold for high cardinality detection
    "correlation_threshold": 0.7,  # Flag high correlations
    "skewness_threshold": 1.0,  # Flag highly skewed distributions
}

# Visualizer Settings
VISUALIZER_CONFIG = {
    "figure_size": (12, 8),
    "dpi": 100,
    "style": "whitegrid",
    "color_palette": "husl",
    "max_categories": 20,  # Maximum categories to show in categorical plots
    "save_format": "png",
    "plotly_template": "plotly_white",
}

# Anomaly Detection Settings
ANOMALY_CONFIG = {
    "zscore_threshold": 3.0,  # Z-score threshold for outlier detection
    "isolation_forest_contamination": 0.1,  # Expected proportion of outliers
    "isolation_forest_estimators": 100,
    "min_samples_for_isolation_forest": 1000,
}

# Feature Engineering Settings
FEATURE_ENGINEERING_CONFIG = {
    "log_transform_skew_threshold": 1.0,  # Apply log transform if skewness > this
    "binning_num_bins": 5,  # Default number of bins for continuous variables
    "interaction_top_n": 5,  # Create interactions for top N correlated features
    "date_features": ["year", "month", "day", "dayofweek", "quarter", "is_weekend"],
}

# Auto-ML Settings
AUTOML_CONFIG = {
    "classification_models": [
        "XGBoost",
        "Random Forest",
        "LightGBM",
        "Logistic Regression",
        "Gradient Boosting"
    ],
    "regression_models": [
        "XGBoost",
        "Random Forest",
        "LightGBM",
        "Linear Regression",
        "Ridge Regression"
    ],
    "top_n_recommendations": 3,
    "small_dataset_threshold": 1000,  # Rows
    "large_dataset_threshold": 100_000,  # Rows
}

# Report Settings
REPORT_CONFIG = {
    "include_executive_summary": True,
    "include_visualizations": True,
    "include_next_steps": True,
    "output_formats": ["html", "json"],
    "max_insights": 10,
}

# Logging Settings
LOGGING_CONFIG = {
    "level": "INFO",
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "log_file": OUTPUT_DIR / "analysis.log",
}

# API Server Settings
API_CONFIG = {
    "host": "0.0.0.0",
    "port": 8000,
    "reload": True,  # Development only
    "cors_origins": ["http://localhost:3000", "http://127.0.0.1:3000"],
    "upload_max_size_mb": 100,
    "job_timeout_seconds": 600,
}
