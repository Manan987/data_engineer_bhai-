# Installation Troubleshooting Guide

## Issue: Pip Installation Errors

If you encounter network timeouts or file lock errors during `pip install -r requirements.txt`, try these solutions:

### Solution 1: Install Packages Individually (Recommended)

```bash
# Install core packages first (already installed)
pip install pandas numpy scikit-learn matplotlib seaborn

# Install additional packages one by one
pip install plotly
pip install xgboost
pip install lightgbm
pip install pyarrow
pip install sqlalchemy
```

### Solution 2: Use Offline Installation

If you have network issues, download wheels manually:
1. Go to https://pypi.org/
2. Download `.whl` files for your Python version (3.14)
3. Install locally: `pip install path/to/package.whl`

### Solution 3: Skip Optional Packages

The system can work with minimal dependencies. Only these are critical:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

**Optional packages** (for enhanced features):
- `plotly` - Interactive visualizations
- `xgboost` - XGBoost model recommendations
- `lightgbm` - LightGBM model recommendations
- `pyarrow` - Parquet file support
- `sqlalchemy` - SQL database support

### Solution 4: Restart and Retry

Sometimes file locks occur due to other processes:
```bash
# Close all Python processes and terminals
# Then retry:
pip install -r requirements.txt --no-cache-dir
```

### Solution 5: Use Conda (Alternative)

If pip continues to fail:
```bash
conda install pandas numpy scikit-learn matplotlib seaborn plotly
pip install xgboost lightgbm
```

## Verify Installation

Check what's already installed:
```bash
pip list | findstr "pandas numpy scikit-learn matplotlib seaborn"
```

## Run with Minimal Dependencies

The system will work with just the core packages. Some features may be limited:
- Without `plotly`: No interactive charts (static charts still work)
- Without `xgboost/lightgbm`: Fewer model recommendations
- Without `pyarrow`: No Parquet file support (CSV/SQL still work)

## Quick Test

Try running with what's already installed:
```bash
python generate_sample_data.py
python main.py sample_customer_data.csv --target churned
```

If you get import errors, install only the missing packages.
