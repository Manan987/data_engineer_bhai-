# Step-by-Step Installation Guide

## Current Situation
You're experiencing network timeouts when installing packages. This is common with large packages like numpy.

## Solution: Install Packages One at a Time

### Step 1: Check What's Already Installed
```bash
pip show pandas scikit-learn matplotlib seaborn
```

✅ **Good news**: pandas, scikit-learn, matplotlib, and seaborn are already installed!

### Step 2: Install Missing Core Package (numpy)

**Option A: Wait for current installation to complete**
The numpy installation is currently running. It may take 5-10 minutes due to network speed.

**Option B: Cancel and use a faster mirror**
```bash
# Press Ctrl+C to cancel current installation
# Then try with a timeout and retries:
pip install numpy --default-timeout=100 --retries 5
```

**Option C: Download manually (if network keeps failing)**
1. Go to: https://pypi.org/project/numpy/#files
2. Download: `numpy-2.4.2-cp314-cp314-win_amd64.whl`
3. Install locally:
```bash
pip install C:\Users\Admin\Downloads\numpy-2.4.2-cp314-cp314-win_amd64.whl
```

### Step 3: Install Optional Packages (One at a Time)

After numpy is installed, install these individually:

```bash
# For interactive charts (optional)
pip install plotly --no-cache-dir

# For XGBoost model recommendations (optional)
pip install xgboost --no-cache-dir

# For LightGBM model recommendations (optional)  
pip install lightgbm --no-cache-dir

# For Parquet file support (already installed)
# pip install pyarrow

# For SQL database support (already installed)
# pip install sqlalchemy
```

**Note**: If any package fails, you can skip it. The system will work without optional packages.

### Step 4: Test the Installation

Once numpy is installed, test with:

```bash
# Generate sample data
python generate_sample_data.py

# Run basic analysis
python main.py sample_customer_data.csv --target churned
```

## Quick Fix: Use What's Already Installed

If you want to test NOW without waiting for installations:

1. I can modify the code to work with just pandas, scikit-learn, matplotlib, and seaborn
2. This will disable some features but core functionality will work

Would you like me to create a "minimal mode" version that works with current packages?

## Alternative: Use Conda

If pip continues to fail, try conda:
```bash
conda install numpy
conda install plotly xgboost lightgbm
```

## Current Installation Status

✅ pandas - Installed  
✅ scikit-learn - Installed  
✅ matplotlib - Installed  
✅ seaborn - Installed  
✅ pyarrow - Installed  
✅ sqlalchemy - Installed  
⏳ numpy - Installing (in progress)  
❌ plotly - Not installed  
❌ xgboost - Not installed  
❌ lightgbm - Not installed  

## What Works Without Optional Packages

**Without plotly**: 
- ✅ All static visualizations (PNG charts)
- ❌ Interactive HTML charts

**Without xgboost/lightgbm**:
- ✅ Model recommendations (will suggest Random Forest, Linear models)
- ❌ XGBoost and LightGBM specific recommendations

**Without pyarrow** (already installed):
- ✅ CSV and SQL file support
- ❌ Parquet file support

## Recommendation

**Best approach**: Wait for numpy to finish installing (check terminal), then test the system. Install optional packages later if needed.
