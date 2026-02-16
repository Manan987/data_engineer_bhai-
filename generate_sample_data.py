"""
Generate sample dataset for testing the Data Analysis Agent
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set random seed for reproducibility
np.random.seed(42)

# Generate sample data
n_rows = 5000

# Create sample dataset
data = {
    # Numeric features
    'customer_id': range(1, n_rows + 1),
    'age': np.random.randint(18, 80, n_rows),
    'income': np.random.lognormal(10.5, 0.5, n_rows),  # Skewed distribution
    'credit_score': np.random.normal(700, 100, n_rows),
    'purchase_amount': np.random.gamma(2, 50, n_rows),
    'num_purchases': np.random.poisson(5, n_rows),
    
    # Categorical features
    'gender': np.random.choice(['Male', 'Female', 'Other'], n_rows, p=[0.48, 0.48, 0.04]),
    'region': np.random.choice(['North', 'South', 'East', 'West'], n_rows),
    'customer_segment': np.random.choice(['Premium', 'Standard', 'Basic'], n_rows, p=[0.2, 0.5, 0.3]),
    'product_category': np.random.choice(['Electronics', 'Clothing', 'Food', 'Books', 'Home'], n_rows),
    
    # Datetime feature
    'signup_date': [datetime.now() - timedelta(days=np.random.randint(1, 1000)) for _ in range(n_rows)],
    
    # Target variable (for supervised learning)
    'churned': np.random.choice([0, 1], n_rows, p=[0.8, 0.2]),
}

# Create DataFrame
df = pd.DataFrame(data)

# Add some correlations
df['purchase_amount'] = df['purchase_amount'] + df['income'] * 0.001  # Correlate with income
df['credit_score'] = df['credit_score'] + df['age'] * 2  # Correlate with age

# Add missing values
missing_indices = np.random.choice(df.index, size=int(n_rows * 0.05), replace=False)
df.loc[missing_indices, 'income'] = np.nan

missing_indices = np.random.choice(df.index, size=int(n_rows * 0.02), replace=False)
df.loc[missing_indices, 'credit_score'] = np.nan

# Add some outliers
outlier_indices = np.random.choice(df.index, size=50, replace=False)
df.loc[outlier_indices, 'purchase_amount'] = df['purchase_amount'].max() * 5

# Save to CSV
output_path = 'sample_customer_data.csv'
df.to_csv(output_path, index=False)

print(f"✅ Sample dataset created: {output_path}")
print(f"   Rows: {len(df):,}")
print(f"   Columns: {len(df.columns)}")
print(f"   Size: {df.memory_usage(deep=True).sum() / 1024 / 1024:.2f} MB")
print(f"\nDataset preview:")
print(df.head())
print(f"\nData types:")
print(df.dtypes)
