"""
Profiler Agent - Analyzes data schema, statistics, and quality
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

from config import PROFILER_CONFIG

logger = logging.getLogger(__name__)


class ProfilerAgent:
    """
    Profiler Agent: Identifies missing values, data types, and distribution skews.
    Analyzes data quality and relationships.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or PROFILER_CONFIG
        self.profile_results = {}
        
    def profile(self, df: pd.DataFrame, metadata: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Comprehensive data profiling.
        
        Args:
            df: DataFrame to profile
            metadata: Optional metadata from ScaleDown engine
            
        Returns:
            Complete profile dictionary
        """
        logger.info("Starting data profiling")
        
        self.profile_results = {
            "overview": self._profile_overview(df, metadata),
            "columns": self._profile_columns(df),
            "data_quality": self._profile_data_quality(df),
            "relationships": self._detect_relationships(df),
            "distributions": self._analyze_distributions(df),
        }
        
        return self.profile_results
    
    def _profile_overview(self, df: pd.DataFrame, metadata: Optional[Dict]) -> Dict[str, Any]:
        """Generate dataset overview"""
        return {
            "num_rows": len(df),
            "num_columns": len(df.columns),
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
            "is_sampled": metadata.get("is_scaled_down", False) if metadata else False,
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_percentage": float(df.duplicated().sum() / len(df) * 100),
        }
    
    def _profile_columns(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Profile each column individually"""
        column_profiles = {}
        
        for col in df.columns:
            col_data = df[col]
            dtype = str(col_data.dtype)
            
            profile = {
                "dtype": dtype,
                "unique_count": int(col_data.nunique()),
                "unique_percentage": float(col_data.nunique() / len(df) * 100),
                "missing_count": int(col_data.isnull().sum()),
                "missing_percentage": float(col_data.isnull().sum() / len(df) * 100),
            }
            
            # Numeric columns
            if pd.api.types.is_numeric_dtype(col_data):
                profile.update({
                    "mean": float(col_data.mean()) if not col_data.isnull().all() else None,
                    "median": float(col_data.median()) if not col_data.isnull().all() else None,
                    "std": float(col_data.std()) if not col_data.isnull().all() else None,
                    "min": float(col_data.min()) if not col_data.isnull().all() else None,
                    "max": float(col_data.max()) if not col_data.isnull().all() else None,
                    "skewness": float(col_data.skew()) if not col_data.isnull().all() else None,
                    "kurtosis": float(col_data.kurtosis()) if not col_data.isnull().all() else None,
                    "zeros_count": int((col_data == 0).sum()),
                })
            
            # Categorical columns
            elif pd.api.types.is_object_dtype(col_data) or pd.api.types.is_categorical_dtype(col_data):
                value_counts = col_data.value_counts()
                profile.update({
                    "top_values": value_counts.head(5).to_dict(),
                    "mode": str(col_data.mode()[0]) if len(col_data.mode()) > 0 else None,
                    "is_high_cardinality": col_data.nunique() > self.config["cardinality_threshold"],
                })
            
            # Datetime columns
            elif pd.api.types.is_datetime64_any_dtype(col_data):
                profile.update({
                    "min_date": str(col_data.min()),
                    "max_date": str(col_data.max()),
                    "date_range_days": (col_data.max() - col_data.min()).days if not col_data.isnull().all() else None,
                })
            
            column_profiles[col] = profile
        
        return column_profiles
    
    def _profile_data_quality(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess data quality issues"""
        quality_issues = {
            "high_missing_columns": [],
            "high_cardinality_columns": [],
            "constant_columns": [],
            "highly_skewed_columns": [],
        }
        
        for col in df.columns:
            col_data = df[col]
            missing_pct = col_data.isnull().sum() / len(df)
            
            # High missing values
            if missing_pct > self.config["missing_threshold"]:
                quality_issues["high_missing_columns"].append({
                    "column": col,
                    "missing_percentage": float(missing_pct * 100)
                })
            
            # Constant columns
            if col_data.nunique() == 1:
                quality_issues["constant_columns"].append(col)
            
            # High cardinality
            if pd.api.types.is_object_dtype(col_data):
                if col_data.nunique() > self.config["cardinality_threshold"]:
                    quality_issues["high_cardinality_columns"].append({
                        "column": col,
                        "unique_count": int(col_data.nunique())
                    })
            
            # Highly skewed distributions
            if pd.api.types.is_numeric_dtype(col_data):
                skewness = abs(col_data.skew())
                if skewness > self.config["skewness_threshold"]:
                    quality_issues["highly_skewed_columns"].append({
                        "column": col,
                        "skewness": float(skewness)
                    })
        
        return quality_issues
    
    def _detect_relationships(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect relationships between columns"""
        relationships = {
            "high_correlations": [],
            "potential_foreign_keys": [],
        }
        
        # Numeric correlations
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            # Find high correlations
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    corr_value = corr_matrix.iloc[i, j]
                    if abs(corr_value) > self.config["correlation_threshold"]:
                        relationships["high_correlations"].append({
                            "column1": corr_matrix.columns[i],
                            "column2": corr_matrix.columns[j],
                            "correlation": float(corr_value)
                        })
        
        # Detect potential foreign keys (columns with matching unique counts)
        for i, col1 in enumerate(df.columns):
            for col2 in df.columns[i + 1:]:
                # Check if columns might be related (similar unique counts)
                unique1 = df[col1].nunique()
                unique2 = df[col2].nunique()
                
                if unique1 == unique2 and unique1 > 1 and unique1 < len(df) * 0.9:
                    relationships["potential_foreign_keys"].append({
                        "column1": col1,
                        "column2": col2,
                        "unique_count": unique1
                    })
        
        return relationships
    
    def _analyze_distributions(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze distribution characteristics"""
        distributions = {
            "numeric_distributions": {},
            "categorical_distributions": {},
        }
        
        # Numeric distributions
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            col_data = df[col].dropna()
            if len(col_data) > 0:
                distributions["numeric_distributions"][col] = {
                    "distribution_type": self._infer_distribution_type(col_data),
                    "outlier_count": self._count_outliers(col_data),
                    "is_normal": self._test_normality(col_data),
                }
        
        # Categorical distributions
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            value_counts = df[col].value_counts()
            distributions["categorical_distributions"][col] = {
                "is_balanced": self._check_balance(value_counts),
                "dominant_category": str(value_counts.index[0]) if len(value_counts) > 0 else None,
                "dominant_percentage": float(value_counts.iloc[0] / len(df) * 100) if len(value_counts) > 0 else None,
            }
        
        return distributions
    
    def _infer_distribution_type(self, series: pd.Series) -> str:
        """Infer distribution type (normal, uniform, skewed)"""
        skewness = abs(series.skew())
        kurtosis = abs(series.kurtosis())
        
        if skewness < 0.5 and kurtosis < 1:
            return "approximately_normal"
        elif skewness > 1:
            return "highly_skewed"
        elif kurtosis > 3:
            return "heavy_tailed"
        else:
            return "unknown"
    
    def _count_outliers(self, series: pd.Series) -> int:
        """Count outliers using IQR method"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        return int(((series < lower_bound) | (series > upper_bound)).sum())
    
    def _test_normality(self, series: pd.Series) -> bool:
        """Simple normality test based on skewness and kurtosis"""
        skewness = abs(series.skew())
        kurtosis = abs(series.kurtosis())
        return bool(skewness < 0.5 and kurtosis < 1)
    
    def _check_balance(self, value_counts: pd.Series) -> bool:
        """Check if categorical distribution is balanced"""
        if len(value_counts) == 0:
            return True
        max_pct = value_counts.iloc[0] / value_counts.sum()
        return bool(max_pct < 0.5)  # Balanced if no category dominates >50%
    
    def get_summary(self) -> str:
        """Get human-readable summary of profiling results"""
        if not self.profile_results:
            return "No profiling results available"
        
        overview = self.profile_results["overview"]
        quality = self.profile_results["data_quality"]
        
        summary = f"""
DATA PROFILE SUMMARY
====================
Dataset: {overview['num_rows']:,} rows × {overview['num_columns']} columns
Memory: {overview['memory_usage_mb']:.2f} MB
Duplicates: {overview['duplicate_rows']:,} ({overview['duplicate_percentage']:.2f}%)

DATA QUALITY ISSUES:
- High Missing Columns: {len(quality['high_missing_columns'])}
- Constant Columns: {len(quality['constant_columns'])}
- High Cardinality Columns: {len(quality['high_cardinality_columns'])}
- Highly Skewed Columns: {len(quality['highly_skewed_columns'])}
"""
        return summary.strip()
