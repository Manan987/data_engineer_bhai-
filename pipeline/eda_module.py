"""
Automated EDA Module - Comprehensive exploratory data analysis
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, List, Optional
import logging

logger = logging.getLogger(__name__)


class EDAModule:
    """
    Automated Exploratory Data Analysis module.
    Performs comprehensive statistical analysis and relationship detection.
    """
    
    def __init__(self):
        self.eda_results = {}
        
    def perform_eda(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Perform comprehensive EDA.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary of EDA results
        """
        logger.info("Performing automated EDA")
        
        self.eda_results = {
            "descriptive_statistics": self._descriptive_statistics(df),
            "data_quality_report": self._data_quality_report(df),
            "univariate_analysis": self._univariate_analysis(df),
            "bivariate_analysis": self._bivariate_analysis(df),
            "multivariate_patterns": self._multivariate_patterns(df),
        }
        
        return self.eda_results
    
    def _descriptive_statistics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate comprehensive descriptive statistics"""
        stats = {
            "numeric_summary": {},
            "categorical_summary": {},
        }
        
        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            desc = df[numeric_cols].describe()
            stats["numeric_summary"] = desc.to_dict()
            
            # Additional statistics
            for col in numeric_cols:
                stats["numeric_summary"][col].update({
                    "variance": float(df[col].var()),
                    "skewness": float(df[col].skew()),
                    "kurtosis": float(df[col].kurtosis()),
                    "range": float(df[col].max() - df[col].min()),
                    "iqr": float(df[col].quantile(0.75) - df[col].quantile(0.25)),
                    "cv": float(df[col].std() / df[col].mean()) if df[col].mean() != 0 else None,
                })
        
        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            value_counts = df[col].value_counts()
            stats["categorical_summary"][col] = {
                "unique_count": int(df[col].nunique()),
                "mode": str(df[col].mode()[0]) if len(df[col].mode()) > 0 else None,
                "mode_frequency": int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                "mode_percentage": float(value_counts.iloc[0] / len(df) * 100) if len(value_counts) > 0 else 0,
                "top_5_values": value_counts.head(5).to_dict(),
            }
        
        return stats
    
    def _data_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Generate data quality report"""
        report = {
            "completeness": {},
            "consistency": {},
            "validity": {},
        }
        
        # Completeness
        missing_counts = df.isnull().sum()
        report["completeness"] = {
            "total_missing": int(missing_counts.sum()),
            "missing_by_column": {
                col: {
                    "count": int(missing_counts[col]),
                    "percentage": float(missing_counts[col] / len(df) * 100)
                }
                for col in df.columns if missing_counts[col] > 0
            },
            "complete_rows": int((~df.isnull().any(axis=1)).sum()),
            "complete_rows_percentage": float((~df.isnull().any(axis=1)).sum() / len(df) * 100),
        }
        
        # Consistency
        report["consistency"] = {
            "duplicate_rows": int(df.duplicated().sum()),
            "duplicate_percentage": float(df.duplicated().sum() / len(df) * 100),
        }
        
        # Validity (check for potential data issues)
        validity_issues = []
        
        for col in df.select_dtypes(include=[np.number]).columns:
            # Check for negative values where they might not make sense
            if (df[col] < 0).any():
                validity_issues.append({
                    "column": col,
                    "issue": "negative_values",
                    "count": int((df[col] < 0).sum())
                })
            
            # Check for infinite values
            if np.isinf(df[col]).any():
                validity_issues.append({
                    "column": col,
                    "issue": "infinite_values",
                    "count": int(np.isinf(df[col]).sum())
                })
        
        report["validity"]["issues"] = validity_issues
        
        return report
    
    def _univariate_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze individual features"""
        analysis = {
            "numeric_features": {},
            "categorical_features": {},
        }
        
        # Numeric features
        for col in df.select_dtypes(include=[np.number]).columns:
            col_data = df[col].dropna()
            
            if len(col_data) > 0:
                analysis["numeric_features"][col] = {
                    "distribution_type": self._classify_distribution(col_data),
                    "outlier_info": self._detect_outliers_iqr(col_data),
                    "normality_test": self._simple_normality_test(col_data),
                }
        
        # Categorical features
        for col in df.select_dtypes(include=['object', 'category']).columns:
            value_counts = df[col].value_counts()
            
            analysis["categorical_features"][col] = {
                "cardinality": int(df[col].nunique()),
                "entropy": self._calculate_entropy(value_counts),
                "is_balanced": self._check_balance(value_counts),
                "concentration": float(value_counts.iloc[0] / len(df)) if len(value_counts) > 0 else 0,
            }
        
        return analysis
    
    def _bivariate_analysis(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Analyze relationships between pairs of features"""
        analysis = {
            "numeric_correlations": {},
            "categorical_associations": {},
        }
        
        # Numeric correlations
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            # Extract significant correlations
            significant_corrs = []
            for i in range(len(corr_matrix.columns)):
                for j in range(i + 1, len(corr_matrix.columns)):
                    corr_val = corr_matrix.iloc[i, j]
                    if abs(corr_val) > 0.3:  # Threshold for significance
                        significant_corrs.append({
                            "feature1": corr_matrix.columns[i],
                            "feature2": corr_matrix.columns[j],
                            "correlation": float(corr_val),
                            "strength": self._classify_correlation_strength(corr_val),
                        })
            
            analysis["numeric_correlations"] = {
                "correlation_matrix": corr_matrix.to_dict(),
                "significant_correlations": sorted(
                    significant_corrs,
                    key=lambda x: abs(x["correlation"]),
                    reverse=True
                )[:20],  # Top 20
            }
        
        return analysis
    
    def _multivariate_patterns(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect multivariate patterns"""
        patterns = {
            "feature_groups": [],
            "interaction_candidates": [],
        }
        
        # Identify highly correlated feature groups
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 2:
            corr_matrix = df[numeric_cols].corr()
            
            # Find groups of correlated features
            groups = []
            processed = set()
            
            for col in corr_matrix.columns:
                if col not in processed:
                    group = [col]
                    for other_col in corr_matrix.columns:
                        if other_col != col and other_col not in processed:
                            if abs(corr_matrix.loc[col, other_col]) > 0.7:
                                group.append(other_col)
                                processed.add(other_col)
                    
                    if len(group) > 1:
                        groups.append(group)
                    processed.add(col)
            
            patterns["feature_groups"] = groups
        
        return patterns
    
    def _classify_distribution(self, series: pd.Series) -> str:
        """Classify distribution type"""
        skewness = abs(series.skew())
        kurtosis = series.kurtosis()
        
        if skewness < 0.5 and abs(kurtosis) < 1:
            return "normal"
        elif skewness > 1:
            return "skewed"
        elif kurtosis > 3:
            return "heavy_tailed"
        elif kurtosis < -1:
            return "light_tailed"
        else:
            return "unknown"
    
    def _detect_outliers_iqr(self, series: pd.Series) -> Dict[str, Any]:
        """Detect outliers using IQR method"""
        Q1 = series.quantile(0.25)
        Q3 = series.quantile(0.75)
        IQR = Q3 - Q1
        
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        outliers = series[(series < lower_bound) | (series > upper_bound)]
        
        return {
            "count": len(outliers),
            "percentage": float(len(outliers) / len(series) * 100),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound),
        }
    
    def _simple_normality_test(self, series: pd.Series) -> Dict[str, Any]:
        """Simple normality test based on skewness and kurtosis"""
        skewness = abs(series.skew())
        kurtosis = abs(series.kurtosis())
        
        is_normal = bool(skewness < 0.5 and kurtosis < 1)
        
        return {
            "is_approximately_normal": is_normal,
            "skewness": float(skewness),
            "kurtosis": float(kurtosis),
        }
    
    def _calculate_entropy(self, value_counts: pd.Series) -> float:
        """Calculate Shannon entropy for categorical distribution"""
        probabilities = value_counts / value_counts.sum()
        entropy = -np.sum(probabilities * np.log2(probabilities + 1e-10))
        return float(entropy)
    
    def _check_balance(self, value_counts: pd.Series) -> bool:
        """Check if categorical distribution is balanced"""
        if len(value_counts) == 0:
            return True
        max_pct = value_counts.iloc[0] / value_counts.sum()
        return bool(max_pct < 0.5)
    
    def _classify_correlation_strength(self, corr: float) -> str:
        """Classify correlation strength"""
        abs_corr = abs(corr)
        if abs_corr > 0.9:
            return "very_strong"
        elif abs_corr > 0.7:
            return "strong"
        elif abs_corr > 0.5:
            return "moderate"
        elif abs_corr > 0.3:
            return "weak"
        else:
            return "very_weak"
