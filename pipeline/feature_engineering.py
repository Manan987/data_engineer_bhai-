"""
Feature Engineering Module - Suggests and creates derived features
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging

from config import FEATURE_ENGINEERING_CONFIG

logger = logging.getLogger(__name__)


class FeatureEngineer:
    """
    Feature Engineering module that suggests and creates derived features.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or FEATURE_ENGINEERING_CONFIG
        self.suggestions = []
        
    def suggest_features(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        profile_results: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Suggest feature engineering transformations.
        
        Args:
            df: DataFrame to analyze
            target_column: Optional target variable for supervised learning
            profile_results: Optional profiling results
            
        Returns:
            Dictionary of feature suggestions
        """
        logger.info("Generating feature engineering suggestions")
        
        suggestions = {
            "datetime_features": self._suggest_datetime_features(df),
            "log_transforms": self._suggest_log_transforms(df, profile_results),
            "binning": self._suggest_binning(df),
            "interactions": self._suggest_interactions(df, target_column),
            "encoding": self._suggest_encoding(df),
            "aggregations": self._suggest_aggregations(df),
        }
        
        self.suggestions = suggestions
        return suggestions
    
    def _suggest_datetime_features(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Suggest datetime feature extractions"""
        suggestions = []
        
        # Detect datetime columns
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        
        # Also check object columns that might be dates
        for col in df.select_dtypes(include=['object']).columns:
            try:
                pd.to_datetime(df[col].dropna().head(100))
                datetime_cols = datetime_cols.append(pd.Index([col]))
            except:
                pass
        
        for col in datetime_cols:
            suggestions.append({
                "source_column": col,
                "feature_type": "datetime_extraction",
                "suggested_features": self.config["date_features"],
                "reason": "Extract temporal patterns from datetime column",
                "implementation": f"Extract year, month, day, day_of_week, quarter, is_weekend from {col}",
            })
        
        return suggestions
    
    def _suggest_log_transforms(
        self,
        df: pd.DataFrame,
        profile_results: Optional[Dict]
    ) -> List[Dict[str, Any]]:
        """Suggest log transformations for skewed distributions"""
        suggestions = []
        
        # Use profile results if available
        if profile_results and "data_quality" in profile_results:
            skewed_cols = profile_results["data_quality"].get("highly_skewed_columns", [])
            
            for item in skewed_cols:
                col = item["column"]
                skewness = item["skewness"]
                
                # Check if column has positive values only
                if (df[col] > 0).all():
                    suggestions.append({
                        "source_column": col,
                        "feature_type": "log_transform",
                        "skewness": skewness,
                        "reason": f"Reduce skewness ({skewness:.2f}) to normalize distribution",
                        "implementation": f"log1p({col})",
                    })
        else:
            # Fallback: check skewness directly
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            
            for col in numeric_cols:
                skewness = abs(df[col].skew())
                
                if skewness > self.config["log_transform_skew_threshold"]:
                    if (df[col] > 0).all():
                        suggestions.append({
                            "source_column": col,
                            "feature_type": "log_transform",
                            "skewness": float(skewness),
                            "reason": f"Reduce skewness ({skewness:.2f}) to normalize distribution",
                            "implementation": f"log1p({col})",
                        })
        
        return suggestions
    
    def _suggest_binning(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Suggest binning for continuous variables"""
        suggestions = []
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            unique_count = df[col].nunique()
            
            # Suggest binning if many unique values
            if unique_count > 50:
                suggestions.append({
                    "source_column": col,
                    "feature_type": "binning",
                    "num_bins": self.config["binning_num_bins"],
                    "reason": f"Convert continuous variable with {unique_count} unique values to categorical",
                    "implementation": f"pd.cut({col}, bins={self.config['binning_num_bins']})",
                })
        
        return suggestions
    
    def _suggest_interactions(
        self,
        df: pd.DataFrame,
        target_column: Optional[str]
    ) -> List[Dict[str, Any]]:
        """Suggest interaction features"""
        suggestions = []
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if target_column and target_column in numeric_cols:
            # Calculate correlations with target
            correlations = df[numeric_cols].corr()[target_column].abs().sort_values(ascending=False)
            
            # Get top N correlated features
            top_features = correlations.head(self.config["interaction_top_n"] + 1).index.tolist()
            top_features = [f for f in top_features if f != target_column][:self.config["interaction_top_n"]]
            
            # Suggest pairwise interactions
            for i, feat1 in enumerate(top_features):
                for feat2 in top_features[i+1:]:
                    suggestions.append({
                        "source_columns": [feat1, feat2],
                        "feature_type": "interaction",
                        "operation": "multiply",
                        "reason": f"Both features correlated with target - interaction may capture non-linear relationship",
                        "implementation": f"{feat1} * {feat2}",
                    })
        
        return suggestions[:10]  # Limit to top 10 interactions
    
    def _suggest_encoding(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Suggest encoding strategies for categorical variables"""
        suggestions = []
        
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        
        for col in categorical_cols:
            unique_count = df[col].nunique()
            
            if unique_count == 2:
                # Binary encoding
                suggestions.append({
                    "source_column": col,
                    "feature_type": "binary_encoding",
                    "reason": "Binary categorical variable - simple 0/1 encoding",
                    "implementation": f"LabelEncoder or map to 0/1",
                })
            elif unique_count <= 10:
                # One-hot encoding
                suggestions.append({
                    "source_column": col,
                    "feature_type": "one_hot_encoding",
                    "unique_count": unique_count,
                    "reason": f"Low cardinality ({unique_count} categories) - one-hot encoding suitable",
                    "implementation": f"pd.get_dummies({col})",
                })
            else:
                # Target encoding or frequency encoding
                suggestions.append({
                    "source_column": col,
                    "feature_type": "target_encoding",
                    "unique_count": unique_count,
                    "reason": f"High cardinality ({unique_count} categories) - target/frequency encoding recommended",
                    "implementation": f"Target encoding or frequency encoding for {col}",
                })
        
        return suggestions
    
    def _suggest_aggregations(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Suggest aggregation features if grouping is possible"""
        suggestions = []
        
        # Look for potential grouping columns (low cardinality categoricals)
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for cat_col in categorical_cols:
            unique_count = df[cat_col].nunique()
            
            # Good grouping column: 2-50 unique values
            if 2 <= unique_count <= 50:
                for num_col in numeric_cols[:5]:  # Limit to first 5 numeric columns
                    suggestions.append({
                        "group_by": cat_col,
                        "aggregate_column": num_col,
                        "feature_type": "aggregation",
                        "operations": ["mean", "median", "std", "min", "max"],
                        "reason": f"Group-level statistics may capture patterns across {cat_col} categories",
                        "implementation": f"df.groupby('{cat_col}')['{num_col}'].transform(['mean', 'std'])",
                    })
        
        return suggestions[:10]  # Limit to top 10
    
    def create_features(
        self,
        df: pd.DataFrame,
        feature_suggestions: Optional[List[Dict]] = None
    ) -> pd.DataFrame:
        """
        Create suggested features.
        
        Args:
            df: DataFrame to enhance
            feature_suggestions: Optional specific suggestions to implement
            
        Returns:
            DataFrame with new features
        """
        logger.info("Creating engineered features")
        
        df_enhanced = df.copy()
        
        if feature_suggestions is None:
            feature_suggestions = []
            # Use all suggestions
            for category in self.suggestions.values():
                if isinstance(category, list):
                    feature_suggestions.extend(category)
        
        for suggestion in feature_suggestions:
            try:
                feature_type = suggestion.get("feature_type")
                
                if feature_type == "datetime_extraction":
                    df_enhanced = self._create_datetime_features(
                        df_enhanced,
                        suggestion["source_column"]
                    )
                
                elif feature_type == "log_transform":
                    col = suggestion["source_column"]
                    df_enhanced[f"{col}_log"] = np.log1p(df_enhanced[col])
                
                elif feature_type == "interaction":
                    cols = suggestion["source_columns"]
                    new_col_name = f"{cols[0]}_x_{cols[1]}"
                    df_enhanced[new_col_name] = df_enhanced[cols[0]] * df_enhanced[cols[1]]
                
            except Exception as e:
                logger.warning(f"Failed to create feature: {e}")
        
        logger.info(f"Created {len(df_enhanced.columns) - len(df.columns)} new features")
        return df_enhanced
    
    def _create_datetime_features(self, df: pd.DataFrame, col: str) -> pd.DataFrame:
        """Create datetime-based features"""
        # Ensure column is datetime
        if df[col].dtype != 'datetime64[ns]':
            df[col] = pd.to_datetime(df[col])
        
        # Extract features
        df[f"{col}_year"] = df[col].dt.year
        df[f"{col}_month"] = df[col].dt.month
        df[f"{col}_day"] = df[col].dt.day
        df[f"{col}_dayofweek"] = df[col].dt.dayofweek
        df[f"{col}_quarter"] = df[col].dt.quarter
        df[f"{col}_is_weekend"] = (df[col].dt.dayofweek >= 5).astype(int)
        
        return df
    
    def get_feature_summary(self) -> str:
        """Get summary of feature engineering suggestions"""
        if not self.suggestions:
            return "No feature engineering suggestions available"
        
        total_suggestions = sum(
            len(sugg) if isinstance(sugg, list) else 0
            for sugg in self.suggestions.values()
        )
        
        summary = f"""
FEATURE ENGINEERING SUGGESTIONS
================================
Total Suggestions: {total_suggestions}

By Category:
- Datetime Features: {len(self.suggestions.get('datetime_features', []))}
- Log Transforms: {len(self.suggestions.get('log_transforms', []))}
- Binning: {len(self.suggestions.get('binning', []))}
- Interactions: {len(self.suggestions.get('interactions', []))}
- Encoding: {len(self.suggestions.get('encoding', []))}
- Aggregations: {len(self.suggestions.get('aggregations', []))}
"""
        return summary.strip()
