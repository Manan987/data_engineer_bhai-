"""
Insight Generator Agent - Produces human-readable insights and recommendations
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging

logger = logging.getLogger(__name__)


class InsightGenerator:
    """
    Insight Generator Agent: Explains trends, correlations, and anomalies in plain English.
    Converts statistical findings into actionable insights.
    """
    
    def __init__(self):
        self.insights = []
        
    def generate_insights(
        self,
        df: pd.DataFrame,
        profile_results: Dict[str, Any],
        anomaly_results: Optional[Dict] = None
    ) -> List[str]:
        """
        Generate comprehensive insights from analysis results.
        
        Args:
            df: DataFrame being analyzed
            profile_results: Results from ProfilerAgent
            anomaly_results: Optional results from anomaly detection
            
        Returns:
            List of insight strings
        """
        logger.info("Generating insights")
        
        self.insights = []
        
        # Dataset overview insights
        self._generate_overview_insights(profile_results["overview"])
        
        # Data quality insights
        self._generate_quality_insights(profile_results["data_quality"])
        
        # Relationship insights
        self._generate_relationship_insights(profile_results["relationships"])
        
        # Distribution insights
        self._generate_distribution_insights(profile_results["distributions"])
        
        # Column-specific insights
        self._generate_column_insights(profile_results["columns"])
        
        # Anomaly insights
        if anomaly_results:
            self._generate_anomaly_insights(anomaly_results)
        
        return self.insights
    
    def _generate_overview_insights(self, overview: Dict[str, Any]) -> None:
        """Generate insights about dataset overview"""
        num_rows = overview["num_rows"]
        num_cols = overview["num_columns"]
        dup_pct = overview["duplicate_percentage"]
        
        self.insights.append(
            f"📊 **Dataset Size**: The dataset contains {num_rows:,} rows and {num_cols} columns, "
            f"using {overview['memory_usage_mb']:.2f} MB of memory."
        )
        
        if dup_pct > 5:
            self.insights.append(
                f"⚠️ **Duplicate Rows**: Found {overview['duplicate_rows']:,} duplicate rows "
                f"({dup_pct:.2f}% of data). Consider removing duplicates to improve data quality."
            )
        elif dup_pct > 0:
            self.insights.append(
                f"✓ **Data Uniqueness**: Only {dup_pct:.2f}% duplicate rows detected - data is mostly unique."
            )
    
    def _generate_quality_insights(self, quality: Dict[str, Any]) -> None:
        """Generate insights about data quality"""
        high_missing = quality["high_missing_columns"]
        constant_cols = quality["constant_columns"]
        high_card = quality["high_cardinality_columns"]
        skewed = quality["highly_skewed_columns"]
        
        if high_missing:
            cols_str = ", ".join([f"{item['column']} ({item['missing_percentage']:.1f}%)" 
                                 for item in high_missing[:3]])
            self.insights.append(
                f"⚠️ **Missing Data**: {len(high_missing)} columns have significant missing values: {cols_str}. "
                f"Consider imputation or removal strategies."
            )
        
        if constant_cols:
            self.insights.append(
                f"🔍 **Constant Columns**: {len(constant_cols)} columns have only one unique value "
                f"({', '.join(constant_cols[:3])}). These provide no information and should be removed."
            )
        
        if high_card:
            cols_str = ", ".join([f"{item['column']} ({item['unique_count']} unique)" 
                                 for item in high_card[:3]])
            self.insights.append(
                f"📈 **High Cardinality**: {len(high_card)} categorical columns have many unique values: {cols_str}. "
                f"Consider grouping or encoding strategies."
            )
        
        if skewed:
            cols_str = ", ".join([f"{item['column']} (skew={item['skewness']:.2f})" 
                                 for item in skewed[:3]])
            self.insights.append(
                f"📉 **Skewed Distributions**: {len(skewed)} numeric columns are highly skewed: {cols_str}. "
                f"Log transformation or normalization may improve model performance."
            )
    
    def _generate_relationship_insights(self, relationships: Dict[str, Any]) -> None:
        """Generate insights about column relationships"""
        high_corrs = relationships["high_correlations"]
        fk_candidates = relationships["potential_foreign_keys"]
        
        if high_corrs:
            for corr in high_corrs[:3]:
                corr_val = corr["correlation"]
                direction = "positive" if corr_val > 0 else "negative"
                strength = "very strong" if abs(corr_val) > 0.9 else "strong"
                
                self.insights.append(
                    f"🔗 **{strength.title()} Correlation**: '{corr['column1']}' and '{corr['column2']}' "
                    f"have a {strength} {direction} correlation ({corr_val:.3f}). "
                    f"{'Consider removing one to avoid multicollinearity.' if abs(corr_val) > 0.95 else 'This relationship may be valuable for modeling.'}"
                )
        
        if fk_candidates:
            self.insights.append(
                f"🔑 **Potential Relationships**: Detected {len(fk_candidates)} potential foreign key relationships "
                f"between columns. This suggests the dataset may benefit from multi-table analysis."
            )
    
    def _generate_distribution_insights(self, distributions: Dict[str, Any]) -> None:
        """Generate insights about distributions"""
        numeric_dist = distributions["numeric_distributions"]
        categorical_dist = distributions["categorical_distributions"]
        
        # Numeric distribution insights
        normal_cols = [col for col, info in numeric_dist.items() if info.get("is_normal")]
        if normal_cols:
            self.insights.append(
                f"📊 **Normal Distributions**: {len(normal_cols)} numeric columns follow approximately normal distributions "
                f"({', '.join(normal_cols[:3])}). These are ideal for parametric statistical tests."
            )
        
        # Outlier insights
        outlier_cols = [(col, info["outlier_count"]) for col, info in numeric_dist.items() 
                       if info.get("outlier_count", 0) > 0]
        if outlier_cols:
            top_outliers = sorted(outlier_cols, key=lambda x: x[1], reverse=True)[:3]
            cols_str = ", ".join([f"{col} ({count} outliers)" for col, count in top_outliers])
            self.insights.append(
                f"🎯 **Outliers Detected**: Found outliers in {len(outlier_cols)} columns: {cols_str}. "
                f"Investigate whether these are errors or genuine extreme values."
            )
        
        # Categorical balance insights
        imbalanced = [col for col, info in categorical_dist.items() if not info.get("is_balanced")]
        if imbalanced:
            self.insights.append(
                f"⚖️ **Imbalanced Categories**: {len(imbalanced)} categorical columns are imbalanced "
                f"({', '.join(imbalanced[:3])}). This may affect model performance if used as target variables."
            )
    
    def _generate_column_insights(self, columns: Dict[str, Dict]) -> None:
        """Generate insights about specific columns"""
        # Find columns with interesting characteristics
        zero_heavy = []
        
        for col, info in columns.items():
            if info.get("zeros_count", 0) > 0:
                zero_pct = info["zeros_count"] / info.get("unique_count", 1) * 100
                if zero_pct > 50:
                    zero_heavy.append((col, zero_pct))
        
        if zero_heavy:
            cols_str = ", ".join([f"{col} ({pct:.1f}% zeros)" for col, pct in zero_heavy[:3]])
            self.insights.append(
                f"0️⃣ **Zero-Heavy Columns**: {len(zero_heavy)} columns contain many zeros: {cols_str}. "
                f"Consider whether zeros represent missing values or true zeros."
            )
    
    def _generate_anomaly_insights(self, anomaly_results: Dict[str, Any]) -> None:
        """Generate insights about detected anomalies"""
        if "outliers" in anomaly_results:
            total_outliers = sum(len(outliers) for outliers in anomaly_results["outliers"].values())
            self.insights.append(
                f"🚨 **Anomalies Detected**: Found {total_outliers} anomalous data points across multiple columns. "
                f"These may represent data quality issues or genuinely unusual observations worth investigating."
            )
    
    def generate_recommendations(
        self,
        profile_results: Dict[str, Any],
        problem_type: Optional[str] = None
    ) -> List[str]:
        """
        Generate actionable recommendations for next steps.
        
        Args:
            profile_results: Results from ProfilerAgent
            problem_type: Optional problem type (classification/regression)
            
        Returns:
            List of recommendation strings
        """
        recommendations = []
        
        quality = profile_results["data_quality"]
        
        # Data cleaning recommendations
        if quality["high_missing_columns"]:
            recommendations.append(
                "🧹 **Data Cleaning**: Address missing values through imputation (mean/median/mode) "
                "or remove columns with >50% missing data."
            )
        
        if quality["constant_columns"]:
            recommendations.append(
                f"🗑️ **Remove Constant Columns**: Drop {len(quality['constant_columns'])} constant columns "
                "as they provide no predictive value."
            )
        
        # Feature engineering recommendations
        if quality["highly_skewed_columns"]:
            recommendations.append(
                "🔧 **Feature Engineering**: Apply log transformation to highly skewed numeric columns "
                "to normalize distributions and improve model performance."
            )
        
        # Encoding recommendations
        if quality["high_cardinality_columns"]:
            recommendations.append(
                "🏷️ **Encoding Strategy**: Use target encoding or frequency encoding for high-cardinality "
                "categorical columns instead of one-hot encoding."
            )
        
        # Correlation recommendations
        high_corrs = profile_results["relationships"]["high_correlations"]
        if len(high_corrs) > 5:
            recommendations.append(
                "📊 **Feature Selection**: Consider dimensionality reduction (PCA) or feature selection "
                "to address multicollinearity among highly correlated features."
            )
        
        # Model recommendations
        if problem_type:
            if problem_type == "classification":
                recommendations.append(
                    "🤖 **Model Selection**: Start with ensemble methods (XGBoost, Random Forest) "
                    "which handle mixed data types and non-linear relationships well."
                )
            elif problem_type == "regression":
                recommendations.append(
                    "🤖 **Model Selection**: Try gradient boosting (XGBoost, LightGBM) for regression tasks, "
                    "especially with the detected non-linear patterns."
                )
        
        return recommendations
    
    def generate_executive_summary(
        self,
        df: pd.DataFrame,
        profile_results: Dict[str, Any],
        insights: List[str],
        recommendations: List[str]
    ) -> str:
        """
        Generate executive summary for stakeholders.
        
        Returns:
            Formatted executive summary string
        """
        overview = profile_results["overview"]
        
        summary = f"""
# EXECUTIVE SUMMARY - DATA ANALYSIS REPORT

## Dataset Overview
- **Size**: {overview['num_rows']:,} rows × {overview['num_columns']} columns
- **Memory Usage**: {overview['memory_usage_mb']:.2f} MB
- **Data Quality**: {len(profile_results['data_quality']['high_missing_columns'])} columns with significant missing values

## Key Insights
{chr(10).join(f"{i+1}. {insight}" for i, insight in enumerate(insights[:5]))}

## Recommended Actions
{chr(10).join(f"{i+1}. {rec}" for i, rec in enumerate(recommendations[:5]))}

## Next Steps
1. **Data Preparation**: Clean and preprocess data based on quality issues identified
2. **Feature Engineering**: Create derived features to improve model performance
3. **Model Development**: Train and evaluate recommended models
4. **Validation**: Perform cross-validation and hyperparameter tuning
5. **Deployment**: Prepare production pipeline for model deployment

---
*This analysis was generated using the ScaleDown methodology, prioritizing metadata and statistical summaries for efficient processing.*
"""
        return summary.strip()
