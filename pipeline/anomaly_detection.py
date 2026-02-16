"""
Anomaly Detection Module - Detects outliers and anomalies using multiple methods
"""
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from typing import Dict, Any, List, Optional
import logging

from config import ANOMALY_CONFIG

logger = logging.getLogger(__name__)


class AnomalyDetector:
    """
    Anomaly Detection module using Z-score and Isolation Forest methods.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or ANOMALY_CONFIG
        self.anomaly_results = {}
        
    def detect_anomalies(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Detect anomalies using multiple methods.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary of anomaly detection results
        """
        logger.info("Detecting anomalies")
        
        self.anomaly_results = {
            "zscore_outliers": self._detect_zscore_outliers(df),
            "isolation_forest_anomalies": self._detect_isolation_forest(df),
            "summary": {},
        }
        
        # Generate summary
        self._generate_summary()
        
        return self.anomaly_results
    
    def _detect_zscore_outliers(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect outliers using Z-score method"""
        outliers = {}
        threshold = self.config["zscore_threshold"]
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            col_data = df[col].dropna()
            
            if len(col_data) > 0:
                # Calculate Z-scores
                mean = col_data.mean()
                std = col_data.std()
                
                if std > 0:
                    z_scores = np.abs((col_data - mean) / std)
                    outlier_mask = z_scores > threshold
                    
                    outlier_indices = col_data[outlier_mask].index.tolist()
                    outlier_values = col_data[outlier_mask].tolist()
                    
                    if len(outlier_indices) > 0:
                        outliers[col] = {
                            "count": len(outlier_indices),
                            "percentage": float(len(outlier_indices) / len(df) * 100),
                            "indices": outlier_indices[:100],  # Limit to first 100
                            "values": [float(v) for v in outlier_values[:100]],
                            "mean": float(mean),
                            "std": float(std),
                            "max_zscore": float(z_scores.max()),
                        }
        
        return outliers
    
    def _detect_isolation_forest(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Detect anomalies using Isolation Forest"""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) == 0:
            return {"message": "No numeric columns for Isolation Forest"}
        
        # Check if we have enough samples
        if len(df) < self.config["min_samples_for_isolation_forest"]:
            return {
                "message": f"Dataset too small for Isolation Forest (need >{self.config['min_samples_for_isolation_forest']} rows)"
            }
        
        # Prepare data
        df_numeric = df[numeric_cols].dropna()
        
        if len(df_numeric) < self.config["min_samples_for_isolation_forest"]:
            return {"message": "Too many missing values for Isolation Forest"}
        
        try:
            # Train Isolation Forest
            iso_forest = IsolationForest(
                contamination=self.config["isolation_forest_contamination"],
                n_estimators=self.config["isolation_forest_estimators"],
                random_state=42,
                n_jobs=-1
            )
            
            predictions = iso_forest.fit_predict(df_numeric)
            anomaly_scores = iso_forest.score_samples(df_numeric)
            
            # -1 indicates anomaly, 1 indicates normal
            anomaly_mask = predictions == -1
            anomaly_indices = df_numeric[anomaly_mask].index.tolist()
            
            results = {
                "total_anomalies": int(anomaly_mask.sum()),
                "anomaly_percentage": float(anomaly_mask.sum() / len(df_numeric) * 100),
                "anomaly_indices": anomaly_indices[:100],  # Limit to first 100
                "anomaly_scores": {
                    "min": float(anomaly_scores.min()),
                    "max": float(anomaly_scores.max()),
                    "mean": float(anomaly_scores.mean()),
                },
                "top_anomalies": self._get_top_anomalies(df_numeric, anomaly_scores, n=20),
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Isolation Forest failed: {e}")
            return {"error": str(e)}
    
    def _get_top_anomalies(
        self,
        df: pd.DataFrame,
        anomaly_scores: np.ndarray,
        n: int = 20
    ) -> List[Dict[str, Any]]:
        """Get top N most anomalous records"""
        # Sort by anomaly score (lower is more anomalous)
        sorted_indices = np.argsort(anomaly_scores)[:n]
        
        top_anomalies = []
        for idx in sorted_indices:
            record_idx = df.index[idx]
            top_anomalies.append({
                "index": int(record_idx),
                "anomaly_score": float(anomaly_scores[idx]),
                "values": df.iloc[idx].to_dict(),
            })
        
        return top_anomalies
    
    def _generate_summary(self) -> None:
        """Generate summary of anomaly detection results"""
        summary = {
            "total_outliers_zscore": 0,
            "total_anomalies_isolation_forest": 0,
            "affected_columns": [],
        }
        
        # Z-score summary
        zscore_outliers = self.anomaly_results.get("zscore_outliers", {})
        summary["total_outliers_zscore"] = sum(
            info["count"] for info in zscore_outliers.values()
        )
        summary["affected_columns"] = list(zscore_outliers.keys())
        
        # Isolation Forest summary
        if_results = self.anomaly_results.get("isolation_forest_anomalies", {})
        if "total_anomalies" in if_results:
            summary["total_anomalies_isolation_forest"] = if_results["total_anomalies"]
        
        self.anomaly_results["summary"] = summary
    
    def get_anomaly_report(self) -> str:
        """Generate human-readable anomaly report"""
        if not self.anomaly_results:
            return "No anomaly detection results available"
        
        summary = self.anomaly_results.get("summary", {})
        zscore_outliers = self.anomaly_results.get("zscore_outliers", {})
        
        report = f"""
ANOMALY DETECTION REPORT
========================
Z-Score Method:
- Total Outliers: {summary.get('total_outliers_zscore', 0):,}
- Affected Columns: {len(summary.get('affected_columns', []))}

Isolation Forest Method:
- Total Anomalies: {summary.get('total_anomalies_isolation_forest', 0):,}

Top Affected Columns (Z-Score):
"""
        
        # List top affected columns
        sorted_cols = sorted(
            zscore_outliers.items(),
            key=lambda x: x[1]["count"],
            reverse=True
        )[:5]
        
        for col, info in sorted_cols:
            report += f"\n- {col}: {info['count']} outliers ({info['percentage']:.2f}%)"
        
        return report.strip()
    
    def explain_anomalies(self, df: pd.DataFrame, column: str) -> List[str]:
        """
        Generate explanations for anomalies in a specific column.
        
        Args:
            df: DataFrame
            column: Column name to explain
            
        Returns:
            List of explanation strings
        """
        explanations = []
        
        if column not in self.anomaly_results.get("zscore_outliers", {}):
            return [f"No anomalies detected in column '{column}'"]
        
        outlier_info = self.anomaly_results["zscore_outliers"][column]
        
        explanations.append(
            f"Column '{column}' has {outlier_info['count']} outliers "
            f"({outlier_info['percentage']:.2f}% of data)"
        )
        
        explanations.append(
            f"Mean: {outlier_info['mean']:.2f}, Std Dev: {outlier_info['std']:.2f}"
        )
        
        explanations.append(
            f"Maximum Z-score: {outlier_info['max_zscore']:.2f} "
            f"(threshold: {self.config['zscore_threshold']})"
        )
        
        # Analyze outlier values
        outlier_values = outlier_info["values"]
        if outlier_values:
            min_outlier = min(outlier_values)
            max_outlier = max(outlier_values)
            
            explanations.append(
                f"Outlier range: {min_outlier:.2f} to {max_outlier:.2f}"
            )
        
        return explanations
