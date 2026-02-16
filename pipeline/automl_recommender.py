"""
Auto-ML Recommender - Recommends best models based on data profiling
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import logging

from config import AUTOML_CONFIG

logger = logging.getLogger(__name__)


class AutoMLRecommender:
    """
    Auto-ML Recommender that suggests top models based on data characteristics.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or AUTOML_CONFIG
        self.recommendations = {}
        
    def recommend_models(
        self,
        df: pd.DataFrame,
        target_column: Optional[str] = None,
        profile_results: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Recommend top models based on data profiling.
        
        Args:
            df: DataFrame being analyzed
            target_column: Target variable column name
            profile_results: Optional profiling results
            
        Returns:
            Dictionary of model recommendations
        """
        logger.info("Generating model recommendations")
        
        # Detect problem type
        problem_type = self._detect_problem_type(df, target_column)
        
        # Analyze dataset characteristics
        characteristics = self._analyze_dataset_characteristics(df, profile_results)
        
        # Get model recommendations
        model_scores = self._score_models(problem_type, characteristics)
        
        # Select top N models
        top_models = sorted(
            model_scores.items(),
            key=lambda x: x[1]["score"],
            reverse=True
        )[:self.config["top_n_recommendations"]]
        
        self.recommendations = {
            "problem_type": problem_type,
            "dataset_characteristics": characteristics,
            "recommended_models": [
                {
                    "model": model,
                    "score": info["score"],
                    "reasons": info["reasons"],
                    "hyperparameters": self._get_default_hyperparameters(model, problem_type),
                }
                for model, info in top_models
            ],
        }
        
        return self.recommendations
    
    def _detect_problem_type(
        self,
        df: pd.DataFrame,
        target_column: Optional[str]
    ) -> str:
        """Detect whether this is a classification or regression problem"""
        if not target_column or target_column not in df.columns:
            return "unknown"
        
        target = df[target_column]
        
        # Check if target is numeric
        if pd.api.types.is_numeric_dtype(target):
            # Check if it's discrete (classification) or continuous (regression)
            unique_count = target.nunique()
            
            if unique_count <= 20:
                return "classification"
            else:
                return "regression"
        else:
            # Categorical target = classification
            return "classification"
    
    def _analyze_dataset_characteristics(
        self,
        df: pd.DataFrame,
        profile_results: Optional[Dict]
    ) -> Dict[str, Any]:
        """Analyze dataset characteristics relevant for model selection"""
        characteristics = {
            "num_rows": len(df),
            "num_features": len(df.columns),
            "dataset_size": "small" if len(df) < self.config["small_dataset_threshold"] 
                           else "large" if len(df) > self.config["large_dataset_threshold"]
                           else "medium",
            "has_missing_values": bool(df.isnull().any().any()),
            "has_categorical": bool(len(df.select_dtypes(include=['object', 'category']).columns) > 0),
            "has_high_cardinality": False,
            "is_imbalanced": False,
            "has_outliers": False,
        }
        
        # Use profile results if available
        if profile_results:
            quality = profile_results.get("data_quality", {})
            
            characteristics["has_high_cardinality"] = bool(len(quality.get("high_cardinality_columns", [])) > 0)
            characteristics["has_outliers"] = bool(len(quality.get("highly_skewed_columns", [])) > 0)
            
            # Check for imbalance in distributions
            distributions = profile_results.get("distributions", {})
            categorical_dist = distributions.get("categorical_distributions", {})
            
            for col, info in categorical_dist.items():
                if not info.get("is_balanced", True):
                    characteristics["is_imbalanced"] = True
                    break
        
        return characteristics
    
    def _score_models(
        self,
        problem_type: str,
        characteristics: Dict[str, Any]
    ) -> Dict[str, Dict[str, Any]]:
        """Score models based on dataset characteristics"""
        model_scores = {}
        
        # Get model list based on problem type
        if problem_type == "classification":
            models = self.config["classification_models"]
        elif problem_type == "regression":
            models = self.config["regression_models"]
        else:
            return {}
        
        # Score each model
        for model in models:
            score = 0
            reasons = []
            
            # XGBoost scoring
            if model == "XGBoost":
                score = 90  # Base score - generally excellent
                reasons.append("Excellent performance on structured data")
                
                if characteristics["dataset_size"] in ["medium", "large"]:
                    score += 10
                    reasons.append("Scales well with dataset size")
                
                if characteristics["has_missing_values"]:
                    score += 5
                    reasons.append("Handles missing values natively")
                
                if characteristics["has_categorical"]:
                    score += 5
                    reasons.append("Good with mixed feature types")
            
            # Random Forest scoring
            elif model == "Random Forest":
                score = 85  # Base score
                reasons.append("Robust and interpretable ensemble method")
                
                if characteristics["has_outliers"]:
                    score += 10
                    reasons.append("Resistant to outliers")
                
                if characteristics["dataset_size"] == "small":
                    score += 5
                    reasons.append("Works well on small datasets")
                
                if characteristics["has_categorical"]:
                    score += 5
                    reasons.append("Handles categorical features well")
            
            # LightGBM scoring
            elif model == "LightGBM":
                score = 88  # Base score
                reasons.append("Fast training with excellent performance")
                
                if characteristics["dataset_size"] == "large":
                    score += 10
                    reasons.append("Optimized for large datasets")
                
                if characteristics["has_high_cardinality"]:
                    score += 5
                    reasons.append("Efficient with high-cardinality features")
            
            # Linear models scoring
            elif model in ["Logistic Regression", "Linear Regression", "Ridge Regression"]:
                score = 70  # Base score
                reasons.append("Simple, interpretable baseline model")
                
                if characteristics["dataset_size"] == "small":
                    score += 10
                    reasons.append("Good for small datasets")
                
                if characteristics["num_features"] < 50:
                    score += 5
                    reasons.append("Works well with moderate feature count")
            
            # Gradient Boosting scoring
            elif model == "Gradient Boosting":
                score = 82  # Base score
                reasons.append("Powerful ensemble method")
                
                if characteristics["dataset_size"] == "medium":
                    score += 5
                    reasons.append("Good balance of performance and speed")
            
            model_scores[model] = {
                "score": score,
                "reasons": reasons,
            }
        
        return model_scores
    
    def _get_default_hyperparameters(self, model: str, problem_type: str) -> Dict[str, Any]:
        """Get default hyperparameter suggestions for a model"""
        hyperparameters = {}
        
        if model == "XGBoost":
            hyperparameters = {
                "n_estimators": 100,
                "max_depth": 6,
                "learning_rate": 0.1,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "objective": "binary:logistic" if problem_type == "classification" else "reg:squarederror",
            }
        
        elif model == "Random Forest":
            hyperparameters = {
                "n_estimators": 100,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "max_features": "sqrt" if problem_type == "classification" else "auto",
            }
        
        elif model == "LightGBM":
            hyperparameters = {
                "n_estimators": 100,
                "max_depth": -1,
                "learning_rate": 0.1,
                "num_leaves": 31,
                "subsample": 0.8,
                "objective": "binary" if problem_type == "classification" else "regression",
            }
        
        elif model in ["Logistic Regression", "Linear Regression", "Ridge Regression"]:
            hyperparameters = {
                "alpha": 1.0 if "Ridge" in model else None,
                "max_iter": 1000,
            }
        
        elif model == "Gradient Boosting":
            hyperparameters = {
                "n_estimators": 100,
                "max_depth": 3,
                "learning_rate": 0.1,
                "subsample": 0.8,
            }
        
        return hyperparameters
    
    def get_recommendation_summary(self) -> str:
        """Get human-readable summary of recommendations"""
        if not self.recommendations:
            return "No model recommendations available"
        
        problem_type = self.recommendations.get("problem_type", "unknown")
        characteristics = self.recommendations.get("dataset_characteristics", {})
        models = self.recommendations.get("recommended_models", [])
        
        summary = f"""
AUTO-ML MODEL RECOMMENDATIONS
==============================
Problem Type: {problem_type.upper()}

Dataset Characteristics:
- Size: {characteristics.get('num_rows', 0):,} rows × {characteristics.get('num_features', 0)} features
- Dataset Scale: {characteristics.get('dataset_size', 'unknown')}
- Has Missing Values: {characteristics.get('has_missing_values', False)}
- Has Categorical Features: {characteristics.get('has_categorical', False)}

Top {len(models)} Recommended Models:
"""
        
        for i, model_info in enumerate(models, 1):
            summary += f"\n{i}. {model_info['model']} (Score: {model_info['score']})"
            summary += f"\n   Reasons:"
            for reason in model_info['reasons']:
                summary += f"\n   - {reason}"
            summary += "\n"
        
        return summary.strip()
