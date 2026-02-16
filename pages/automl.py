"""
AutoML Page - Model recommendations and feature engineering
"""
import streamlit as st
from typing import Optional, Dict, Any

def render(analysis_results: Optional[Dict[str, Any]]):
    """Render the AutoML page"""
    
    st.markdown("## 🤖 AutoML Recommendations")
    
    if analysis_results is None:
        st.info("👈 Upload a file to see ML model recommendations")
        return
    
    model_recs = analysis_results.get('model_recommendations', {})
    feature_suggestions = analysis_results.get('feature_suggestions', {})
    
    # Problem type detection
    st.markdown("### 🎯 Problem Type Detection")
    
    problem_type = model_recs.get('problem_type', 'Unknown')
    
    if problem_type == 'classification':
        st.success(f"✅ **Detected Problem Type:** Classification")
        st.markdown("Your target variable appears to be categorical. Recommended models are optimized for classification tasks.")
    elif problem_type == 'regression':
        st.info(f"📊 **Detected Problem Type:** Regression")
        st.markdown("Your target variable appears to be continuous. Recommended models are optimized for regression tasks.")
    else:
        st.warning("⚠️ **Problem Type:** Unknown (No target variable specified)")
        st.markdown("Upload data with a target variable to get specific model recommendations.")
    
    st.markdown("---")
    
    # Model recommendations
    st.markdown("### 🏆 Top Model Recommendations")
    
    recommended_models = model_recs.get('recommended_models', [])
    
    if recommended_models:
        for idx, model_info in enumerate(recommended_models, 1):
            model_name = model_info.get('model', 'Unknown')
            score = model_info.get('score', 0)
            reasons = model_info.get('reasons', [])
            hyperparams = model_info.get('hyperparameters', {})
            
            # Create an expander for each model
            with st.expander(f"**#{idx} - {model_name}** (Score: {score}/10)", expanded=(idx == 1)):
                st.markdown(f"**Recommendation Score:** {score}/10")
                
                st.markdown("**Why this model?**")
                for reason in reasons:
                    st.markdown(f"- {reason}")
                
                if hyperparams:
                    st.markdown("**Suggested Hyperparameters:**")
                    
                    # Display hyperparameters in columns
                    param_items = list(hyperparams.items())
                    cols = st.columns(2)
                    
                    for i, (param, value) in enumerate(param_items):
                        with cols[i % 2]:
                            st.code(f"{param}: {value}")
                
                # Add implementation hint
                st.markdown("**Quick Start Code:**")
                
                if 'XGBoost' in model_name:
                    code = f"""
import xgboost as xgb

model = xgb.XGBClassifier(
    {', '.join(f'{k}={v}' for k, v in list(hyperparams.items())[:3])}
)
model.fit(X_train, y_train)
"""
                elif 'Random Forest' in model_name:
                    code = f"""
from sklearn.ensemble import RandomForestClassifier

model = RandomForestClassifier(
    {', '.join(f'{k}={v}' for k, v in list(hyperparams.items())[:3])}
)
model.fit(X_train, y_train)
"""
                elif 'LightGBM' in model_name:
                    code = f"""
import lightgbm as lgb

model = lgb.LGBMClassifier(
    {', '.join(f'{k}={v}' for k, v in list(hyperparams.items())[:3])}
)
model.fit(X_train, y_train)
"""
                else:
                    code = f"# Use {model_name} with suggested hyperparameters"
                
                st.code(code, language='python')
    else:
        st.warning("No model recommendations available. Please specify a target variable.")
    
    st.markdown("---")
    
    # Feature engineering suggestions
    st.markdown("### 🔧 Feature Engineering Suggestions")
    
    if feature_suggestions:
        # Datetime features
        datetime_features = feature_suggestions.get('datetime_features', [])
        if datetime_features:
            with st.expander(f"📅 **Datetime Features** ({len(datetime_features)} suggestions)"):
                st.markdown("Extract temporal features from datetime columns:")
                for suggestion in datetime_features:
                    st.markdown(f"- {suggestion}")
        
        # Log transformations
        log_transforms = feature_suggestions.get('log_transforms', [])
        if log_transforms:
            with st.expander(f"📊 **Log Transformations** ({len(log_transforms)} suggestions)"):
                st.markdown("Apply log transformation to reduce skewness:")
                for suggestion in log_transforms:
                    st.markdown(f"- {suggestion}")
        
        # Binning
        binning_suggestions = feature_suggestions.get('binning', [])
        if binning_suggestions:
            with st.expander(f"📦 **Binning/Discretization** ({len(binning_suggestions)} suggestions)"):
                st.markdown("Convert continuous variables into categorical bins:")
                for suggestion in binning_suggestions:
                    st.markdown(f"- {suggestion}")
        
        # Interaction features
        interaction_features = feature_suggestions.get('interaction_features', [])
        if interaction_features:
            with st.expander(f"🔗 **Interaction Features** ({len(interaction_features)} suggestions)"):
                st.markdown("Create new features from feature interactions:")
                for suggestion in interaction_features:
                    st.markdown(f"- {suggestion}")
        
        # Encoding strategies
        encoding_strategies = feature_suggestions.get('encoding_strategies', [])
        if encoding_strategies:
            with st.expander(f"🔤 **Encoding Strategies** ({len(encoding_strategies)} suggestions)"):
                st.markdown("Recommended encoding methods for categorical variables:")
                for suggestion in encoding_strategies:
                    st.markdown(f"- {suggestion}")
        
        # Summary
        total_suggestions = sum([
            len(datetime_features),
            len(log_transforms),
            len(binning_suggestions),
            len(interaction_features),
            len(encoding_strategies)
        ])
        
        st.success(f"✅ **Total Feature Engineering Suggestions:** {total_suggestions}")
        
    else:
        st.info("No feature engineering suggestions available")
    
    st.markdown("---")
    
    # Additional tips
    st.markdown("### 💡 ML Best Practices")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        **Before Training:**
        - ✅ Handle missing values
        - ✅ Encode categorical variables
        - ✅ Scale/normalize features
        - ✅ Split data (train/test)
        - ✅ Address class imbalance (if any)
        """)
    
    with col2:
        st.markdown("""
        **During Training:**
        - ✅ Use cross-validation
        - ✅ Monitor overfitting
        - ✅ Tune hyperparameters
        - ✅ Track metrics
        - ✅ Save best model
        """)
