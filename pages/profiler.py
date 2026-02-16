"""
Profiler Page - Data quality and profiling information
"""
import streamlit as st
from typing import Optional, Dict, Any
import pandas as pd

def render(analysis_results: Optional[Dict[str, Any]]):
    """Render the profiler page"""
    
    st.markdown("## 🔍 Data Profiler")
    
    if analysis_results is None:
        st.info("👈 Upload a file to see data profiling results")
        return
    
    profile = analysis_results.get('profile', {})
    
    if not profile:
        st.warning("No profiling data available")
        return
    
    # Overview section
    st.markdown("### 📊 Dataset Overview")
    
    overview = profile.get('overview', {})
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rows", f"{overview.get('num_rows', 0):,}")
    with col2:
        st.metric("Columns", overview.get('num_columns', 0))
    with col3:
        st.metric("Memory", f"{overview.get('memory_usage_mb', 0):.2f} MB")
    with col4:
        st.metric("Duplicates", f"{overview.get('duplicate_percentage', 0):.2f}%")
    
    st.markdown("---")
    
    # Data types
    st.markdown("### 📋 Data Types Distribution")
    
    type_counts = profile.get('type_counts', {})
    
    if type_counts:
        col1, col2 = st.columns(2)
        
        with col1:
            for dtype, count in type_counts.items():
                st.markdown(f"- **{dtype}:** {count} columns")
        
        with col2:
            # Create a simple bar chart
            df_types = pd.DataFrame({
                'Data Type': list(type_counts.keys()),
                'Count': list(type_counts.values())
            })
            st.bar_chart(df_types.set_index('Data Type'))
    
    st.markdown("---")
    
    # Column details
    st.markdown("### 📝 Column Details")
    
    column_details = profile.get('column_details', {})
    
    if column_details:
        # Create a DataFrame for better display
        details_list = []
        
        for col_name, details in column_details.items():
            details_list.append({
                'Column': col_name,
                'Type': details.get('dtype', 'Unknown'),
                'Missing %': f"{details.get('missing_percentage', 0):.2f}%",
                'Unique': details.get('unique_count', 0),
                'Cardinality': details.get('cardinality', 'N/A')
            })
        
        df_details = pd.DataFrame(details_list)
        st.dataframe(df_details, use_container_width=True, hide_index=True)
    
    st.markdown("---")
    
    # Data quality issues
    st.markdown("### ⚠️ Data Quality Issues")
    
    quality_issues = profile.get('quality_issues', {})
    
    if quality_issues:
        # High missing values
        high_missing = quality_issues.get('high_missing_columns', [])
        if high_missing:
            st.warning(f"**High Missing Values:** {len(high_missing)} columns have >5% missing values")
            with st.expander("Show columns with high missing values"):
                for col in high_missing:
                    st.markdown(f"- {col}")
        
        # High cardinality
        high_cardinality = quality_issues.get('high_cardinality_columns', [])
        if high_cardinality:
            st.warning(f"**High Cardinality:** {len(high_cardinality)} columns have >50 unique values")
            with st.expander("Show high cardinality columns"):
                for col in high_cardinality:
                    st.markdown(f"- {col}")
        
        # Skewed distributions
        skewed_columns = quality_issues.get('skewed_columns', [])
        if skewed_columns:
            st.info(f"**Skewed Distributions:** {len(skewed_columns)} columns are highly skewed")
            with st.expander("Show skewed columns"):
                for col in skewed_columns:
                    st.markdown(f"- {col}")
        
        if not high_missing and not high_cardinality and not skewed_columns:
            st.success("✅ No major data quality issues detected!")
    else:
        st.success("✅ No data quality issues detected!")
    
    st.markdown("---")
    
    # Statistical summary
    st.markdown("### 📈 Statistical Summary")
    
    statistics = analysis_results.get('statistics', {})
    
    if statistics:
        numeric_stats = statistics.get('numeric_summary', {})
        
        if numeric_stats:
            st.markdown("**Numeric Columns**")
            
            # Convert to DataFrame for better display
            stats_df = pd.DataFrame(numeric_stats).T
            st.dataframe(stats_df, use_container_width=True)
    
    # Correlations
    st.markdown("---")
    st.markdown("### 🔗 High Correlations")
    
    correlations = profile.get('correlations', {})
    high_correlations = correlations.get('high_correlations', [])
    
    if high_correlations:
        st.warning(f"Found {len(high_correlations)} pairs of highly correlated features (>0.7)")
        
        with st.expander("Show correlation pairs"):
            for corr in high_correlations[:10]:  # Show top 10
                st.markdown(f"- **{corr['feature1']}** ↔ **{corr['feature2']}**: {corr['correlation']:.3f}")
    else:
        st.success("✅ No high correlations detected")
