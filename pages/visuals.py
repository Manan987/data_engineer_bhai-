"""
Visuals Page - Chart gallery with tabs
"""
import streamlit as st
from typing import Optional, Dict, Any
from pathlib import Path
import os

def render(analysis_results: Optional[Dict[str, Any]]):
    """Render the visuals page"""
    
    st.markdown("## 📊 Visual Gallery")
    
    if analysis_results is None:
        st.info("👈 Upload a file to see visualizations")
        return
    
    visualizations = analysis_results.get('visualizations', {})
    
    if not visualizations:
        st.warning("No visualizations available")
        return
    
    # Get all chart paths from the charts directory
    from config import CHARTS_DIR
    
    chart_files = list(CHARTS_DIR.glob("*.png"))
    
    if not chart_files:
        st.warning("No chart files found")
        return
    
    # Organize charts by type
    distribution_charts = [f for f in chart_files if 'distribution' in f.name]
    boxplot_charts = [f for f in chart_files if 'boxplot' in f.name]
    categorical_charts = [f for f in chart_files if 'categorical' in f.name]
    correlation_charts = [f for f in chart_files if 'correlation' in f.name or 'heatmap' in f.name]
    scatter_charts = [f for f in chart_files if 'scatter' in f.name]
    timeseries_charts = [f for f in chart_files if 'timeseries' in f.name or 'time' in f.name]
    
    # Create tabs
    tabs = st.tabs(["📈 Univariate", "📊 Bivariate", "🔗 Correlations", "📉 All Charts"])
    
    # Univariate tab
    with tabs[0]:
        st.markdown("### Distribution Plots")
        
        if distribution_charts:
            # Display in columns
            cols = st.columns(2)
            for idx, chart_path in enumerate(distribution_charts):
                with cols[idx % 2]:
                    st.image(str(chart_path), use_container_width=True)
                    st.caption(chart_path.stem.replace('_', ' ').title())
        else:
            st.info("No distribution plots available")
        
        st.markdown("---")
        st.markdown("### Box Plots (Outlier Detection)")
        
        if boxplot_charts:
            cols = st.columns(2)
            for idx, chart_path in enumerate(boxplot_charts):
                with cols[idx % 2]:
                    st.image(str(chart_path), use_container_width=True)
                    st.caption(chart_path.stem.replace('_', ' ').title())
        else:
            st.info("No box plots available")
        
        st.markdown("---")
        st.markdown("### Categorical Distributions")
        
        if categorical_charts:
            cols = st.columns(2)
            for idx, chart_path in enumerate(categorical_charts):
                with cols[idx % 2]:
                    st.image(str(chart_path), use_container_width=True)
                    st.caption(chart_path.stem.replace('_', ' ').title())
        else:
            st.info("No categorical plots available")
    
    # Bivariate tab
    with tabs[1]:
        st.markdown("### Scatter Plots & Relationships")
        
        if scatter_charts:
            cols = st.columns(2)
            for idx, chart_path in enumerate(scatter_charts):
                with cols[idx % 2]:
                    st.image(str(chart_path), use_container_width=True)
                    st.caption(chart_path.stem.replace('_', ' ').title())
        else:
            st.info("No scatter plots available")
        
        if timeseries_charts:
            st.markdown("---")
            st.markdown("### Time Series Analysis")
            
            for chart_path in timeseries_charts:
                st.image(str(chart_path), use_container_width=True)
                st.caption(chart_path.stem.replace('_', ' ').title())
    
    # Correlations tab
    with tabs[2]:
        st.markdown("### Correlation Heatmap")
        
        if correlation_charts:
            for chart_path in correlation_charts:
                st.image(str(chart_path), use_container_width=True)
                st.caption("Feature Correlation Matrix")
                
                # Show interpretation
                st.markdown("""
                **How to read this heatmap:**
                - 🔴 **Red/Dark colors**: Strong positive correlation (close to +1)
                - 🔵 **Blue/Light colors**: Strong negative correlation (close to -1)
                - ⚪ **White/Neutral colors**: Weak or no correlation (close to 0)
                
                **What to look for:**
                - Highly correlated features (>0.7 or <-0.7) may indicate redundancy
                - Strong correlations with target variable suggest important features
                """)
        else:
            st.info("No correlation heatmap available")
    
    # All charts tab
    with tabs[3]:
        st.markdown("### All Generated Charts")
        st.markdown(f"**Total charts:** {len(chart_files)}")
        
        # Display all charts in a grid
        cols = st.columns(2)
        for idx, chart_path in enumerate(sorted(chart_files)):
            with cols[idx % 2]:
                st.image(str(chart_path), use_container_width=True)
                st.caption(chart_path.stem.replace('_', ' ').title())
    
    # Download section
    st.markdown("---")
    st.markdown("### 💾 Download Charts")
    
    st.info(f"📁 All charts are saved in: `{CHARTS_DIR}`")
    st.markdown(f"You can find {len(chart_files)} chart files in the output directory.")
