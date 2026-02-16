"""
Reports Page - Download reports and view summary
"""
import streamlit as st
from typing import Optional, Dict, Any
from pathlib import Path

def render(analysis_results: Optional[Dict[str, Any]]):
    """Render the reports page"""
    
    st.markdown("## 📄 Reports & Downloads")
    
    if analysis_results is None:
        st.info("👈 Upload a file to generate reports")
        return
    
    report_paths = analysis_results.get('report_paths', {})
    
    if not report_paths:
        st.warning("No reports available")
        return
    
    # Report summary
    st.markdown("### 📊 Generated Reports")
    
    col1, col2 = st.columns(2)
    
    with col1:
        # HTML Report
        html_path = report_paths.get('html')
        if html_path:
            st.success("✅ **HTML Report** - Interactive web report")
            st.markdown(f"📁 `{Path(html_path).name}`")
            
            # Read HTML file for download
            try:
                with open(html_path, 'r', encoding='utf-8') as f:
                    html_content = f.read()
                
                st.download_button(
                    label="📥 Download HTML Report",
                    data=html_content,
                    file_name=Path(html_path).name,
                    mime="text/html",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error reading HTML report: {str(e)}")
    
    with col2:
        # JSON Report
        json_path = report_paths.get('json')
        if json_path:
            st.success("✅ **JSON Report** - Structured data export")
            st.markdown(f"📁 `{Path(json_path).name}`")
            
            # Read JSON file for download
            try:
                with open(json_path, 'r', encoding='utf-8') as f:
                    json_content = f.read()
                
                st.download_button(
                    label="📥 Download JSON Report",
                    data=json_content,
                    file_name=Path(json_path).name,
                    mime="application/json",
                    use_container_width=True
                )
            except Exception as e:
                st.error(f"Error reading JSON report: {str(e)}")
    
    st.markdown("---")
    
    # Key insights summary
    st.markdown("### 💡 Key Insights Summary")
    
    insights = analysis_results.get('insights', [])
    
    if insights:
        for i, insight in enumerate(insights, 1):
            st.markdown(f"{i}. {insight}")
    else:
        st.info("No insights available")
    
    st.markdown("---")
    
    # Recommendations summary
    st.markdown("### 🎯 Recommendations Summary")
    
    recommendations = analysis_results.get('recommendations', [])
    
    if recommendations:
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f"{i}. {rec}")
    else:
        st.info("No recommendations available")
    
    st.markdown("---")
    
    # Charts location
    st.markdown("### 📊 Visualizations")
    
    from config import CHARTS_DIR
    
    chart_files = list(CHARTS_DIR.glob("*.png"))
    
    st.info(f"📁 **Charts Directory:** `{CHARTS_DIR}`")
    st.markdown(f"**Total charts generated:** {len(chart_files)}")
    
    if chart_files:
        st.markdown("**Available charts:**")
        
        # Group by type
        chart_types = {}
        for chart in chart_files:
            chart_type = chart.stem.split('_')[0]
            if chart_type not in chart_types:
                chart_types[chart_type] = []
            chart_types[chart_type].append(chart.name)
        
        cols = st.columns(2)
        col_idx = 0
        
        for chart_type, charts in chart_types.items():
            with cols[col_idx % 2]:
                st.markdown(f"**{chart_type.title()}** ({len(charts)} charts)")
            col_idx += 1
    
    st.markdown("---")
    
    # Analysis metadata
    st.markdown("### ℹ️ Analysis Metadata")
    
    metadata = analysis_results.get('metadata', {})
    profile = analysis_results.get('profile', {})
    overview = profile.get('overview', {})
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("**Dataset Info**")
        st.markdown(f"- Rows: {overview.get('num_rows', 0):,}")
        st.markdown(f"- Columns: {overview.get('num_columns', 0)}")
        st.markdown(f"- Memory: {overview.get('memory_usage_mb', 0):.2f} MB")
    
    with col2:
        st.markdown("**File Info**")
        st.markdown(f"- Size: {metadata.get('file_size_mb', 0):.2f} MB")
        st.markdown(f"- Format: {metadata.get('file_format', 'Unknown')}")
        st.markdown(f"- Estimated Rows: {metadata.get('estimated_rows', 0):,}")
    
    with col3:
        st.markdown("**Analysis Results**")
        model_recs = analysis_results.get('model_recommendations', {})
        st.markdown(f"- Problem Type: {model_recs.get('problem_type', 'Unknown').title()}")
        st.markdown(f"- Insights: {len(insights)}")
        st.markdown(f"- Recommendations: {len(recommendations)}")
    
    st.markdown("---")
    
    # Export options
    st.markdown("### 💾 Additional Export Options")
    
    st.markdown("""
    **Available Outputs:**
    - 📄 **HTML Report** - Comprehensive web-based report with visualizations
    - 📋 **JSON Report** - Structured data for programmatic access
    - 📊 **PNG Charts** - Individual visualization files
    - 📝 **Analysis Log** - Detailed execution log
    
    **How to Use:**
    1. Download reports using the buttons above
    2. Access charts from the Visuals page
    3. View logs in `outputs/analysis.log`
    4. Integrate JSON data into your workflows
    """)
    
    # Log file info
    from config import LOGGING_CONFIG
    log_file = LOGGING_CONFIG.get('log_file')
    
    if log_file and Path(log_file).exists():
        st.info(f"📝 **Analysis Log:** `{log_file}`")
