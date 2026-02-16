"""
Overview Page - Main dashboard with metrics and executive summary
Enhanced with premium UI and animations
"""
import streamlit as st
import pandas as pd
from typing import Optional, Dict, Any

def render(analysis_results: Optional[Dict[str, Any]], df: Optional[pd.DataFrame]):
    """Render the overview page"""
    
    if analysis_results is None:
        # Enhanced welcome screen with animations
        st.markdown("""
        <div style="text-align: center; padding: 3rem 0;">
            <div style="font-size: 5rem; animation: bounce 2s ease-in-out infinite;">
                📊
            </div>
            <h2 style="color: #667eea; margin-top: 1rem; font-size: 2.5rem;">Welcome to the Data Analysis Agent</h2>
            <p style="color: #a0aec0; font-size: 1.2rem; margin-top: 0.5rem;">Your AI-Powered Data Analysis Companion</p>
        </div>
        
        <style>
            @keyframes bounce {
                0%, 100% { transform: translateY(0); }
                50% { transform: translateY(-20px); }
            }
        </style>
        """, unsafe_allow_html=True)
        
        # Feature cards
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            <div class="insight-alert">
                <h3>🚀 Quick Start</h3>
                <p>Upload your data file using the sidebar and let AI do the heavy lifting!</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class="insight-alert">
                <h3>⚡ Lightning Fast</h3>
                <p>ScaleDown methodology reduces analysis time by 75% without sacrificing accuracy.</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            st.markdown("""
            <div class="insight-alert">
                <h3>🎯 Comprehensive</h3>
                <p>Get profiling, visualizations, anomaly detection, and ML recommendations in one go!</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Getting started guide
        st.markdown("### 📖 Getting Started")
        
        steps_col1, steps_col2 = st.columns(2)
        
        with steps_col1:
            st.markdown("""
            **1. 📁 Upload Your Data**
            - Supported formats: CSV, Parquet, SQLite
            - Use the file uploader in the sidebar
            
            **2. ⚙️ Configure Settings**
            - Enable ScaleDown for large datasets
            - Select target variable (optional)
            
            **3. ⏳ Wait for Analysis**
            - Watch real-time progress updates
            - Analysis completes in seconds
            """)
        
        with steps_col2:
            st.markdown("""
            **4. 📊 Explore Results**
            - Navigate through different sections
            - View charts, insights, and recommendations
            
            **5. 📄 Download Reports**
            - Get comprehensive HTML reports
            - Export JSON data for further analysis
            
            **6. 🎉 Make Data-Driven Decisions**
            - Act on AI-powered insights
            - Implement recommended ML models
            """)
        
        st.markdown("---")
        
        # Supported formats
        st.markdown("### 📦 Supported File Formats")
        
        format_col1, format_col2, format_col3 = st.columns(3)
        
        with format_col1:
            st.info("**📄 CSV Files**\n\nComma-separated values with automatic delimiter detection")
        
        with format_col2:
            st.info("**📦 Parquet Files**\n\nEfficient columnar format for large datasets")
        
        with format_col3:
            st.info("**🗄️ SQLite Databases**\n\nDatabase files (.db, .sqlite, .sqlite3)")
        
        # Show sample data preview if available
        if df is not None:
            st.markdown("---")
            st.markdown("### 📋 Data Preview")
            
            # Data info metrics
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("📊 Rows", f"{len(df):,}")
            with col2:
                st.metric("📋 Columns", len(df.columns))
            with col3:
                memory_mb = df.memory_usage(deep=True).sum() / 1024**2
                st.metric("💾 Memory", f"{memory_mb:.2f} MB")
            with col4:
                st.metric("🔢 Numeric Cols", len(df.select_dtypes(include=['number']).columns))
            
            # Data preview table
            st.dataframe(df.head(10), use_container_width=True, height=400)
            
            st.success("✅ Data loaded successfully! Analysis will begin automatically.")
        
        return
    
    # Analysis complete - show results with enhanced UI
    st.markdown("## 📊 Analysis Dashboard")
    
    # Metrics row with enhanced styling
    st.markdown("### 🎯 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Extract metrics from results
    profile = analysis_results.get('profile', {})
    overview = profile.get('overview', {})
    anomalies = analysis_results.get('anomalies', {})
    anomaly_summary = anomalies.get('summary', {})
    model_recs = analysis_results.get('model_recommendations', {})
    recommended_models = model_recs.get('recommended_models', [])
    metadata = analysis_results.get('metadata', {})
    
    with col1:
        rows_analyzed = overview.get('num_rows', 0)
        st.metric(
            "📊 Rows Analyzed",
            f"{rows_analyzed:,}",
            help="Number of rows processed in the analysis"
        )
    
    with col2:
        # Calculate memory saved percentage
        estimated_rows = metadata.get('estimated_rows', rows_analyzed)
        if estimated_rows > rows_analyzed:
            memory_saved = ((estimated_rows - rows_analyzed) / estimated_rows) * 100
            delta_text = f"+{memory_saved:.0f}% saved"
        else:
            memory_saved = 0
            delta_text = "Full dataset"
        
        st.metric(
            "⚡ Efficiency",
            f"{memory_saved:.1f}%",
            delta=delta_text,
            help="Percentage of memory saved using ScaleDown methodology"
        )
    
    with col3:
        total_anomalies = (
            anomaly_summary.get('total_outliers_zscore', 0) +
            anomaly_summary.get('total_anomalies_isolation_forest', 0)
        )
        anomaly_pct = (total_anomalies / rows_analyzed * 100) if rows_analyzed > 0 else 0
        st.metric(
            "🔍 Anomalies",
            f"{total_anomalies:,}",
            delta=f"{anomaly_pct:.1f}% of data",
            delta_color="inverse",
            help="Total anomalies detected using Z-score and Isolation Forest"
        )
    
    with col4:
        best_model = recommended_models[0]['model'] if recommended_models else "N/A"
        confidence = recommended_models[0].get('score', 0) if recommended_models else 0
        st.metric(
            "🤖 Best Model",
            best_model,
            delta=f"{confidence:.0f}% confidence" if confidence > 0 else None,
            help="Top recommended ML model for your data"
        )
    
    st.markdown("---")
    
    # Executive Summary with enhanced styling
    st.markdown("### 📋 Executive Summary")
    
    executive_summary = analysis_results.get('executive_summary', '')
    
    if executive_summary:
        st.markdown(f"""
        <div class="insight-alert">
            {executive_summary.replace(chr(10), '<br>')}
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("No executive summary available.")
    
    st.markdown("---")
    
    # Key Insights in a grid layout
    st.markdown("### 💡 Key Insights")
    
    insights = analysis_results.get('insights', [])
    
    if insights:
        # Display insights in a 2-column grid
        for i in range(0, len(insights[:6]), 2):
            col1, col2 = st.columns(2)
            
            with col1:
                if i < len(insights):
                    st.markdown(f"""
                    <div class="insight-alert">
                        <h4 style="color: #667eea; margin: 0 0 0.5rem 0;">💡 Insight {i+1}</h4>
                        <p style="margin: 0;">{insights[i]}</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            with col2:
                if i+1 < len(insights):
                    st.markdown(f"""
                    <div class="insight-alert">
                        <h4 style="color: #667eea; margin: 0 0 0.5rem 0;">💡 Insight {i+2}</h4>
                        <p style="margin: 0;">{insights[i+1]}</p>
                    </div>
                    """, unsafe_allow_html=True)
    else:
        st.info("No insights generated yet.")
    
    st.markdown("---")
    
    # Recommendations with priority badges
    st.markdown("### 🎯 Next Steps & Recommendations")
    
    recommendations = analysis_results.get('recommendations', [])
    
    if recommendations:
        for idx, rec in enumerate(recommendations[:5], 1):
            # Assign priority based on position
            if idx == 1:
                badge = "🔴 HIGH PRIORITY"
                badge_color = "#f56565"
            elif idx <= 3:
                badge = "🟡 MEDIUM PRIORITY"
                badge_color = "#ed8936"
            else:
                badge = "🟢 LOW PRIORITY"
                badge_color = "#48bb78"
            
            st.markdown(f"""
            <div class="insight-alert">
                <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                    <h4 style="color: #667eea; margin: 0;">Step {idx}</h4>
                    <span style="background: {badge_color}; color: white; padding: 0.25rem 0.75rem; border-radius: 12px; font-size: 0.75rem; font-weight: 600;">{badge}</span>
                </div>
                <p style="margin: 0;">{rec}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("No recommendations available.")
    
    # Quick stats in enhanced cards
    st.markdown("---")
    st.markdown("### 📈 Detailed Statistics")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.markdown("""
        <div class="insight-alert">
            <h4 style="color: #667eea; margin-top: 0;">📊 Data Quality</h4>
        </div>
        """, unsafe_allow_html=True)
        st.markdown(f"**Columns:** {overview.get('num_columns', 0)}")
        st.markdown(f"**Memory Usage:** {overview.get('memory_usage_mb', 0):.2f} MB")
        st.markdown(f"**Duplicates:** {overview.get('duplicate_percentage', 0):.2f}%")
        st.markdown(f"**Missing Values:** {overview.get('missing_percentage', 0):.2f}%")
    
    with col2:
        st.markdown("""
        <div class="insight-alert">
            <h4 style="color: #667eea; margin-top: 0;">📈 Analysis Results</h4>
        </div>
        """, unsafe_allow_html=True)
        visualizations = analysis_results.get('visualizations', {})
        charts = [k for k, v in visualizations.items() if v]
        st.markdown(f"**Charts Generated:** {len(charts)}")
        st.markdown(f"**Insights Found:** {len(insights)}")
        st.markdown(f"**Recommendations:** {len(recommendations)}")
        
        problem_type = model_recs.get('problem_type', 'Unknown')
        st.markdown(f"**Problem Type:** {problem_type.title()}")
    
    with col3:
        st.markdown("""
        <div class="insight-alert">
            <h4 style="color: #667eea; margin-top: 0;">🤖 ML Recommendations</h4>
        </div>
        """, unsafe_allow_html=True)
        if recommended_models:
            for idx, model in enumerate(recommended_models[:3], 1):
                st.markdown(f"**{idx}. {model['model']}** - {model.get('score', 0):.0f}%")
        else:
            st.markdown("*No ML recommendations available*")
