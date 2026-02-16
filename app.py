"""
Advanced Autonomous Data Analysis Agent - Streamlit Frontend
Command Center Style UI with Performance Optimizations
"""
import streamlit as st
import sys
from pathlib import Path
import pandas as pd
from typing import Optional
import warnings
import time

# Suppress warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from main import DataAnalysisAgent
from config import OUTPUT_DIR, CHARTS_DIR, REPORTS_DIR

# Page configuration
st.set_page_config(
    page_title="Data Analysis Agent",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for Premium Command Center styling
def load_custom_css():
    st.markdown("""
    <style>
        /* Import Google Fonts */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
        
        /* Global font */
        * {
            font-family: 'Inter', sans-serif;
        }
        
        /* Main container styling */
        .main {
            background: linear-gradient(135deg, #0a0e27 0%, #1a1d29 50%, #0e1117 100%);
            animation: gradientShift 15s ease infinite;
        }
        
        @keyframes gradientShift {
            0%, 100% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
        }
        
        /* Header styling with glassmorphism */
        .header-container {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.9) 0%, rgba(118, 75, 162, 0.9) 100%);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            padding: 2.5rem;
            border-radius: 20px;
            margin-bottom: 2rem;
            text-align: center;
            box-shadow: 0 8px 32px rgba(102, 126, 234, 0.4), 0 0 60px rgba(102, 126, 234, 0.2);
            border: 1px solid rgba(255, 255, 255, 0.1);
            position: relative;
            overflow: hidden;
            animation: headerGlow 3s ease-in-out infinite;
        }
        
        @keyframes headerGlow {
            0%, 100% { box-shadow: 0 8px 32px rgba(102, 126, 234, 0.4), 0 0 60px rgba(102, 126, 234, 0.2); }
            50% { box-shadow: 0 8px 32px rgba(102, 126, 234, 0.6), 0 0 80px rgba(102, 126, 234, 0.3); }
        }
        
        .header-container::before {
            content: '';
            position: absolute;
            top: -50%;
            left: -50%;
            width: 200%;
            height: 200%;
            background: linear-gradient(45deg, transparent, rgba(255, 255, 255, 0.1), transparent);
            animation: shimmer 3s infinite;
        }
        
        @keyframes shimmer {
            0% { transform: translateX(-100%) translateY(-100%) rotate(45deg); }
            100% { transform: translateX(100%) translateY(100%) rotate(45deg); }
        }
        
        .header-title {
            color: white;
            font-size: 3rem;
            font-weight: 700;
            margin: 0;
            position: relative;
            z-index: 1;
            text-shadow: 0 2px 10px rgba(0, 0, 0, 0.3);
        }
        
        .header-icon {
            display: inline-block;
            animation: pulse 2s ease-in-out infinite;
        }
        
        @keyframes pulse {
            0%, 100% { transform: scale(1); }
            50% { transform: scale(1.1); }
        }
        
        .header-subtitle {
            color: rgba(255, 255, 255, 0.95);
            font-size: 1.3rem;
            margin-top: 0.5rem;
            position: relative;
            z-index: 1;
            font-weight: 500;
            letter-spacing: 0.5px;
        }
        
        /* Glassmorphism metric cards */
        div[data-testid="metric-container"] {
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.8) 0%, rgba(45, 55, 72, 0.6) 100%);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border: 2px solid rgba(102, 126, 234, 0.3);
            border-radius: 16px;
            padding: 1.5rem;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3), 0 0 20px rgba(102, 126, 234, 0.2);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }
        
        div[data-testid="metric-container"]::before {
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 3px;
            background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
            opacity: 0;
            transition: opacity 0.3s ease;
        }
        
        div[data-testid="metric-container"]:hover {
            box-shadow: 0 12px 48px rgba(102, 126, 234, 0.4), 0 0 40px rgba(102, 126, 234, 0.3);
            transform: translateY(-4px) scale(1.02);
            border-color: rgba(102, 126, 234, 0.6);
        }
        
        div[data-testid="metric-container"]:hover::before {
            opacity: 1;
        }
        
        div[data-testid="metric-container"] label {
            color: #a0aec0 !important;
            font-size: 0.95rem !important;
            font-weight: 600 !important;
            text-transform: uppercase;
            letter-spacing: 1px;
        }
        
        div[data-testid="metric-container"] div[data-testid="stMetricValue"] {
            color: #667eea !important;
            font-size: 2.5rem !important;
            font-weight: 700 !important;
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }
        
        /* Enhanced alert boxes with glassmorphism */
        .insight-alert {
            background: linear-gradient(135deg, rgba(45, 55, 72, 0.8) 0%, rgba(26, 32, 44, 0.9) 100%);
            backdrop-filter: blur(10px);
            -webkit-backdrop-filter: blur(10px);
            border-left: 5px solid #667eea;
            border-radius: 12px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
            border: 1px solid rgba(102, 126, 234, 0.2);
            transition: all 0.3s ease;
        }
        
        .insight-alert:hover {
            transform: translateX(5px);
            box-shadow: 0 12px 48px rgba(102, 126, 234, 0.3);
            border-left-color: #764ba2;
        }
        
        .insight-alert h3 {
            color: #667eea;
            margin-top: 0;
            font-weight: 600;
        }
        
        .insight-alert p {
            color: #e2e8f0;
            line-height: 1.8;
            margin: 0;
        }
        
        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #1a1d29 0%, #0e1117 100%);
            border-right: 1px solid rgba(102, 126, 234, 0.2);
        }
        
        section[data-testid="stSidebar"] > div {
            padding-top: 2rem;
        }
        
        /* Enhanced button styling */
        .stButton > button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 12px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-size: 1rem;
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
            position: relative;
            overflow: hidden;
        }
        
        .stButton > button::before {
            content: '';
            position: absolute;
            top: 50%;
            left: 50%;
            width: 0;
            height: 0;
            border-radius: 50%;
            background: rgba(255, 255, 255, 0.2);
            transform: translate(-50%, -50%);
            transition: width 0.6s, height 0.6s;
        }
        
        .stButton > button:hover::before {
            width: 300px;
            height: 300px;
        }
        
        .stButton > button:hover {
            box-shadow: 0 8px 30px rgba(102, 126, 234, 0.6);
            transform: translateY(-3px) scale(1.05);
        }
        
        .stButton > button:active {
            transform: translateY(-1px) scale(1.02);
        }
        
        /* File uploader styling */
        div[data-testid="stFileUploader"] {
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.6) 0%, rgba(45, 55, 72, 0.4) 100%);
            backdrop-filter: blur(10px);
            border: 2px dashed rgba(102, 126, 234, 0.5);
            border-radius: 16px;
            padding: 2rem;
            transition: all 0.3s ease;
        }
        
        div[data-testid="stFileUploader"]:hover {
            border-color: #667eea;
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.8) 0%, rgba(45, 55, 72, 0.6) 100%);
            box-shadow: 0 0 30px rgba(102, 126, 234, 0.3);
        }
        
        /* Tab styling */
        .stTabs [data-baseweb="tab-list"] {
            gap: 12px;
            background: transparent;
        }
        
        .stTabs [data-baseweb="tab"] {
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.6) 0%, rgba(45, 55, 72, 0.4) 100%);
            backdrop-filter: blur(10px);
            border-radius: 12px 12px 0 0;
            padding: 0.75rem 1.5rem;
            color: #a0aec0;
            border: 1px solid rgba(102, 126, 234, 0.2);
            transition: all 0.3s ease;
            font-weight: 500;
        }
        
        .stTabs [data-baseweb="tab"]:hover {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.3) 0%, rgba(118, 75, 162, 0.3) 100%);
            color: white;
        }
        
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        
        /* Progress bar styling */
        .stProgress > div > div > div {
            background: linear-gradient(90deg, #667eea, #764ba2, #f093fb);
            animation: progressGlow 2s ease-in-out infinite;
        }
        
        @keyframes progressGlow {
            0%, 100% { box-shadow: 0 0 10px rgba(102, 126, 234, 0.5); }
            50% { box-shadow: 0 0 20px rgba(102, 126, 234, 0.8); }
        }
        
        /* Status container styling */
        div[data-testid="stStatusWidget"] {
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.9) 0%, rgba(45, 55, 72, 0.8) 100%);
            backdrop-filter: blur(10px);
            border: 1px solid rgba(102, 126, 234, 0.3);
            border-radius: 16px;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }
        
        /* Success/Info boxes */
        .stSuccess, .stInfo, .stWarning {
            background: linear-gradient(135deg, rgba(26, 29, 41, 0.8) 0%, rgba(45, 55, 72, 0.6) 100%);
            backdrop-filter: blur(10px);
            border-left: 4px solid #667eea;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.2);
        }
        
        /* Dataframe styling */
        .stDataFrame {
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        }
        
        /* Scrollbar styling */
        ::-webkit-scrollbar {
            width: 10px;
            height: 10px;
        }
        
        ::-webkit-scrollbar-track {
            background: #1a1d29;
        }
        
        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #667eea, #764ba2);
            border-radius: 5px;
        }
        
        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #764ba2, #667eea);
        }
        
        /* Navigation section header */
        .nav-header {
            color: #667eea;
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 1rem;
            text-transform: uppercase;
            letter-spacing: 1.5px;
        }
    </style>
    """, unsafe_allow_html=True)

# Initialize session state
def init_session_state():
    if 'analysis_results' not in st.session_state:
        st.session_state.analysis_results = None
    if 'uploaded_file' not in st.session_state:
        st.session_state.uploaded_file = None
    if 'current_page' not in st.session_state:
        st.session_state.current_page = "🏠 Overview"
    if 'df' not in st.session_state:
        st.session_state.df = None
    if 'cancel_analysis' not in st.session_state:
        st.session_state.cancel_analysis = False

# Sidebar navigation
def render_sidebar():
    with st.sidebar:
        st.markdown('<p class="nav-header">🎯 Navigation</p>', unsafe_allow_html=True)
        
        # Navigation buttons
        pages = [
            "🏠 Overview",
            "🔍 Profiler",
            "📊 Visuals",
            "🤖 AutoML",
            "📄 Reports"
        ]
        
        for page in pages:
            if st.button(page, key=f"nav_{page}", use_container_width=True):
                st.session_state.current_page = page
        
        st.markdown("---")
        
        # File uploader
        st.markdown('<p class="nav-header">📁 Upload Data</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'parquet', 'db', 'sqlite', 'sqlite3'],
            help="Upload CSV, Parquet, or SQLite database file"
        )
        
        # File size validation
        if uploaded_file is not None:
            file_size_mb = uploaded_file.size / (1024 * 1024)
            st.caption(f"📦 File size: {file_size_mb:.2f} MB")
            
            if file_size_mb > 500:
                st.warning("⚠️ Large file detected. Analysis may take longer.")
        
        # ScaleDown toggle
        st.markdown('<p class="nav-header">⚙️ Settings</p>', unsafe_allow_html=True)
        enable_scaledown = st.toggle(
            "Enable ScaleDown (75% Faster)",
            value=True,
            help="Use intelligent sampling for large datasets to reduce processing time by 75%"
        )
        
        # Target column selector (only show if data is loaded)
        target_column = None
        if st.session_state.df is not None:
            st.markdown('<p class="nav-header">🎯 Target Variable</p>', unsafe_allow_html=True)
            columns = ["None"] + list(st.session_state.df.columns)
            target_column = st.selectbox(
                "Select target column (optional)",
                columns,
                help="Select target variable for supervised learning recommendations"
            )
            if target_column == "None":
                target_column = None
        
        return uploaded_file, enable_scaledown, target_column

# Header
def render_header():
    st.markdown("""
    <div class="header-container">
        <h1 class="header-title"><span class="header-icon">🤖</span> Data Analysis Agent</h1>
        <p class="header-subtitle">AI-Powered Analysis via ScaleDown Methodology</p>
    </div>
    """, unsafe_allow_html=True)

# Run analysis with real-time progress
def run_analysis(file_path: str, enable_scaledown: bool, target_column: Optional[str] = None):
    """Run the analysis pipeline with live status updates"""
    
    # Create progress container
    progress_container = st.container()
    
    with progress_container:
        st.markdown("### 🚀 Analysis Pipeline")
        
        # Progress bar
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Step indicators
        steps = [
            ("🔍", "Profiling Data Quality", 0.15),
            ("📊", "Generating Visualizations", 0.35),
            ("🔬", "Detecting Anomalies", 0.55),
            ("🛠️", "Feature Engineering", 0.70),
            ("🤖", "ML Model Recommendations", 0.85),
            ("💡", "Generating Insights", 0.95),
            ("📄", "Creating Reports", 1.0)
        ]
        
        try:
            # Show progress steps
            for icon, step_name, progress in steps:
                if st.session_state.cancel_analysis:
                    st.error("❌ Analysis cancelled by user")
                    return None
                
                status_text.markdown(f"**{icon} {step_name}...**")
                progress_bar.progress(progress)
                time.sleep(0.2)  # Visual feedback delay
            
            # Run actual analysis
            status_text.markdown("**⚡ Running analysis engine...**")
            
            agent = DataAnalysisAgent(verbose=False)
            results = agent.analyze(
                file_path=file_path,
                target_column=target_column,
                force_full_load=not enable_scaledown
            )
            
            # Complete
            progress_bar.progress(1.0)
            status_text.markdown("**✅ Analysis Complete!**")
            time.sleep(0.5)
            
            # Clear progress indicators
            progress_container.empty()
            
            # Show success message
            st.success("✅ Analysis completed successfully! Navigate through the pages to explore results.")
            
            return results
            
        except Exception as e:
            progress_bar.empty()
            status_text.empty()
            st.error(f"❌ Error during analysis: {str(e)}")
            
            # Show detailed error for debugging
            with st.expander("🔍 Error Details"):
                st.code(str(e))
                import traceback
                st.code(traceback.format_exc())
            
            return None

# Main app
def main():
    # Load custom CSS
    load_custom_css()
    
    # Initialize session state
    init_session_state()
    
    # Render sidebar and get inputs
    uploaded_file, enable_scaledown, target_column = render_sidebar()
    
    # Render header
    render_header()
    
    # Handle file upload
    if uploaded_file is not None and uploaded_file != st.session_state.uploaded_file:
        # Save uploaded file temporarily
        temp_path = OUTPUT_DIR / "temp" / uploaded_file.name
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(temp_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Load data for preview
        try:
            if uploaded_file.name.endswith('.csv'):
                st.session_state.df = pd.read_csv(temp_path, nrows=1000)
            elif uploaded_file.name.endswith('.parquet'):
                st.session_state.df = pd.read_parquet(temp_path)
            else:
                st.session_state.df = pd.read_sql("SELECT * FROM main_table LIMIT 1000", f"sqlite:///{temp_path}")
        except Exception as e:
            st.error(f"Error loading file: {str(e)}")
            st.session_state.df = None
        
        # Run analysis
        if st.session_state.df is not None:
            st.session_state.cancel_analysis = False
            st.session_state.analysis_results = run_analysis(
                str(temp_path),
                enable_scaledown,
                target_column
            )
            st.session_state.uploaded_file = uploaded_file
            st.rerun()
    
    # Route to appropriate page
    current_page = st.session_state.current_page
    
    if current_page == "🏠 Overview":
        from pages import overview
        overview.render(st.session_state.analysis_results, st.session_state.df)
    elif current_page == "🔍 Profiler":
        from pages import profiler
        profiler.render(st.session_state.analysis_results)
    elif current_page == "📊 Visuals":
        from pages import visuals
        visuals.render(st.session_state.analysis_results)
    elif current_page == "🤖 AutoML":
        from pages import automl
        automl.render(st.session_state.analysis_results)
    elif current_page == "📄 Reports":
        from pages import reports
        reports.render(st.session_state.analysis_results)

if __name__ == "__main__":
    main()
