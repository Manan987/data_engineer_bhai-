"""
Visualizer Agent - Generates relevant charts and visualizations automatically
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from typing import Dict, List, Any, Optional
import base64
from io import BytesIO
import logging

from config import VISUALIZER_CONFIG

logger = logging.getLogger(__name__)


class VisualizerAgent:
    """
    Visualizer Agent: Generates relevant Seaborn/Plotly charts automatically.
    Creates correlation heatmaps, distribution plots, and other visualizations.
    """
    
    def __init__(self, config: Optional[Dict] = None, output_dir: Optional[Path] = None):
        self.config = config or VISUALIZER_CONFIG
        self.output_dir = output_dir or Path("outputs/charts")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style(self.config["style"])
        plt.rcParams['figure.figsize'] = self.config["figure_size"]
        plt.rcParams['figure.dpi'] = self.config["dpi"]
        
        self.generated_charts = []
        
    def visualize(self, df: pd.DataFrame, profile_results: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Generate all relevant visualizations automatically.
        
        Args:
            df: DataFrame to visualize
            profile_results: Optional profiling results from ProfilerAgent
            
        Returns:
            Dictionary of chart paths and metadata
        """
        logger.info("Generating visualizations")
        
        visualizations = {
            "correlation_heatmap": None,
            "distribution_plots": [],
            "categorical_plots": [],
            "boxplots": [],
            "time_series": [],
            "scatter_plots": [],
        }
        
        # 1. Correlation heatmap
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            visualizations["correlation_heatmap"] = self._create_correlation_heatmap(df[numeric_cols])
        
        # 2. Distribution plots for numeric columns
        for col in numeric_cols[:10]:  # Limit to first 10
            chart_path = self._create_distribution_plot(df, col)
            visualizations["distribution_plots"].append(chart_path)
        
        # 3. Categorical plots
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols[:5]:  # Limit to first 5
            if df[col].nunique() <= self.config["max_categories"]:
                chart_path = self._create_categorical_plot(df, col)
                visualizations["categorical_plots"].append(chart_path)
        
        # 4. Box plots for outlier detection
        for col in numeric_cols[:8]:  # Limit to first 8
            chart_path = self._create_boxplot(df, col)
            visualizations["boxplots"].append(chart_path)
        
        # 5. Time series plots (if datetime columns exist)
        datetime_cols = df.select_dtypes(include=['datetime64']).columns
        if len(datetime_cols) > 0 and len(numeric_cols) > 0:
            for date_col in datetime_cols[:2]:
                for num_col in numeric_cols[:3]:
                    chart_path = self._create_time_series(df, date_col, num_col)
                    visualizations["time_series"].append(chart_path)
        
        # 6. Scatter plots for top correlations
        if profile_results and "relationships" in profile_results:
            high_corrs = profile_results["relationships"].get("high_correlations", [])
            for corr_pair in high_corrs[:5]:  # Top 5 correlations
                chart_path = self._create_scatter_plot(
                    df, 
                    corr_pair["column1"], 
                    corr_pair["column2"]
                )
                visualizations["scatter_plots"].append(chart_path)
        
        return visualizations
    
    def _create_correlation_heatmap(self, df_numeric: pd.DataFrame) -> str:
        """Create correlation heatmap"""
        fig, ax = plt.subplots(figsize=(12, 10))
        
        corr_matrix = df_numeric.corr()
        
        sns.heatmap(
            corr_matrix,
            annot=True,
            fmt='.2f',
            cmap='coolwarm',
            center=0,
            square=True,
            linewidths=1,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )
        
        plt.title('Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
        plt.tight_layout()
        
        chart_path = self.output_dir / "correlation_heatmap.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Created correlation heatmap: {chart_path}")
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def _create_distribution_plot(self, df: pd.DataFrame, column: str) -> str:
        """Create distribution plot with histogram and KDE"""
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Histogram
        axes[0].hist(df[column].dropna(), bins=30, edgecolor='black', alpha=0.7)
        axes[0].set_title(f'Histogram: {column}', fontweight='bold')
        axes[0].set_xlabel(column)
        axes[0].set_ylabel('Frequency')
        axes[0].grid(alpha=0.3)
        
        # KDE plot
        df[column].dropna().plot(kind='kde', ax=axes[1], linewidth=2)
        axes[1].set_title(f'KDE Plot: {column}', fontweight='bold')
        axes[1].set_xlabel(column)
        axes[1].set_ylabel('Density')
        axes[1].grid(alpha=0.3)
        
        plt.tight_layout()
        
        chart_path = self.output_dir / f"distribution_{column}.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def _create_categorical_plot(self, df: pd.DataFrame, column: str) -> str:
        """Create count plot for categorical variables"""
        fig, ax = plt.subplots(figsize=(12, 6))
        
        value_counts = df[column].value_counts().head(self.config["max_categories"])
        
        sns.barplot(
            x=value_counts.values,
            y=value_counts.index,
            palette=self.config["color_palette"],
            ax=ax
        )
        
        ax.set_title(f'Count Plot: {column}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Count')
        ax.set_ylabel(column)
        ax.grid(axis='x', alpha=0.3)
        
        # Add value labels
        for i, v in enumerate(value_counts.values):
            ax.text(v, i, f' {v:,}', va='center')
        
        plt.tight_layout()
        
        chart_path = self.output_dir / f"categorical_{column}.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def _create_boxplot(self, df: pd.DataFrame, column: str) -> str:
        """Create boxplot for outlier visualization"""
        fig, ax = plt.subplots(figsize=(10, 6))
        
        sns.boxplot(
            data=df,
            y=column,
            palette=self.config["color_palette"],
            ax=ax
        )
        
        ax.set_title(f'Box Plot: {column}', fontsize=14, fontweight='bold')
        ax.set_ylabel(column)
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        
        chart_path = self.output_dir / f"boxplot_{column}.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def _create_time_series(self, df: pd.DataFrame, date_col: str, value_col: str) -> str:
        """Create time series plot"""
        df_sorted = df[[date_col, value_col]].dropna().sort_values(date_col)
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        ax.plot(df_sorted[date_col], df_sorted[value_col], linewidth=2, marker='o', markersize=3)
        ax.set_title(f'Time Series: {value_col} over {date_col}', fontsize=14, fontweight='bold')
        ax.set_xlabel(date_col)
        ax.set_ylabel(value_col)
        ax.grid(alpha=0.3)
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        
        chart_path = self.output_dir / f"timeseries_{date_col}_{value_col}.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def _create_scatter_plot(self, df: pd.DataFrame, col1: str, col2: str) -> str:
        """Create scatter plot for two variables"""
        fig, ax = plt.subplots(figsize=(10, 8))
        
        ax.scatter(df[col1], df[col2], alpha=0.6, edgecolors='black', linewidth=0.5)
        ax.set_title(f'Scatter Plot: {col1} vs {col2}', fontsize=14, fontweight='bold')
        ax.set_xlabel(col1)
        ax.set_ylabel(col2)
        ax.grid(alpha=0.3)
        
        # Add regression line
        z = np.polyfit(df[col1].dropna(), df[col2].dropna(), 1)
        p = np.poly1d(z)
        ax.plot(df[col1], p(df[col1]), "r--", linewidth=2, label='Trend Line')
        ax.legend()
        
        plt.tight_layout()
        
        chart_path = self.output_dir / f"scatter_{col1}_{col2}.png"
        plt.savefig(chart_path, bbox_inches='tight')
        plt.close()
        
        self.generated_charts.append(str(chart_path))
        return str(chart_path)
    
    def create_interactive_plotly_chart(self, df: pd.DataFrame, chart_type: str, **kwargs) -> str:
        """Create interactive Plotly chart"""
        if chart_type == "scatter_matrix":
            numeric_cols = df.select_dtypes(include=[np.number]).columns[:5]
            fig = px.scatter_matrix(df, dimensions=numeric_cols, title="Scatter Matrix")
        
        elif chart_type == "correlation_heatmap":
            corr = df.select_dtypes(include=[np.number]).corr()
            fig = px.imshow(
                corr,
                text_auto=True,
                aspect="auto",
                color_continuous_scale='RdBu_r',
                title="Interactive Correlation Heatmap"
            )
        
        else:
            logger.warning(f"Unknown chart type: {chart_type}")
            return None
        
        chart_path = self.output_dir / f"interactive_{chart_type}.html"
        fig.write_html(chart_path)
        
        logger.info(f"Created interactive chart: {chart_path}")
        return str(chart_path)
    
    def encode_chart_to_base64(self, chart_path: str) -> str:
        """Encode chart image to base64 for embedding in reports"""
        with open(chart_path, 'rb') as f:
            img_data = f.read()
        return base64.b64encode(img_data).decode('utf-8')
    
    def get_all_charts(self) -> List[str]:
        """Get list of all generated chart paths"""
        return self.generated_charts
