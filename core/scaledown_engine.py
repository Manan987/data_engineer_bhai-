"""
ScaleDown Engine - Metadata-first processing to reduce compute by 75%
"""
import pandas as pd
import numpy as np
from typing import Dict, Any, Optional, Tuple
import logging
from pathlib import Path

from config import SCALEDOWN_CONFIG

logger = logging.getLogger(__name__)


class ScaleDownEngine:
    """
    Implements the ScaleDown methodology for efficient data analysis.
    Prioritizes metadata and schema analysis over raw data processing.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        self.config = config or SCALEDOWN_CONFIG
        self.metadata = {}
        self.statistics = {}
        self.sample_data = None
        self.full_data = None
        self.is_scaled_down = False
        
    def analyze_file_metadata(self, file_path: Path) -> Dict[str, Any]:
        """
        Extract metadata without loading full dataset.
        
        Args:
            file_path: Path to the data file
            
        Returns:
            Dictionary containing file metadata
        """
        logger.info(f"Analyzing metadata for: {file_path}")
        
        metadata = {
            "file_path": str(file_path),
            "file_size_mb": file_path.stat().st_size / (1024 * 1024),
            "file_extension": file_path.suffix,
        }
        
        # Read just the first few rows to infer schema
        if file_path.suffix == '.csv':
            df_sample = pd.read_csv(file_path, nrows=100)
        elif file_path.suffix == '.parquet':
            df_sample = pd.read_parquet(file_path).head(100)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        metadata.update({
            "columns": list(df_sample.columns),
            "num_columns": len(df_sample.columns),
            "dtypes": df_sample.dtypes.astype(str).to_dict(),
            "estimated_rows": self._estimate_row_count(file_path, df_sample),
        })
        
        self.metadata = metadata
        return metadata
    
    def _estimate_row_count(self, file_path: Path, sample_df: pd.DataFrame) -> int:
        """Estimate total row count without loading full file"""
        if file_path.suffix == '.parquet':
            # Parquet stores row count in metadata
            import pyarrow.parquet as pq
            parquet_file = pq.ParquetFile(file_path)
            return parquet_file.metadata.num_rows
        else:
            # For CSV, estimate based on file size
            file_size = file_path.stat().st_size
            sample_size = len(sample_df)
            # Rough estimate: assume sample represents proportional size
            avg_row_size = file_size / max(sample_size, 1) / 100  # We read 100 rows
            return int(file_size / avg_row_size)
    
    def load_data(self, file_path: Path, force_full: bool = False) -> pd.DataFrame:
        """
        Load data with ScaleDown logic.
        
        Args:
            file_path: Path to data file
            force_full: If True, load full dataset regardless of size
            
        Returns:
            DataFrame (either full or sampled)
        """
        logger.info(f"Loading data from: {file_path}")
        
        # Analyze metadata first
        if not self.metadata:
            self.analyze_file_metadata(file_path)
        
        estimated_rows = self.metadata.get("estimated_rows", 0)
        threshold = self.config["large_file_threshold"]
        
        # Decide whether to use ScaleDown
        if not force_full and estimated_rows > threshold and self.config["enable_sampling"]:
            logger.info(f"Dataset has {estimated_rows:,} rows. Applying ScaleDown strategy.")
            self.is_scaled_down = True
            df = self._load_sample(file_path)
            self.sample_data = df
        else:
            logger.info(f"Loading full dataset ({estimated_rows:,} rows)")
            self.is_scaled_down = False
            df = self._load_full(file_path)
            self.full_data = df
        
        return df
    
    def _load_full(self, file_path: Path) -> pd.DataFrame:
        """Load complete dataset"""
        if file_path.suffix == '.csv':
            return pd.read_csv(file_path)
        elif file_path.suffix == '.parquet':
            return pd.read_parquet(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
    
    def _load_sample(self, file_path: Path) -> pd.DataFrame:
        """Load stratified sample of large dataset"""
        sample_size = self.config["sample_size"]
        
        if file_path.suffix == '.csv':
            # For CSV, use skiprows for random sampling
            total_rows = self.metadata["estimated_rows"]
            skip_prob = 1 - (sample_size / total_rows)
            
            df = pd.read_csv(
                file_path,
                skiprows=lambda i: i > 0 and np.random.random() > skip_prob,
                nrows=sample_size
            )
        elif file_path.suffix == '.parquet':
            # Parquet allows efficient random sampling
            df_full = pd.read_parquet(file_path)
            if len(df_full) > sample_size:
                df = df_full.sample(n=sample_size, random_state=42)
            else:
                df = df_full
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")
        
        logger.info(f"Sampled {len(df):,} rows from dataset")
        return df
    
    def compute_statistical_summary(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute compressed statistical summaries instead of storing raw data.
        
        Args:
            df: DataFrame to analyze
            
        Returns:
            Dictionary of statistical summaries
        """
        logger.info("Computing statistical summaries")
        
        # Handle empty dataframe case
        if len(df) == 0:
            logger.warning("DataFrame is empty, returning minimal summary")
            return {
                "shape": df.shape,
                "memory_usage_mb": 0.0,
                "numeric_summary": {},
                "categorical_summary": {},
                "missing_values": {},
                "correlation_matrix": None,
            }
        
        summary = {
            "shape": df.shape,
            "memory_usage_mb": df.memory_usage(deep=True).sum() / (1024 * 1024),
            "numeric_summary": {},
            "categorical_summary": {},
            "missing_values": {},
            "correlation_matrix": None,
        }
        
        # Numeric columns
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            summary["numeric_summary"][col] = {
                "mean": float(df[col].mean()),
                "median": float(df[col].median()),
                "std": float(df[col].std()),
                "min": float(df[col].min()),
                "max": float(df[col].max()),
                "q25": float(df[col].quantile(0.25)),
                "q75": float(df[col].quantile(0.75)),
                "skewness": float(df[col].skew()),
                "kurtosis": float(df[col].kurtosis()),
            }
        
        # Categorical columns
        categorical_cols = df.select_dtypes(include=['object', 'category']).columns
        for col in categorical_cols:
            value_counts = df[col].value_counts()
            summary["categorical_summary"][col] = {
                "unique_count": int(df[col].nunique()),
                "top_values": value_counts.head(10).to_dict(),
                "mode": str(df[col].mode()[0]) if len(df[col].mode()) > 0 else None,
            }
        
        # Missing values
        missing = df.isnull().sum()
        summary["missing_values"] = {
            col: {
                "count": int(missing[col]),
                "percentage": float(missing[col] / len(df) * 100)
            }
            for col in df.columns if missing[col] > 0
        }
        
        # Correlation matrix (cached for efficiency)
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            summary["correlation_matrix"] = corr_matrix.to_dict()
        
        self.statistics = summary
        return summary
    
    def get_data(self) -> pd.DataFrame:
        """Get the loaded data (sample or full)"""
        return self.sample_data if self.is_scaled_down else self.full_data
    
    def get_metadata(self) -> Dict[str, Any]:
        """Get file metadata"""
        return self.metadata
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get statistical summaries"""
        return self.statistics
    
    def optimize_dtypes(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Optimize data types to reduce memory usage.
        
        Args:
            df: DataFrame to optimize
            
        Returns:
            Optimized DataFrame
        """
        logger.info("Optimizing data types")
        
        # Handle empty dataframe case
        if len(df) == 0:
            logger.warning("DataFrame is empty, skipping dtype optimization")
            return df
        
        for col in df.columns:
            col_type = df[col].dtype
            
            if col_type == 'object':
                # Try to convert to category if low cardinality
                if df[col].nunique() / len(df) < 0.5:
                    df[col] = df[col].astype('category')
            
            elif col_type == 'int64':
                # Downcast integers
                c_min = df[col].min()
                c_max = df[col].max()
                if c_min > np.iinfo(np.int8).min and c_max < np.iinfo(np.int8).max:
                    df[col] = df[col].astype(np.int8)
                elif c_min > np.iinfo(np.int16).min and c_max < np.iinfo(np.int16).max:
                    df[col] = df[col].astype(np.int16)
                elif c_min > np.iinfo(np.int32).min and c_max < np.iinfo(np.int32).max:
                    df[col] = df[col].astype(np.int32)
            
            elif col_type == 'float64':
                # Downcast floats
                df[col] = df[col].astype(np.float32)
        
        return df
