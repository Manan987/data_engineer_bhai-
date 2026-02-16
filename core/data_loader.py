"""
Data Loader - Handles multiple file formats with intelligent loading
"""
import pandas as pd
import sqlite3
from pathlib import Path
from typing import Optional, Union
import logging

logger = logging.getLogger(__name__)


class DataLoader:
    """
    Handles loading data from multiple file formats.
    Supports CSV, Parquet, and SQL databases.
    """
    
    SUPPORTED_FORMATS = ['.csv', '.parquet', '.db', '.sqlite', '.sqlite3']
    
    def __init__(self):
        self.file_path = None
        self.file_format = None
        
    def load(self, file_path: Union[str, Path], **kwargs) -> pd.DataFrame:
        """
        Load data from file with automatic format detection.
        
        Args:
            file_path: Path to the data file
            **kwargs: Additional arguments for specific loaders
            
        Returns:
            Loaded DataFrame
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        self.file_path = file_path
        self.file_format = file_path.suffix.lower()
        
        if self.file_format not in self.SUPPORTED_FORMATS:
            raise ValueError(
                f"Unsupported file format: {self.file_format}. "
                f"Supported formats: {self.SUPPORTED_FORMATS}"
            )
        
        logger.info(f"Loading {self.file_format} file: {file_path}")
        
        if self.file_format == '.csv':
            return self._load_csv(file_path, **kwargs)
        elif self.file_format == '.parquet':
            return self._load_parquet(file_path, **kwargs)
        elif self.file_format in ['.db', '.sqlite', '.sqlite3']:
            return self._load_sql(file_path, **kwargs)
    
    def _load_csv(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """Load CSV file with automatic delimiter detection"""
        # Try to detect delimiter
        with open(file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline()
        
        # Common delimiters
        delimiters = [',', ';', '\t', '|']
        delimiter_counts = {d: first_line.count(d) for d in delimiters}
        detected_delimiter = max(delimiter_counts, key=delimiter_counts.get)
        
        logger.info(f"Detected delimiter: '{detected_delimiter}'")
        
        # Load with detected delimiter
        df = pd.read_csv(
            file_path,
            delimiter=kwargs.get('delimiter', detected_delimiter),
            encoding=kwargs.get('encoding', 'utf-8'),
            low_memory=kwargs.get('low_memory', False),
        )
        
        return df
    
    def _load_parquet(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """Load Parquet file"""
        df = pd.read_parquet(
            file_path,
            engine=kwargs.get('engine', 'pyarrow'),
        )
        return df
    
    def _load_sql(self, file_path: Path, **kwargs) -> pd.DataFrame:
        """Load data from SQLite database"""
        table_name = kwargs.get('table_name')
        query = kwargs.get('query')
        
        conn = sqlite3.connect(file_path)
        
        try:
            if query:
                # Use custom query
                df = pd.read_sql_query(query, conn)
            elif table_name:
                # Load specific table
                df = pd.read_sql_table(table_name, conn)
            else:
                # Load first table
                cursor = conn.cursor()
                cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
                tables = cursor.fetchall()
                
                if not tables:
                    raise ValueError("No tables found in database")
                
                first_table = tables[0][0]
                logger.info(f"Loading table: {first_table}")
                df = pd.read_sql_query(f"SELECT * FROM {first_table}", conn)
        finally:
            conn.close()
        
        return df
    
    def get_file_info(self) -> dict:
        """Get information about the loaded file"""
        if not self.file_path:
            return {}
        
        return {
            "file_path": str(self.file_path),
            "file_name": self.file_path.name,
            "file_format": self.file_format,
            "file_size_mb": self.file_path.stat().st_size / (1024 * 1024),
        }
