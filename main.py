"""
Main Orchestrator - Advanced Autonomous Data Analysis Agent
"""
import sys
import argparse
import logging
from pathlib import Path
from typing import Optional
import warnings

# Suppress warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

from config import LOGGING_CONFIG, OUTPUT_DIR
from core.data_loader import DataLoader
from core.scaledown_engine import ScaleDownEngine
from core.report_generator import ReportGenerator
from agents.profiler_agent import ProfilerAgent
from agents.visualizer_agent import VisualizerAgent
from agents.insight_generator import InsightGenerator
from pipeline.eda_module import EDAModule
from pipeline.anomaly_detection import AnomalyDetector
from pipeline.feature_engineering import FeatureEngineer
from pipeline.automl_recommender import AutoMLRecommender

# Setup logging
logging.basicConfig(
    level=LOGGING_CONFIG["level"],
    format=LOGGING_CONFIG["format"],
    handlers=[
        logging.FileHandler(LOGGING_CONFIG["log_file"]),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class DataAnalysisAgent:
    """
    Main orchestrator for the Advanced Autonomous Data Analysis Agent.
    Coordinates all agents and pipeline modules using the ScaleDown methodology.
    """
    
    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        
        # Initialize components
        self.data_loader = DataLoader()
        self.scaledown_engine = ScaleDownEngine()
        self.profiler = ProfilerAgent()
        self.visualizer = VisualizerAgent()
        self.insight_generator = InsightGenerator()
        self.eda_module = EDAModule()
        self.anomaly_detector = AnomalyDetector()
        self.feature_engineer = FeatureEngineer()
        self.automl_recommender = AutoMLRecommender()
        self.report_generator = ReportGenerator()
        
        self.results = {}
        
    def analyze(
        self,
        file_path: str,
        target_column: Optional[str] = None,
        force_full_load: bool = False
    ) -> dict:
        """
        Run complete end-to-end analysis pipeline.
        
        Args:
            file_path: Path to data file
            target_column: Optional target variable for supervised learning
            force_full_load: If True, load full dataset (disable ScaleDown)
            
        Returns:
            Dictionary of all analysis results
        """
        logger.info("=" * 80)
        logger.info("STARTING ADVANCED AUTONOMOUS DATA ANALYSIS")
        logger.info("=" * 80)
        
        try:
            # Step 1: Load Data with ScaleDown
            self._print_step("1. Loading Data with ScaleDown Strategy")
            file_path = Path(file_path)
            
            # Analyze metadata first
            metadata = self.scaledown_engine.analyze_file_metadata(file_path)
            logger.info(f"File: {metadata['file_path']}")
            logger.info(f"Size: {metadata['file_size_mb']:.2f} MB")
            logger.info(f"Estimated rows: {metadata['estimated_rows']:,}")
            
            # Load data (with ScaleDown if applicable)
            df = self.scaledown_engine.load_data(file_path, force_full=force_full_load)
            logger.info(f"Loaded {len(df):,} rows × {len(df.columns)} columns")
            
            # Validate that data was loaded successfully
            if len(df) == 0:
                error_msg = (
                    f"The dataset '{file_path.name}' contains no data rows (only headers). "
                    "Please check:\n"
                    "  1. The file contains actual data rows\n"
                    "  2. The file format is correct\n"
                    "  3. The file is not corrupted"
                )
                logger.error(error_msg)
                raise ValueError(error_msg)
            
            # Optimize data types
            df = self.scaledown_engine.optimize_dtypes(df)
            
            # Compute statistical summaries
            statistics = self.scaledown_engine.compute_statistical_summary(df)
            
            # Step 2: Profile Data
            self._print_step("2. Profiling Data Quality and Structure")
            profile_results = self.profiler.profile(df, metadata)
            if self.verbose:
                print(self.profiler.get_summary())
            
            # Step 3: Automated EDA
            self._print_step("3. Performing Automated Exploratory Data Analysis")
            eda_results = self.eda_module.perform_eda(df)
            logger.info("EDA completed successfully")
            
            # Step 4: Detect Anomalies
            self._print_step("4. Detecting Anomalies and Outliers")
            anomaly_results = self.anomaly_detector.detect_anomalies(df)
            if self.verbose:
                print(self.anomaly_detector.get_anomaly_report())
            
            # Step 5: Generate Visualizations
            self._print_step("5. Generating Visualizations")
            visualizations = self.visualizer.visualize(df, profile_results)
            logger.info(f"Generated {len(self.visualizer.get_all_charts())} charts")
            
            # Step 6: Feature Engineering Suggestions
            self._print_step("6. Suggesting Feature Engineering Transformations")
            feature_suggestions = self.feature_engineer.suggest_features(
                df,
                target_column,
                profile_results
            )
            if self.verbose:
                print(self.feature_engineer.get_feature_summary())
            
            # Step 7: Model Recommendations
            self._print_step("7. Recommending ML Models")
            model_recommendations = self.automl_recommender.recommend_models(
                df,
                target_column,
                profile_results
            )
            if self.verbose:
                print(self.automl_recommender.get_recommendation_summary())
            
            # Step 8: Generate Insights
            self._print_step("8. Generating Insights and Recommendations")
            insights = self.insight_generator.generate_insights(
                df,
                profile_results,
                anomaly_results
            )
            
            recommendations = self.insight_generator.generate_recommendations(
                profile_results,
                model_recommendations.get("problem_type")
            )
            
            executive_summary = self.insight_generator.generate_executive_summary(
                df,
                profile_results,
                insights,
                recommendations
            )
            
            if self.verbose:
                print("\n" + executive_summary)
            
            # Step 9: Generate Reports
            self._print_step("9. Generating Comprehensive Reports")
            report_paths = self.report_generator.generate_full_report(
                df,
                profile_results,
                eda_results,
                anomaly_results,
                feature_suggestions,
                model_recommendations,
                insights,
                recommendations,
                visualizations,
                executive_summary
            )
            
            logger.info(f"Reports saved:")
            for format_type, path in report_paths.items():
                logger.info(f"  - {format_type.upper()}: {path}")
            
            # Store all results
            self.results = {
                "metadata": metadata,
                "statistics": statistics,
                "profile": profile_results,
                "eda": eda_results,
                "anomalies": anomaly_results,
                "visualizations": visualizations,
                "feature_suggestions": feature_suggestions,
                "model_recommendations": model_recommendations,
                "insights": insights,
                "recommendations": recommendations,
                "executive_summary": executive_summary,
                "report_paths": report_paths,
            }
            
            logger.info("=" * 80)
            logger.info("ANALYSIS COMPLETED SUCCESSFULLY")
            logger.info("=" * 80)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Analysis failed: {e}", exc_info=True)
            raise
    
    def _print_step(self, message: str):
        """Print step header"""
        if self.verbose:
            print("\n" + "=" * 80)
            print(message)
            print("=" * 80)
        logger.info(message)


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description="Advanced Autonomous Data Analysis Agent - ScaleDown Methodology",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py data.csv
  python main.py data.csv --target price
  python main.py large_dataset.parquet --force-full
  python main.py data.csv --target category --quiet
        """
    )
    
    parser.add_argument(
        "file",
        type=str,
        help="Path to data file (CSV, Parquet, or SQLite)"
    )
    
    parser.add_argument(
        "--target",
        type=str,
        default=None,
        help="Target column for supervised learning (optional)"
    )
    
    parser.add_argument(
        "--force-full",
        action="store_true",
        help="Force full dataset load (disable ScaleDown sampling)"
    )
    
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress verbose output"
    )
    
    args = parser.parse_args()
    
    # Validate file exists
    if not Path(args.file).exists():
        print(f"Error: File not found: {args.file}")
        sys.exit(1)
    
    # Create agent
    agent = DataAnalysisAgent(verbose=not args.quiet)
    
    # Run analysis
    try:
        results = agent.analyze(
            file_path=args.file,
            target_column=args.target,
            force_full_load=args.force_full
        )
        
        print("\n" + "=" * 80)
        print("✅ ANALYSIS COMPLETE!")
        print("=" * 80)
        print(f"\nReports generated:")
        for format_type, path in results["report_paths"].items():
            print(f"  📄 {format_type.upper()}: {path}")
        print(f"\n📊 Charts saved in: {OUTPUT_DIR / 'charts'}")
        print(f"📝 Logs saved in: {LOGGING_CONFIG['log_file']}")
        
    except Exception as e:
        print(f"\n❌ Error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
