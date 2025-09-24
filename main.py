"""
MAIN.PY - Entry point for the endoscopy preprocessing pipeline
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional

# Add the package to path if running as script
if __name__ == "__main__":
    current_dir = Path(__file__).parent
    sys.path.insert(0, str(current_dir))

from pipeline.sequential_processor import EndoscopyPreprocessingPipeline
from utils.file_utils import setup_output_directories, get_image_files

def setup_logging(output_dir: str, verbose: bool = False):
    """Setup logging configuration"""
    log_level = logging.DEBUG if verbose else logging.INFO
    
    # Create logs directory
    log_dir = Path(output_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=log_level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_dir / "preprocessing.log"),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

def print_pipeline_info():
    """Print pipeline information"""
    print("=" * 80)
    print("NASAL ENDOSCOPY PREPROCESSING PIPELINE")
    print("=" * 80)
    print("APPROACH:")
    print("  Phase 1: Initial Frame Quality Assessment")
    print("  Phase 2: Artifact Detection")
    print("    • Blur detection and analysis")
    print("    • Specular reflection detection") 
    print("    • Overexposure detection")
    print("  Phase 3: Masking Strategy")
    print("    • Create unusable masks for severe artifacts")
    print("    • Optional gentle enhancement for mild blur")
    print("    • Preserve SLAM-suitable regions")
    print("=" * 80)

def main():
    parser = argparse.ArgumentParser(
        description="Preprocessing pipeline for nasal endoscopy frames",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage
  python main.py input_frames/ --output output_processed/
  
  # With custom thresholds
  python main.py input_frames/ -o output/ --blur_threshold 100 --specular_intensity 230
  
  # Enable gentle enhancement for blurry frames
  python main.py input_frames/ -o output/ --enhance_blur
  
  # Verbose logging
  python main.py input_frames/ -o output/ --verbose
        """
    )
    
    # Required arguments
    parser.add_argument("input_dir", 
                       help="Directory containing input endoscopy frames")
    parser.add_argument("-o", "--output_dir", default="preprocessed_output",
                       help="Output directory for processed frames and masks")
    
    # Detection thresholds
    parser.add_argument("--blur_sharp_threshold", type=float, default=150.0,
                       help="Blur threshold for sharp frames (default: 150.0)")
    parser.add_argument("--blur_moderate_threshold", type=float, default=80.0,
                       help="Blur threshold for moderate frames (default: 80.0)")
    parser.add_argument("--blur_blurry_threshold", type=float, default=30.0,
                       help="Blur threshold for blurry frames (default: 30.0)")
    
    parser.add_argument("--specular_intensity", type=int, default=220,
                       help="Specular reflection intensity threshold (default: 220)")
    parser.add_argument("--specular_min_area", type=int, default=3,
                       help="Minimum specular reflection area (default: 3)")
    parser.add_argument("--specular_max_area", type=int, default=300,
                       help="Maximum specular reflection area (default: 300)")
    
    parser.add_argument("--overexp_mild", type=int, default=210,
                       help="Mild overexposure threshold (default: 210)")
    parser.add_argument("--overexp_moderate", type=int, default=235,
                       help="Moderate overexposure threshold (default: 235)")
    parser.add_argument("--overexp_severe", type=int, default=245,
                       help="Severe overexposure threshold (default: 245)")

    # ADD THIS ARGUMENT:
    parser.add_argument("--aperture_inner_margin", type=int, default=15,
                    help="Pixels to exclude inside detected aperture rim (default: 15)")
    
    # Processing options
    parser.add_argument("--enhance_blur", action="store_true",
                       help="Enable gentle enhancement for blurry frames")
    parser.add_argument("--quality_threshold", type=float, default=0.3,
                       help="Minimum quality score for frame acceptance (default: 0.3)")
    parser.add_argument("--max_unusable_percent", type=float, default=40.0,
                       help="Maximum percentage of unusable area per frame (default: 40%%)")
    
    # Output options
    parser.add_argument("--save_visualizations", action="store_true",
                       help="Save debug visualizations")
    parser.add_argument("--save_intermediate", action="store_true", 
                       help="Save intermediate detection results")
    parser.add_argument("--create_summary_report", action="store_true",
                       help="Create detailed HTML summary report")
    
    # System options
    parser.add_argument("--verbose", action="store_true",
                       help="Enable verbose logging")
    parser.add_argument("--parallel", action="store_true",
                       help="Enable parallel processing (experimental)")
    
    args = parser.parse_args()
    
    # Validate inputs
    if not os.path.isdir(args.input_dir):
        print(f"Error: Input directory '{args.input_dir}' does not exist")
        sys.exit(1)
    
    # Setup
    print_pipeline_info()
    logger = setup_logging(args.output_dir, args.verbose)
    
    try:
        # Initialize pipeline
        logger.info("Initializing preprocessing pipeline...")
        
        pipeline_config = {
            # Blur detection
            'blur_sharp_threshold': args.blur_sharp_threshold,
            'blur_moderate_threshold': args.blur_moderate_threshold,
            'blur_blurry_threshold': args.blur_blurry_threshold,

            'aperture_inner_margin': args.aperture_inner_margin,
            
            # Specular detection
            'specular_intensity_threshold': args.specular_intensity,
            'specular_min_area': args.specular_min_area,
            'specular_max_area': args.specular_max_area,
            
            # Overexposure detection
            'overexp_mild_threshold': args.overexp_mild,
            'overexp_moderate_threshold': args.overexp_moderate,
            'overexp_severe_threshold': args.overexp_severe,
            
            # Processing options
            'enhance_blur': args.enhance_blur,
            'quality_threshold': args.quality_threshold,
            'max_unusable_percent': args.max_unusable_percent,
            
            # Output options
            'save_visualizations': args.save_visualizations,
            'save_intermediate': args.save_intermediate,
            'create_summary_report': args.create_summary_report,
            
            # System options
            'parallel_processing': args.parallel
        }
        
        pipeline = EndoscopyPreprocessingPipeline(config=pipeline_config)
        
        # Setup output directories
        output_structure = setup_output_directories(args.output_dir)
        logger.info(f"Output directories created in: {args.output_dir}")
        
        # Get input files
        image_files = get_image_files(args.input_dir)
        if not image_files:
            logger.error(f"No image files found in {args.input_dir}")
            sys.exit(1)
        
        logger.info(f"Found {len(image_files)} images to process")
        
        # Process frames
        logger.info("Starting frame preprocessing...")
        results = pipeline.process_directory(
            input_dir=args.input_dir,
            output_structure=output_structure,
            image_files=image_files
        )
        
        # Print summary
        pipeline.print_processing_summary(results)
        
        # Save final analysis
        analysis_file = Path(args.output_dir) / "preprocessing_analysis.json"
        pipeline.save_analysis(results, analysis_file)
        
        logger.info(f"Preprocessing complete! Results saved to: {args.output_dir}")
        logger.info("=" * 80)
        logger.info("FOR SLAM PIPELINE:")
        logger.info(f"  • Use frames from: {output_structure['usable_frames']}")
        logger.info(f"  • Apply masks from: {output_structure['slam_masks']}")  # CHANGE THIS LINE
        logger.info(f"  • Skip frames from: {output_structure['filtered_out']}")
        logger.info(f"  • Mask format: White(255)=valid, Black(0)=skip") 
        logger.info("=" * 80)
        
    except KeyboardInterrupt:
        logger.info("Processing interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}", exc_info=args.verbose)
        sys.exit(1)

if __name__ == "__main__":
    main()