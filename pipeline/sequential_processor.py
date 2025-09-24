"""
pipeline/sequential_processor.py
Main sequential processing pipeline for endoscopy frame preprocessing
"""

import cv2
import numpy as np
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass, asdict

# Import our detectors and processors
from detectors.blur_detector import HybridBlurDetector
from detectors.specular_detector import RobustSpecularDetector  
from detectors.overexposure_detector import LocalOverexposureDetector
from detectors.aperture_detector import ApertureDetector
from processors.frame_quality import FrameQualityAssessment
from processors.mask_creator import UnusableMaskCreator
from processors.gentle_enhancer import GentleEnhancer
from utils.visualization import create_pipeline_visualization

logger = logging.getLogger(__name__)

@dataclass
class FrameProcessingResult:
    """Result of processing a single frame"""
    filename: str
    
    # Initial quality assessment
    initial_quality_score: float
    passes_initial_filter: bool
    
    # Artifact detection results
    blur_score: float
    blur_severity: str
    blur_recommended_action: str
    
    specular_count: int
    specular_coverage_percent: float
    
    overexp_normal_percent: float
    overexp_mild_percent: float
    overexp_moderate_percent: float
    overexp_severe_percent: float
    overexp_recommendation: str
    
    # Final processing decision
    final_quality_score: float
    unusable_mask_percent: float
    processing_decision: str  # 'use_as_is', 'use_with_mask', 'enhance_and_mask', 'filter_out'
    
    # Enhancement info (if applied)
    enhancement_applied: bool
    enhancement_method: str
    enhancement_success: bool
    
    # Timing
    processing_time: float

class EndoscopyPreprocessingPipeline:
    """
    Main sequential preprocessing pipeline following the recommended approach:
    1. Initial frame quality assessment
    2. Artifact detection (blur, specular, overexposure) 
    3. Masking strategy with optional gentle enhancement
    """
    
    def __init__(self, config: Dict):
        self.config = config
        
        # Initialize all detectors
        self._init_detectors()
        
        # Initialize processors
        self.quality_assessor = FrameQualityAssessment(
            min_quality_score=config.get('quality_threshold', 0.3)
        )
        
        self.mask_creator = UnusableMaskCreator()
        
        if config.get('enhance_blur', False):
            self.enhancer = GentleEnhancer()
        else:
            self.enhancer = None
        
        # Processing statistics
        self.stats = {
            'total_processed': 0,
            'initial_filter_passed': 0,
            'use_as_is': 0,
            'use_with_mask': 0,
            'enhance_and_mask': 0,
            'filter_out': 0,
            'enhancement_attempts': 0,
            'enhancement_successes': 0,
            'total_processing_time': 0
        }
        
        logger.info("Initialized EndoscopyPreprocessingPipeline")
        logger.info(f"Configuration: {config}")
    
    def _init_detectors(self):
        """Initialize all artifact detectors"""
        # Blur detector
        self.blur_detector = HybridBlurDetector(
            sharp_threshold=self.config.get('blur_sharp_threshold', 150.0),
            moderate_threshold=self.config.get('blur_moderate_threshold', 80.0),
            blurry_threshold=self.config.get('blur_blurry_threshold', 30.0)
        )

        self.aperture_detector = ApertureDetector(
            inner_margin_pixels=self.config.get('aperture_inner_margin', 15)
        )
        
        # Specular reflection detector
        self.specular_detector = RobustSpecularDetector(
            intensity_threshold=self.config.get('specular_intensity_threshold', 220),
            min_area=self.config.get('specular_min_area', 3),
            max_area=self.config.get('specular_max_area', 300),
            saturation_threshold=40,
            min_circularity=0.6,
            contrast_ratio=2.0,
            border_margin=50
        )
        
        # Overexposure detector
        self.overexposure_detector = LocalOverexposureDetector(
            mild_threshold=self.config.get('overexp_mild_threshold', 210),
            moderate_threshold=self.config.get('overexp_moderate_threshold', 235),
            severe_threshold=self.config.get('overexp_severe_threshold', 245)
        )
    
    def process_single_frame(self, image_path: str, save_intermediate: bool = False, 
                           output_dirs: Dict = None) -> FrameProcessingResult:
        """
        Process a single frame through the complete pipeline
        
        Args:
            image_path: Path to input image
            save_intermediate: Whether to save intermediate results
            output_dirs: Dictionary of output directory paths
            
        Returns:
            FrameProcessingResult with all processing information
        """
        start_time = time.time()
        filename = Path(image_path).name
        
        logger.debug(f"Processing frame: {filename}")
        
        # Load image
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Phase 1: Initial frame quality assessment
        logger.debug("Phase 1: Initial quality assessment")
        initial_quality = self.quality_assessor.assess_frame_quality(image)
        passes_initial = initial_quality['passes_filter']
        
        if not passes_initial:
            # Frame fails initial quality check - skip detailed processing
            result = FrameProcessingResult(
                filename=filename,
                initial_quality_score=initial_quality['quality_score'],
                passes_initial_filter=False,
                blur_score=0, blur_severity='unknown', blur_recommended_action='filter_out',
                specular_count=0, specular_coverage_percent=0,
                overexp_normal_percent=0, overexp_mild_percent=0, 
                overexp_moderate_percent=0, overexp_severe_percent=0,
                overexp_recommendation='filter_out',
                final_quality_score=initial_quality['quality_score'],
                unusable_mask_percent=100.0,
                processing_decision='filter_out',
                enhancement_applied=False, enhancement_method='none', enhancement_success=False,
                processing_time=time.time() - start_time
            )
            self.stats['filter_out'] += 1
            return result
        
        self.stats['initial_filter_passed'] += 1
        
        # Phase 2: Artifact detection on original image
        logger.debug("Phase 2: Artifact detection")

        # 2a. Aperture detection  # ADD THIS
        aperture_mask, aperture_info = self.aperture_detector.create_aperture_mask(image)
        
        # 2b. Blur detection
        blur_result = self.blur_detector.analyze_frame(image)
        
        # 2c. Specular reflection detection  
        specular_mask, specular_contours, specular_stats = self.specular_detector.detect_specular_reflections(image)
        
        # 2d. Overexposure detection
        overexp_zones = self.overexposure_detector.create_exposure_zones(image)
        overexp_analysis = self.overexposure_detector.analyze_exposure_distribution(image, overexp_zones)
        
        # Save intermediate results if requested
        if save_intermediate and output_dirs:
            self._save_intermediate_results(
                image, filename, blur_result, specular_mask, specular_contours, 
                overexp_zones, overexp_analysis, output_dirs
            )
        
        # Phase 3: Create unusable mask and determine processing strategy
        logger.debug("Phase 3: Mask creation and processing decision")
        
        # Create comprehensive unusable mask
        unusable_mask = self.mask_creator.create_comprehensive_mask(
            image, specular_contours, overexp_zones, overexp_analysis, aperture_mask
        )
        
        unusable_percent = (np.sum(unusable_mask > 0) / (image.shape[0] * image.shape[1])) * 100
        
        # Determine processing decision
        processing_decision = self._determine_processing_decision(
            blur_result, specular_stats, overexp_analysis, unusable_percent
        )
        
        # Apply enhancement if needed
        enhancement_applied = False
        enhancement_method = 'none'
        enhancement_success = False
        final_image = image.copy()
        
        if processing_decision == 'enhance_and_mask' and self.enhancer is not None:
            logger.debug("Applying gentle enhancement")
            try:
                enhanced_image, enhancement_method = self.enhancer.enhance_frame_gentle(image, blur_result)
                enhancement_applied = True
                
                # Check if enhancement was successful
                enhanced_blur_result = self.blur_detector.analyze_frame(enhanced_image)
                improvement = enhanced_blur_result.blur_score - blur_result.blur_score
                enhancement_success = improvement > 5  # Minimum meaningful improvement
                
                if enhancement_success:
                    final_image = enhanced_image
                    self.stats['enhancement_successes'] += 1
                
                self.stats['enhancement_attempts'] += 1
                
            except Exception as e:
                logger.warning(f"Enhancement failed for {filename}: {e}")
                enhancement_method = 'failed'
        
        # Calculate final quality score
        final_quality_score = self._calculate_final_quality_score(
            initial_quality['quality_score'], unusable_percent, enhancement_success
        )
        
        # Create result
        result = FrameProcessingResult(
            filename=filename,
            initial_quality_score=initial_quality['quality_score'],
            passes_initial_filter=True,
            blur_score=blur_result.blur_score,
            blur_severity=blur_result.blur_severity,
            blur_recommended_action=blur_result.recommended_action,
            specular_count=specular_stats['final_detections'],
            specular_coverage_percent=specular_stats['reflection_percentage'],
            overexp_normal_percent=overexp_analysis['normal_percentage'],
            overexp_mild_percent=overexp_analysis['mild_percentage'],
            overexp_moderate_percent=overexp_analysis['moderate_percentage'],
            overexp_severe_percent=overexp_analysis['severe_percentage'],
            overexp_recommendation=overexp_analysis['recommendation'],
            final_quality_score=final_quality_score,
            unusable_mask_percent=unusable_percent,
            processing_decision=processing_decision,
            enhancement_applied=enhancement_applied,
            enhancement_method=enhancement_method,
            enhancement_success=enhancement_success,
            processing_time=time.time() - start_time
        )
        
        # Update statistics
        self.stats[processing_decision] += 1
        self.stats['total_processed'] += 1
        self.stats['total_processing_time'] += result.processing_time
        
        return result
    
    def _determine_processing_decision(self, blur_result, specular_stats: Dict, 
                                     overexp_analysis: Dict, unusable_percent: float) -> str:
        """Determine how to process the frame based on all artifact detections"""
        
        max_unusable = self.config.get('max_unusable_percent', 40.0)
        
        # Filter out frames with too much unusable area
        if unusable_percent > max_unusable:
            return 'filter_out'
        
        # If very little unusable area and good quality
        if unusable_percent < 5 and blur_result.blur_severity in ['sharp', 'moderate']:
            return 'use_as_is'
        
        # If moderate unusable area but good overall quality
        if unusable_percent < 20 and blur_result.blur_severity in ['sharp', 'moderate']:
            return 'use_with_mask'
        
        # If blur is the main issue and enhancement is enabled
        if (blur_result.blur_severity in ['blurry', 'very_blurry'] and 
            unusable_percent < 30 and 
            self.config.get('enhance_blur', False)):
            return 'enhance_and_mask'
        
        # Default to using with mask if not too much unusable area
        if unusable_percent < max_unusable:
            return 'use_with_mask'
        
        return 'filter_out'
    
    def _calculate_final_quality_score(self, initial_score: float, unusable_percent: float, 
                                     enhancement_success: bool) -> float:
        """Calculate final quality score considering all factors"""
        
        # Start with initial score
        score = initial_score
        
        # Penalty for unusable areas
        unusable_penalty = (unusable_percent / 100.0) * 0.3
        score -= unusable_penalty
        
        # Bonus for successful enhancement
        if enhancement_success:
            score += 0.1
        
        return max(0.0, min(1.0, score))
    
    def _save_intermediate_results(self, image, filename: str, blur_result, 
                                 specular_mask, specular_contours, overexp_zones, 
                                 overexp_analysis, output_dirs: Dict):
        """Save intermediate detection results for debugging"""
        
        stem = Path(filename).stem
        
        # Save blur analysis visualization
        blur_vis = self.blur_detector.create_analysis_visualization(image, blur_result)
        cv2.imwrite(str(output_dirs['intermediate'] / f"{stem}_blur_analysis.png"), blur_vis)
        
        # Save specular detection visualization
        specular_vis = self.specular_detector.visualize_results(
            image, specular_mask, specular_contours, {}
        )
        cv2.imwrite(str(output_dirs['intermediate'] / f"{stem}_specular_detection.png"), specular_vis)
        
        # Save overexposure analysis visualization
        overexp_vis = self.overexposure_detector.create_zone_visualization(
            image, overexp_zones, overexp_analysis
        )
        cv2.imwrite(str(output_dirs['intermediate'] / f"{stem}_overexposure_analysis.png"), overexp_vis)
    
    def process_directory(self, input_dir: str, output_structure: Dict, 
                         image_files: List[str]) -> Dict:
        """
        Process entire directory of images through the pipeline
        
        Args:
            input_dir: Input directory path
            output_structure: Dictionary of output directory paths
            image_files: List of image file paths
            
        Returns:
            Dictionary containing all processing results
        """
        
        logger.info(f"Processing {len(image_files)} frames through pipeline...")
        
        results = []
        save_intermediate = self.config.get('save_intermediate', False)
        save_visualizations = self.config.get('save_visualizations', False)
        
        for i, image_file in enumerate(image_files):
            if i % 50 == 0:
                logger.info(f"Progress: {i+1}/{len(image_files)} frames processed")
            
            try:
                # Process single frame
                result = self.process_single_frame(
                    image_file, save_intermediate, output_structure
                )
                results.append(result)
                
                # Save frame and mask based on processing decision
                self._save_frame_output(image_file, result, output_structure)
                
                # Create visualization if requested
                if save_visualizations:
                    self._create_frame_visualization(image_file, result, output_structure)
                
            except Exception as e:
                logger.error(f"Failed to process {Path(image_file).name}: {e}")
                continue
        
        logger.info(f"Completed processing {len(results)} frames")
        
        return {
            'frame_results': results,
            'summary_stats': self.stats.copy(),
            'config': self.config,
            'total_frames': len(image_files),
            'successfully_processed': len(results)
        }
    
    def _save_frame_output(self, image_path: str, result: FrameProcessingResult, 
                          output_structure: Dict):
        """Save the processed frame and its mask to appropriate output directory"""
        
        filename = Path(image_path).name
        
        try:
            if result.processing_decision == 'filter_out':
                # Save to filtered out directory
                image = cv2.imread(str(image_path))
                if image is not None:
                    filtered_dir = (output_structure.get('filtered_out') or output_structure.get('filter_out'))
                    if filtered_dir is None:
                        raise KeyError("output_structure missing 'filtered_out' directory")
                    cv2.imwrite(str(filtered_dir / filename), image)
                return
            
            # Load original image
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Could not reload image {filename} for output saving")
                return
            
            final_image = image.copy()
            
            # Apply enhancement if it was successful
            if result.enhancement_applied and result.enhancement_success:
                try:
                    blur_result = self.blur_detector.analyze_frame(image)
                    enhanced_image, _ = self.enhancer.enhance_frame_gentle(image, blur_result)
                    final_image = enhanced_image
                except Exception as e:
                    logger.warning(f"Enhancement failed during output save for {filename}: {e}")
                    final_image = image
            
            # Create unusable mask with error handling
            try:
                specular_mask, specular_contours, _ = self.specular_detector.detect_specular_reflections(image)
                overexp_zones = self.overexposure_detector.create_exposure_zones(image)
                overexp_analysis = self.overexposure_detector.analyze_exposure_distribution(image, overexp_zones)
                
                aperture_mask, _ = self.aperture_detector.create_aperture_mask(image)

                unusable_mask = self.mask_creator.create_comprehensive_mask(
                    image, specular_contours, overexp_zones, overexp_analysis, aperture_mask
                )
                
                # Ensure mask has correct shape
                h, w = image.shape[:2]
                if unusable_mask.shape[:2] != (h, w):
                    unusable_mask = cv2.resize(unusable_mask, (w, h), interpolation=cv2.INTER_NEAREST)
                
            except Exception as e:
                logger.warning(f"Mask creation failed for {filename}: {e}. Creating empty mask.")
                h, w = image.shape[:2]
                unusable_mask = np.zeros((h, w), dtype=np.uint8)
            
            # Save frame to usable directory
            cv2.imwrite(str(output_structure['usable_frames'] / filename), final_image)
            
            # Create SLAM-ready mask (flip convention: 255 = usable, 0 = unusable)
            slam_mask = 255 - unusable_mask  # Invert the mask

            # Save both formats for compatibility
            # Unusable mask (our internal format: 255 = unusable, 0 = usable)
            unusable_mask_filename = f"{Path(filename).stem}_unusable_mask.png"
            cv2.imwrite(str(output_structure['unusable_masks'] / unusable_mask_filename), unusable_mask)

            # SLAM mask (standard format: 255 = usable, 0 = unusable)  
            slam_mask_filename = f"{Path(filename).stem}_slam_mask.png"
            cv2.imwrite(str(output_structure['slam_masks'] / slam_mask_filename), slam_mask)
            
        except Exception as e:
            logger.error(f"Failed to save output for {filename}: {e}")
    
    def _create_frame_visualization(self, image_path: str, result: FrameProcessingResult,
                                  output_structure: Dict):
        """Create comprehensive visualization for a frame"""
        
        filename = Path(image_path).name
        stem = Path(filename).stem
        
        try:
            image = cv2.imread(str(image_path))
            if image is None:
                logger.warning(f"Could not reload image {filename} for visualization")
                return
            
            # Create pipeline visualization with error handling
            try:
                vis = create_pipeline_visualization(
                    image, result, self.blur_detector, self.specular_detector, 
                    self.overexposure_detector, self.mask_creator
                )
                
                vis_path = output_structure['visualizations'] / f"{stem}_pipeline.png"
                cv2.imwrite(str(vis_path), vis)
                
            except Exception as e:
                logger.warning(f"Visualization creation failed for {filename}: {e}")
                # Create simple fallback visualization
                vis = image.copy()
                cv2.putText(vis, f"Visualization failed: {str(e)[:50]}", (10, 30), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                vis_path = output_structure['visualizations'] / f"{stem}_pipeline_fallback.png"
                cv2.imwrite(str(vis_path), vis)
                
        except Exception as e:
            logger.error(f"Failed to create visualization for {filename}: {e}")
    
    def print_processing_summary(self, results: Dict):
        """Print comprehensive processing summary"""
        
        stats = results['summary_stats']
        total = stats['total_processed']
        
        if total == 0:
            logger.warning("No frames were successfully processed")
            return
        
        logger.info("\n" + "="*80)
        logger.info("ENDOSCOPY PREPROCESSING PIPELINE SUMMARY")
        logger.info("="*80)
        
        logger.info(f"Total frames processed: {total}")
        logger.info(f"Average processing time: {stats['total_processing_time']/total:.3f}s per frame")
        
        logger.info(f"\nInitial Quality Assessment:")
        logger.info(f"  Passed initial filter: {stats['initial_filter_passed']} ({100*stats['initial_filter_passed']/total:.1f}%)")
        
        logger.info(f"\nFinal Processing Decisions:")
        logger.info(f"  Use as-is (high quality): {stats['use_as_is']} ({100*stats['use_as_is']/total:.1f}%)")
        logger.info(f"  Use with mask (good with artifacts): {stats['use_with_mask']} ({100*stats['use_with_mask']/total:.1f}%)")
        logger.info(f"  Enhanced and masked: {stats['enhance_and_mask']} ({100*stats['enhance_and_mask']/total:.1f}%)")
        logger.info(f"  Filtered out (poor quality): {stats['filter_out']} ({100*stats['filter_out']/total:.1f}%)")
        
        usable_total = stats['use_as_is'] + stats['use_with_mask'] + stats['enhance_and_mask']
        logger.info(f"\nUsable for SLAM: {usable_total} frames ({100*usable_total/total:.1f}%)")
        
        if stats['enhancement_attempts'] > 0:
            success_rate = 100 * stats['enhancement_successes'] / stats['enhancement_attempts']
            logger.info(f"\nEnhancement Statistics:")
            logger.info(f"  Enhancement attempts: {stats['enhancement_attempts']}")
            logger.info(f"  Successful enhancements: {stats['enhancement_successes']} ({success_rate:.1f}%)")
        
        # Frame quality distribution
        frame_results = results['frame_results']
        if frame_results:
            blur_severities = [r.blur_severity for r in frame_results if r.passes_initial_filter]
            
            if blur_severities:
                from collections import Counter
                blur_counts = Counter(blur_severities)
                
                logger.info(f"\nBlur Quality Distribution:")
                for severity, count in blur_counts.items():
                    logger.info(f"  {severity.title()}: {count} frames ({100*count/len(blur_severities):.1f}%)")
        
        logger.info("="*80)
        logger.info("SLAM PIPELINE READY!")
        logger.info("Use 'usable_frames/' directory with corresponding masks from 'unusable_masks/'")
        logger.info("="*80)
    
    def save_analysis(self, results: Dict, output_file: str):
        """Save detailed analysis to JSON file"""
        
        # Convert dataclass results to dictionaries for JSON serialization
        json_results = {
            'frame_results': [asdict(result) for result in results['frame_results']],
            'summary_stats': results['summary_stats'],
            'config': results['config'],
            'total_frames': results['total_frames'],
            'successfully_processed': results['successfully_processed']
        }
        
        with open(output_file, 'w') as f:
            json.dump(json_results, f, indent=2, default=str)
        
        logger.info(f"Detailed analysis saved to: {output_file}")