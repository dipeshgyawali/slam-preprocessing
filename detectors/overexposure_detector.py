# ================================================================

"""
detectors/overexposure_detector.py
Local overexposure detection and viability analysis (adapted from your LocalOverexposureDetector)
"""

import cv2
import numpy as np
from typing import Dict, Tuple
import logging

logger = logging.getLogger(__name__)

class LocalOverexposureDetector:
    """
    Local overexposure detector with viability analysis for enhancement vs masking decisions
    """
    
    def __init__(self, mild_threshold: int = 210, moderate_threshold: int = 235, 
                 severe_threshold: int = 245, region_min_size: int = 50, 
                 blur_kernel_size: int = 21):
        
        self.mild_threshold = mild_threshold
        self.moderate_threshold = moderate_threshold
        self.severe_threshold = severe_threshold
        self.region_min_size = region_min_size
        self.blur_kernel_size = blur_kernel_size
        
        logger.debug("Initialized LocalOverexposureDetector")
    
    def create_exposure_zones(self, image: np.ndarray) -> Dict[str, np.ndarray]:
        """Segment image into different exposure zones"""
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_smooth = cv2.GaussianBlur(gray, (5, 5), 1.0)
        
        # Create hard masks for each zone
        normal_mask = gray_smooth < self.mild_threshold
        mild_mask = (gray_smooth >= self.mild_threshold) & (gray_smooth < self.moderate_threshold)
        moderate_mask = (gray_smooth >= self.moderate_threshold) & (gray_smooth < self.severe_threshold)
        severe_mask = gray_smooth >= self.severe_threshold
        
        # Convert to uint8
        masks = {
            'normal_hard': normal_mask.astype(np.uint8) * 255,
            'mild_hard': mild_mask.astype(np.uint8) * 255,
            'moderate_hard': moderate_mask.astype(np.uint8) * 255,
            'severe_hard': severe_mask.astype(np.uint8) * 255
        }
        
        # Clean up small regions
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        for key in ['mild_hard', 'moderate_hard', 'severe_hard']:
            masks[key] = cv2.morphologyEx(masks[key], cv2.MORPH_OPEN, kernel)
            masks[key] = cv2.morphologyEx(masks[key], cv2.MORPH_CLOSE, kernel)
            masks[key] = self._remove_small_regions(masks[key])
        
        # Create smooth transition masks
        for key in ['mild', 'moderate', 'severe']:
            hard_key = key + '_hard'
            if hard_key in masks:
                smooth_mask = cv2.GaussianBlur(masks[hard_key].astype(np.float32), 
                                             (self.blur_kernel_size, self.blur_kernel_size), 0)
                masks[key] = smooth_mask / 255.0
        
        # Recalculate normal mask
        combined_problem = np.clip(masks.get('mild', 0) + masks.get('moderate', 0) + masks.get('severe', 0), 0, 1)
        masks['normal'] = 1.0 - combined_problem
        
        return masks
    
    def _remove_small_regions(self, mask: np.ndarray) -> np.ndarray:
        """Remove regions smaller than minimum size threshold"""
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= self.region_min_size:
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        return filtered_mask
    
    def analyze_exposure_distribution(self, image: np.ndarray, zones: Dict[str, np.ndarray]) -> Dict:
        """Analyze exposure distribution and determine viability"""
        
        total_pixels = image.shape[0] * image.shape[1]
        
        # Calculate area percentages
        normal_pixels = np.sum(zones['normal_hard'] > 0) if 'normal_hard' in zones else 0
        mild_pixels = np.sum(zones['mild_hard'] > 0) if 'mild_hard' in zones else 0
        moderate_pixels = np.sum(zones['moderate_hard'] > 0) if 'moderate_hard' in zones else 0
        severe_pixels = np.sum(zones['severe_hard'] > 0) if 'severe_hard' in zones else 0
        
        # Analyze viability
        mild_viable, mild_analysis = self._analyze_enhancement_viability(
            image, zones.get('mild', np.zeros_like(zones['normal_hard'])), 'mild') if mild_pixels > 0 else (False, {})
        moderate_viable, moderate_analysis = self._analyze_enhancement_viability(
            image, zones.get('moderate', np.zeros_like(zones['normal_hard'])), 'moderate') if moderate_pixels > 0 else (False, {})
        
        # Quality metrics
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        std_brightness = np.std(gray)
        
        # Overall recommendation
        normal_ratio = normal_pixels / total_pixels
        problem_ratio = (mild_pixels + moderate_pixels + severe_pixels) / total_pixels
        
        viable_mild = mild_pixels if mild_viable else 0
        viable_moderate = moderate_pixels if moderate_viable else 0
        enhanceable_ratio = (viable_mild + viable_moderate) / total_pixels
        
        contrast_factor = min(std_brightness / 50.0, 1.0)
        quality_score = (normal_ratio * 0.6 + enhanceable_ratio * 0.3 + (1 - problem_ratio) * 0.1) * contrast_factor
        
        # Determine recommendation
        if problem_ratio < 0.05:
            recommendation = "use_as_is"
        elif enhanceable_ratio > 0.1 and quality_score > 0.5:
            recommendation = "enhance_viable_regions"
        elif enhanceable_ratio > 0.05 and quality_score > 0.3:
            recommendation = "enhance_conservatively"
        else:
            recommendation = "mask_and_filter"
        
        return {
            'total_pixels': total_pixels,
            'normal_percentage': (normal_pixels / total_pixels) * 100,
            'mild_percentage': (mild_pixels / total_pixels) * 100,
            'moderate_percentage': (moderate_pixels / total_pixels) * 100,
            'severe_percentage': (severe_pixels / total_pixels) * 100,
            'problem_percentage': problem_ratio * 100,
            'enhanceable_percentage': enhanceable_ratio * 100,
            'mild_viable': mild_viable,
            'moderate_viable': moderate_viable,
            'mild_analysis': mild_analysis,
            'moderate_analysis': moderate_analysis,
            'mean_brightness': mean_brightness,
            'std_brightness': std_brightness,
            'quality_score': quality_score,
            'recommendation': recommendation
        }
    
    def _analyze_enhancement_viability(self, image: np.ndarray, mask: np.ndarray, 
                                     severity: str) -> Tuple[bool, Dict]:
        """Analyze if an overexposed region can be viably enhanced"""
        
        if mask is None or not np.any(mask):
            return False, {'reason': 'empty_mask'}
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape
        
        # Ensure mask matches image dimensions
        if mask.shape[:2] != (h, w):
            if mask.dtype in [np.float32, np.float64]:
                mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                mask_resized = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        else:
            mask_resized = mask
        
        # Create binary mask for analysis
        if mask_resized.dtype in [np.float32, np.float64]:
            binary_mask = mask_resized > 0.5
        else:
            binary_mask = mask_resized > 127
        
        region_pixels = gray[binary_mask]
        
        if len(region_pixels) == 0:
            return False, {'reason': 'no_pixels'}
        
        # Calculate statistics
        region_min = np.min(region_pixels)
        region_max = np.max(region_pixels)
        region_mean = np.mean(region_pixels)
        region_std = np.std(region_pixels)
        
        saturated_pixels = np.sum(region_pixels >= 254)
        saturation_ratio = saturated_pixels / len(region_pixels)
        
        analysis = {
            'region_min': float(region_min),
            'region_max': float(region_max),
            'region_mean': float(region_mean),
            'region_std': float(region_std),
            'saturation_ratio': float(saturation_ratio),
            'pixel_count': len(region_pixels)
        }
        
        # Viability criteria based on severity
        if severity == 'mild':
            has_variation = region_std > 5
            not_fully_saturated = saturation_ratio < 0.3
            has_recoverable_range = region_min < 200
            is_viable = has_variation and not_fully_saturated and has_recoverable_range
            
        elif severity == 'moderate':
            has_variation = region_std > 8
            not_fully_saturated = saturation_ratio < 0.5
            has_recoverable_range = region_min < 180
            is_viable = has_variation and not_fully_saturated and has_recoverable_range
            
        else:  # severe
            is_viable = False
        
        analysis['is_viable'] = is_viable
        analysis['severity'] = severity
        
        return is_viable, analysis
    
    def create_zone_visualization(self, image: np.ndarray, zones: Dict[str, np.ndarray], 
                                analysis: Dict) -> np.ndarray:
        """Create visualization of exposure zones"""
        
        h, w = image.shape[:2]
        vis = image.copy()
        
        # Create colored overlays
        overlay = vis.copy()
        
        # Color different zones
        zone_colors = {
            'mild': [0, 255, 255],      # Yellow
            'moderate': [0, 165, 255],  # Orange
            'severe': [0, 0, 255]       # Red
        }
        
        for zone_name, color in zone_colors.items():
            if zone_name in zones and np.any(zones[zone_name]):
                zone_overlay = np.zeros_like(vis)
                zone_overlay[:, :] = color
                
                if zones[zone_name].dtype in [np.float32, np.float64]:
                    alpha = zones[zone_name]
                    alpha = np.stack([alpha, alpha, alpha], axis=2)
                    alpha = alpha * 0.4  # Transparency
                else:
                    alpha = zones[zone_name].astype(np.float32) / 255.0
                    alpha = np.stack([alpha, alpha, alpha], axis=2) * 0.4
                
                overlay = overlay.astype(np.float32)
                overlay = overlay * (1 - alpha) + zone_overlay * alpha
                overlay = overlay.astype(np.uint8)
        
        # Add analysis information
        cv2.putText(overlay, f"Quality: {analysis['quality_score']:.2f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(overlay, f"Problem: {analysis['problem_percentage']:.1f}%", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(overlay, f"Rec: {analysis['recommendation']}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return overlay