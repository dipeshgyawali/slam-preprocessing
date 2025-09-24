"""
processors/frame_quality.py
Initial frame quality assessment before detailed processing
"""

import cv2
import numpy as np
from typing import Dict
import logging

logger = logging.getLogger(__name__)

class FrameQualityAssessment:
    """
    Initial frame quality assessment to filter out obviously unusable frames
    before running expensive artifact detection
    """
    
    def __init__(self, min_quality_score: float = 0.3):
        self.min_quality_score = min_quality_score
        
    def assess_frame_quality(self, image: np.ndarray) -> Dict:
        """
        Perform rapid initial quality assessment
        
        Returns:
            Dict with quality metrics and pass/fail decision
        """
        
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        total_pixels = h * w
        
        # 1. Check for excessive black regions (likely invalid frames)
        black_pixels = np.sum(gray < 10)
        black_ratio = black_pixels / total_pixels
        
        # 2. Check for excessive white/overexposed regions
        white_pixels = np.sum(gray > 250)
        white_ratio = white_pixels / total_pixels
        
        # 3. Overall brightness assessment
        mean_brightness = np.mean(gray)
        
        # 4. Contrast assessment
        std_brightness = np.std(gray)
        
        # 5. Basic edge content (indicates presence of features)
        edges = cv2.Canny(gray, 50, 150)
        edge_pixels = np.sum(edges > 0)
        edge_ratio = edge_pixels / total_pixels
        
        # Calculate quality score (0-1, higher is better)
        quality_score = 1.0
        
        # Penalize excessive black regions
        if black_ratio > 0.4:
            quality_score -= (black_ratio - 0.4) * 2.0
        
        # Penalize excessive white regions  
        if white_ratio > 0.2:
            quality_score -= (white_ratio - 0.2) * 1.5
        
        # Penalize very low contrast
        if std_brightness < 15:
            quality_score -= (15 - std_brightness) / 15 * 0.3
        
        # Penalize very low edge content
        if edge_ratio < 0.05:
            quality_score -= (0.05 - edge_ratio) * 4.0
        
        # Penalize extreme brightness values
        if mean_brightness < 30 or mean_brightness > 220:
            quality_score -= 0.2
        
        # Clamp to [0, 1]
        quality_score = max(0.0, min(1.0, quality_score))
        
        passes_filter = quality_score >= self.min_quality_score
        
        return {
            'quality_score': quality_score,
            'passes_filter': passes_filter,
            'black_ratio': black_ratio,
            'white_ratio': white_ratio,
            'mean_brightness': mean_brightness,
            'std_brightness': std_brightness,
            'edge_ratio': edge_ratio,
            'reason': self._get_failure_reason(quality_score, black_ratio, white_ratio, std_brightness, edge_ratio)
        }
    
    def _get_failure_reason(self, quality_score: float, black_ratio: float, 
                          white_ratio: float, std_brightness: float, edge_ratio: float) -> str:
        """Determine primary reason for quality failure"""
        
        if quality_score >= self.min_quality_score:
            return "passed"
        
        if black_ratio > 0.4:
            return "excessive_black_regions"
        elif white_ratio > 0.2:
            return "excessive_overexposure"
        elif std_brightness < 15:
            return "insufficient_contrast"
        elif edge_ratio < 0.05:
            return "no_significant_features"
        else:
            return "overall_poor_quality"

# ================================================================

