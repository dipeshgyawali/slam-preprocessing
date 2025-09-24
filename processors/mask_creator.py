
"""
processors/mask_creator.py
Creates comprehensive unusable masks for SLAM by combining all artifact detections
"""

import cv2
import numpy as np
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

class UnusableMaskCreator:
    """
    Creates comprehensive masks marking regions unusable for SLAM feature detection
    Combines specular reflections, overexposure, and other artifacts
    """
    
    def __init__(self):
        # Morphological kernels for mask cleanup
        self.small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.medium_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
    def create_comprehensive_mask(self, image: np.ndarray, specular_contours: List,
                                 overexp_zones: Dict, overexp_analysis: Dict, aperture_mask: np.ndarray = None) -> np.ndarray:
        """
        Create comprehensive unusable mask combining all artifacts
        
        Args:
            image: Original image
            specular_contours: Detected specular reflection contours
            overexp_zones: Overexposure zone masks
            overexp_analysis: Overexposure analysis results
            
        Returns:
            Binary mask where 255 = unusable, 0 = usable for SLAM
        """
        
        h, w = image.shape[:2]
        final_mask = np.zeros((h, w), dtype=np.uint8)

        # 1. Add aperture mask if provided  # ADD THIS SECTION
        if aperture_mask is not None:
            if aperture_mask.shape[:2] != (h, w):
                aperture_mask = cv2.resize(aperture_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            final_mask = cv2.bitwise_or(final_mask, aperture_mask)
        
        # 1. Add specular reflections to mask
        specular_mask = self._create_specular_mask(specular_contours, (h, w))
        final_mask = cv2.bitwise_or(final_mask, specular_mask)
        
        # 2. Add overexposure regions based on viability analysis
        overexp_mask = self._create_overexposure_mask(overexp_zones, overexp_analysis, (h, w))
        final_mask = cv2.bitwise_or(final_mask, overexp_mask)
        
        # 3. Clean up the mask
        final_mask = self._cleanup_mask(final_mask)

        
        return final_mask
    
    def _create_specular_mask(self, contours: List, image_shape: tuple) -> np.ndarray:
        """Create mask for specular reflections with slight dilation"""
        
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        if not contours:
            return mask
        
        # Draw filled contours
        cv2.drawContours(mask, contours, -1, 255, -1)
        
        # Dilate slightly to include reflection boundaries
        mask = cv2.dilate(mask, self.small_kernel, iterations=2)
        
        return mask
    
    def _create_overexposure_mask(self, zones: Dict, analysis: Dict, image_shape: tuple) -> np.ndarray:
        """Create mask for overexposure based on viability analysis"""
        
        h, w = image_shape
        mask = np.zeros((h, w), dtype=np.uint8)
        
        # Always mask severe overexposure
        if 'severe_hard' in zones and zones['severe_hard'] is not None:
            severe_mask = zones['severe_hard']
            if severe_mask.shape[:2] != (h, w):
                severe_mask = cv2.resize(severe_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = cv2.bitwise_or(mask, severe_mask.astype(np.uint8))
        
        # Mask non-viable moderate overexposure
        if not analysis.get('moderate_viable', False) and 'moderate_hard' in zones and zones['moderate_hard'] is not None:
            moderate_mask = zones['moderate_hard']
            if moderate_mask.shape[:2] != (h, w):
                moderate_mask = cv2.resize(moderate_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = cv2.bitwise_or(mask, moderate_mask.astype(np.uint8))
        
        # Mask non-viable mild overexposure
        if not analysis.get('mild_viable', False) and 'mild_hard' in zones and zones['mild_hard'] is not None:
            mild_mask = zones['mild_hard']
            if mild_mask.shape[:2] != (h, w):
                mild_mask = cv2.resize(mild_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            mask = cv2.bitwise_or(mask, mild_mask.astype(np.uint8))
        
        return mask
    
    def _cleanup_mask(self, mask: np.ndarray) -> np.ndarray:
        """Clean up mask using morphological operations"""
        
        # Remove small isolated regions
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self.small_kernel)
        
        # Fill small holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self.medium_kernel)
        
        # Remove very small regions that won't affect SLAM
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cleaned_mask = np.zeros_like(mask)
        
        min_area = 10  # Minimum area to keep in mask
        for contour in contours:
            if cv2.contourArea(contour) >= min_area:
                cv2.drawContours(cleaned_mask, [contour], -1, 255, -1)
        
        return cleaned_mask
