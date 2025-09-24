# ================================================================

"""
detectors/specular_detector.py  
Robust specular reflection detection (adapted from your RobustSpecularDetector)
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class RobustSpecularDetector:
    """
    Robust specular reflection detector for endoscopic images
    Focuses on precise detection for masking rather than inpainting
    """
    
    def __init__(self, intensity_threshold: int = 220, saturation_threshold: int = 40,
                 min_area: int = 3, max_area: int = 300, min_circularity: float = 0.6,
                 contrast_ratio: float = 2.0, border_margin: int = 50):
        
        self.intensity_threshold = intensity_threshold
        self.saturation_threshold = saturation_threshold
        self.min_area = min_area
        self.max_area = max_area
        self.min_circularity = min_circularity
        self.contrast_ratio = contrast_ratio
        self.border_margin = border_margin
        
        # Morphological kernels
        self.small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        self.medium_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        
        logger.debug("Initialized RobustSpecularDetector")
    
    def detect_specular_reflections(self, image: np.ndarray) -> Tuple[np.ndarray, List, Dict]:
        """
        Main detection method - returns mask, contours, and statistics
        """
        
        # Stage 1: Border exclusion mask
        border_mask = self._create_border_mask(image.shape)
        
        # Stage 2: Detect white saturated regions
        white_regions_mask = self._detect_white_saturated_regions(image)
        white_regions_mask = cv2.bitwise_and(white_regions_mask, border_mask * 255)
        
        # Stage 3: Filter by local contrast
        contrast_filtered_mask = self._detect_local_maxima_with_contrast(image, white_regions_mask)
        
        # Stage 4: Morphological cleanup
        cleaned_mask = cv2.morphologyEx(contrast_filtered_mask, cv2.MORPH_OPEN, self.small_kernel)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, self.small_kernel)
        
        # Stage 5: Shape and size filtering
        final_mask, filtered_contours = self._filter_by_shape_and_size(cleaned_mask)
        
        # Calculate statistics
        stats = {
            'total_candidates': cv2.countNonZero(white_regions_mask),
            'after_contrast_filter': cv2.countNonZero(contrast_filtered_mask),
            'final_detections': len(filtered_contours),
            'total_reflection_area': sum(cv2.contourArea(c) for c in filtered_contours),
            'image_area': image.shape[0] * image.shape[1],
            'reflection_percentage': 0
        }
        
        if stats['image_area'] > 0:
            stats['reflection_percentage'] = (stats['total_reflection_area'] / stats['image_area']) * 100
        
        return final_mask, filtered_contours, stats
    
    def _create_border_mask(self, image_shape: Tuple[int, int]) -> np.ndarray:
        """Create mask to exclude border regions"""
        h, w = image_shape[:2]
        mask = np.ones((h, w), dtype=np.uint8)
        
        margin = self.border_margin
        mask[:margin, :] = 0
        mask[-margin:, :] = 0
        mask[:, :margin] = 0
        mask[:, -margin:] = 0
        
        return mask
    
    def _detect_white_saturated_regions(self, image: np.ndarray) -> np.ndarray:
        """Detect bright white regions with low saturation"""
        
        # Convert to HSV and RGB
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        h, s, v = cv2.split(hsv)
        b, g, r = cv2.split(image)
        
        # Multiple conditions for specular reflections
        high_intensity_mask = v >= self.intensity_threshold
        low_saturation_mask = s <= self.saturation_threshold
        
        # RGB channels should be similar and high (white appearance)
        min_rgb = np.minimum(np.minimum(r, g), b)
        max_rgb = np.maximum(np.maximum(r, g), b)
        rgb_diff = max_rgb - min_rgb
        
        rgb_bright_mask = min_rgb >= (self.intensity_threshold - 20)
        rgb_uniform_mask = rgb_diff <= 30
        
        # Combine all conditions
        specular_mask = (high_intensity_mask & low_saturation_mask & 
                        rgb_bright_mask & rgb_uniform_mask)
        
        return specular_mask.astype(np.uint8) * 255
    
    def _detect_local_maxima_with_contrast(self, image: np.ndarray, candidates_mask: np.ndarray) -> np.ndarray:
        """Find local maxima with high contrast to surroundings"""
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray_smooth = cv2.GaussianBlur(gray, (3, 3), 0.5)
        
        contours, _ = cv2.findContours(candidates_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_mask = np.zeros_like(candidates_mask)
        
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            
            # Skip if too close to borders
            if (x < self.border_margin or y < self.border_margin or 
                x + w > gray.shape[1] - self.border_margin or 
                y + h > gray.shape[0] - self.border_margin):
                continue
            
            # Analyze local contrast
            center_x, center_y = x + w//2, y + h//2
            radius = max(20, max(w, h) * 2)
            
            y1 = max(0, center_y - radius)
            y2 = min(gray.shape[0], center_y + radius)
            x1 = max(0, center_x - radius)
            x2 = min(gray.shape[1], center_x + radius)
            
            candidate_region = gray_smooth[y:y+h, x:x+w]
            candidate_max = np.max(candidate_region)
            candidate_mean = np.mean(candidate_region)
            
            context_region = gray_smooth[y1:y2, x1:x2]
            context_mask = np.ones_like(context_region, dtype=bool)
            rel_y, rel_x = y - y1, x - x1
            context_mask[rel_y:rel_y+h, rel_x:rel_x+w] = False
            
            if np.sum(context_mask) > 0:
                context_pixels = context_region[context_mask]
                context_mean = np.mean(context_pixels)
                
                contrast_ratio = candidate_max / max(context_mean, 1)
                brightness_diff = candidate_mean - context_mean
                
                # Apply contrast requirements
                if (contrast_ratio >= self.contrast_ratio and 
                    brightness_diff >= 40 and
                    candidate_max >= self.intensity_threshold and
                    context_mean < 180):
                    
                    cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        return filtered_mask
    
    def _filter_by_shape_and_size(self, mask: np.ndarray) -> Tuple[np.ndarray, List]:
        """Apply shape and size filtering"""
        
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered_contours = []
        filtered_mask = np.zeros_like(mask)
        
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if not (self.min_area <= area <= self.max_area):
                continue
            
            perimeter = cv2.arcLength(contour, True)
            if perimeter == 0:
                continue
            
            # Shape analysis
            circularity = 4 * np.pi * area / (perimeter * perimeter)
            x, y, w, h = cv2.boundingRect(contour)
            aspect_ratio = max(w, h) / max(min(w, h), 1)
            
            hull = cv2.convexHull(contour)
            hull_area = cv2.contourArea(hull)
            solidity = area / max(hull_area, 1) if hull_area > 0 else 0
            extent = area / (w * h)
            
            # Apply shape requirements
            if (circularity >= self.min_circularity and
                aspect_ratio <= 2.0 and
                solidity >= 0.7 and
                extent >= 0.4):
                
                filtered_contours.append(contour)
                cv2.drawContours(filtered_mask, [contour], -1, 255, -1)
        
        return filtered_mask, filtered_contours
    
    def visualize_results(self, image: np.ndarray, mask: np.ndarray, contours: List, stats: Dict) -> np.ndarray:
        """Create visualization of detection results"""
        
        result = image.copy()
        
        # Draw contours with size-based coloring
        for contour in contours:
            area = cv2.contourArea(contour)
            
            if area < 20:
                color = (0, 255, 0)    # Green - small
                thickness = 2
            elif area < 100:
                color = (0, 255, 255)  # Yellow - medium
                thickness = 3
            else:
                color = (0, 165, 255)  # Orange - large
                thickness = 3
            
            cv2.drawContours(result, [contour], -1, color, thickness)
            
            # Draw center point
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(result, (cx, cy), 2, color, -1)
        
        # Add statistics
        cv2.putText(result, f"Reflections: {stats['final_detections']}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.putText(result, f"Coverage: {stats['reflection_percentage']:.3f}%", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return result