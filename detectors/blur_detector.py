"""
detectors/blur_detector.py
Hybrid blur detection for endoscopy frames (adapted from your HybridBlurDetector)
"""

import cv2
import numpy as np
from typing import Tuple, Dict
from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)

@dataclass
class BlurAnalysisResult:
    """Result of blur analysis"""
    blur_score: float
    is_sharp: bool
    confidence: float
    blur_severity: str
    view_type: str
    recommended_action: str
    metrics: Dict
    region_analysis: Dict

class HybridBlurDetector:
    """
    Hybrid blur detection optimized for nasal endoscopy
    Adapts thresholds based on view type (close-up vs distant)
    """
    
    def __init__(self, sharp_threshold: float = 150.0, moderate_threshold: float = 80.0, 
                 blurry_threshold: float = 30.0):
        self.sharp_threshold = sharp_threshold
        self.moderate_threshold = moderate_threshold
        self.blurry_threshold = blurry_threshold
        
        # Close-up view adjustment factors
        self.close_up_factor = 0.6
        self.texture_weight = 0.4
        self.edge_weight = 0.6
        
        logger.debug(f"Initialized HybridBlurDetector with thresholds: {sharp_threshold}, {moderate_threshold}, {blurry_threshold}")
    
    def analyze_frame(self, image: np.ndarray) -> BlurAnalysisResult:
        """Perform complete blur analysis on a frame"""
        
        region_analysis = self._analyze_image_regions(image)
        view_type = self._detect_view_type(image, region_analysis)
        blur_score, metrics = self._calculate_hybrid_blur_score(image, view_type)
        severity, is_sharp, confidence = self._classify_blur_severity(blur_score, view_type)
        action = self._determine_action(blur_score, severity, view_type, region_analysis)
        
        return BlurAnalysisResult(
            blur_score=blur_score,
            is_sharp=is_sharp,
            confidence=confidence,
            blur_severity=severity,
            view_type=view_type,
            recommended_action=action,
            metrics=metrics,
            region_analysis=region_analysis
        )
    
    def _analyze_image_regions(self, image: np.ndarray) -> Dict:
        """Analyze different regions of the image"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        h, w = gray.shape
        
        # Analyze center region
        center_y1, center_y2 = h//4, 3*h//4
        center_x1, center_x2 = w//4, 3*w//4
        center_region = gray[center_y1:center_y2, center_x1:center_x2]
        
        center_blur = self._calculate_laplacian_variance(center_region)
        full_blur = self._calculate_laplacian_variance(gray)
        
        return {
            'center_blur_score': center_blur,
            'full_blur_score': full_blur,
            'center_to_full_ratio': center_blur / (full_blur + 1e-6),
            'mean_intensity': float(np.mean(gray)),
            'intensity_std': float(np.std(gray)),
            'dark_pixel_ratio': float(np.sum(gray < 30) / (h * w)),
            'bright_pixel_ratio': float(np.sum(gray > 220) / (h * w))
        }
    
    def _detect_view_type(self, image: np.ndarray, region_analysis: Dict) -> str:
        """Detect view type for adaptive thresholding"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        edges = cv2.Canny(gray, 50, 150)
        edge_density = np.sum(edges > 0) / (gray.shape[0] * gray.shape[1])
        
        close_up_indicators = 0
        distant_indicators = 0
        
        # Various heuristics for view type detection
        if edge_density < 0.1:
            close_up_indicators += 1
        elif edge_density > 0.2:
            distant_indicators += 1
        
        if region_analysis['center_to_full_ratio'] > 0.8:
            close_up_indicators += 1
        
        if region_analysis['intensity_std'] > 15 and region_analysis['intensity_std'] < 50:
            close_up_indicators += 1
        elif region_analysis['intensity_std'] > 60:
            distant_indicators += 1
        
        if close_up_indicators >= 2:
            return "close_up"
        elif distant_indicators >= 2:
            return "distant"
        else:
            return "mixed"
    
    def _calculate_hybrid_blur_score(self, image: np.ndarray, view_type: str) -> Tuple[float, Dict]:
        """Calculate blur score using view-type-appropriate metrics"""
        
        laplacian_var = self._calculate_laplacian_variance(image)
        local_std = self._calculate_local_std(image)
        grad_std = self._calculate_gradient_magnitude_std(image)
        high_freq_ratio, mid_freq_energy = self._calculate_frequency_content(image)
        
        metrics = {
            'laplacian_variance': laplacian_var,
            'local_std': local_std,
            'gradient_std': grad_std,
            'high_freq_ratio': high_freq_ratio,
            'mid_freq_energy': mid_freq_energy
        }
        
        if view_type == "close_up":
            scaled_local_std = local_std * 8
            scaled_grad_std = grad_std * 2
            scaled_freq = mid_freq_energy * 1000
            
            blur_score = (
                laplacian_var * 0.3 +
                scaled_local_std * 0.35 +
                scaled_grad_std * 0.25 +
                scaled_freq * 0.1
            )
        elif view_type == "distant":
            scaled_local_std = local_std * 6
            scaled_freq = high_freq_ratio * 500
            
            blur_score = (
                laplacian_var * 0.6 +
                scaled_local_std * 0.2 +
                grad_std * 0.15 +
                scaled_freq * 0.05
            )
        else:  # mixed
            scaled_local_std = local_std * 7
            scaled_grad_std = grad_std * 1.5
            scaled_freq = (high_freq_ratio + mid_freq_energy) * 300
            
            blur_score = (
                laplacian_var * 0.45 +
                scaled_local_std * 0.3 +
                scaled_grad_std * 0.2 +
                scaled_freq * 0.05
            )
        
        return float(blur_score), metrics
    
    def _calculate_laplacian_variance(self, image: np.ndarray) -> float:
        """Calculate Laplacian variance for edge detection"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return float(laplacian.var())
    
    def _calculate_local_std(self, image: np.ndarray, window_size: int = 15) -> float:
        """Calculate local standard deviation"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        gray_float = gray.astype(np.float32)
        kernel = np.ones((window_size, window_size), np.float32) / (window_size * window_size)
        local_mean = cv2.filter2D(gray_float, -1, kernel)
        local_variance = cv2.filter2D(gray_float**2, -1, kernel) - local_mean**2
        local_std_map = np.sqrt(np.maximum(local_variance, 0))
        return float(np.mean(local_std_map))
    
    def _calculate_gradient_magnitude_std(self, image: np.ndarray) -> float:
        """Calculate standard deviation of gradient magnitudes"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(grad_x**2 + grad_y**2)
        return float(np.std(gradient_magnitude))
    
    def _calculate_frequency_content(self, image: np.ndarray) -> Tuple[float, float]:
        """Analyze frequency content using FFT"""
        if len(image.shape) == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            gray = image.copy()
        
        f_transform = np.fft.fft2(gray)
        f_shift = np.fft.fftshift(f_transform)
        magnitude_spectrum = np.abs(f_shift)
        
        rows, cols = gray.shape
        crow, ccol = rows // 2, cols // 2
        
        # High frequency region
        radius_high = min(rows, cols) // 4
        y, x = np.ogrid[:rows, :cols]
        high_freq_mask = (x - ccol)**2 + (y - crow)**2 >= radius_high**2
        
        # Mid frequency region
        radius_mid_inner = min(rows, cols) // 8
        radius_mid_outer = min(rows, cols) // 4
        mid_freq_mask = ((x - ccol)**2 + (y - crow)**2 >= radius_mid_inner**2) & \
                       ((x - ccol)**2 + (y - crow)**2 < radius_mid_outer**2)
        
        total_energy = np.sum(magnitude_spectrum**2)
        high_freq_energy = np.sum(magnitude_spectrum[high_freq_mask]**2)
        mid_freq_energy = np.sum(magnitude_spectrum[mid_freq_mask]**2)
        
        high_freq_ratio = high_freq_energy / (total_energy + 1e-10)
        mid_freq_norm = mid_freq_energy / (total_energy + 1e-10)
        
        return float(high_freq_ratio), float(mid_freq_norm)
    
    def _classify_blur_severity(self, blur_score: float, view_type: str) -> Tuple[str, bool, float]:
        """Classify blur severity with view-type-adapted thresholds"""
        
        # Adjust thresholds for view type
        if view_type == "close_up":
            factor = self.close_up_factor
        elif view_type == "distant":
            factor = 1.0
        else:
            factor = 0.8
        
        sharp_thresh = self.sharp_threshold * factor
        moderate_thresh = self.moderate_threshold * factor
        blurry_thresh = self.blurry_threshold * factor
        
        if blur_score >= sharp_thresh:
            return 'sharp', True, min(1.0, 0.8 + (blur_score - sharp_thresh) / sharp_thresh * 0.2)
        elif blur_score >= moderate_thresh:
            return 'moderate', True, 0.6 + (blur_score - moderate_thresh) / (sharp_thresh - moderate_thresh) * 0.2
        elif blur_score >= blurry_thresh:
            return 'blurry', False, 0.3 + (blur_score - blurry_thresh) / (moderate_thresh - blurry_thresh) * 0.3
        else:
            return 'very_blurry', False, min(0.3, blur_score / blurry_thresh * 0.3)
    
    def _determine_action(self, blur_score: float, severity: str, view_type: str, region_analysis: Dict) -> str:
        """Determine recommended action based on analysis"""
        
        if severity in ['sharp', 'moderate']:
            return 'keep'
        elif severity == 'blurry':
            return 'enhance' if region_analysis['center_blur_score'] > self.blurry_threshold * 0.5 else 'enhance'
        else:  # very_blurry
            if view_type == "close_up" and region_analysis['center_blur_score'] > self.blurry_threshold * 0.3:
                return 'enhance'
            else:
                return 'discard'
    
    def create_analysis_visualization(self, image: np.ndarray, result: BlurAnalysisResult) -> np.ndarray:
        """Create visualization of blur analysis"""
        
        vis = image.copy()
        
        # Color code by severity
        severity_colors = {
            'sharp': (0, 255, 0),
            'moderate': (0, 255, 255),
            'blurry': (0, 165, 255),
            'very_blurry': (0, 0, 255)
        }
        
        color = severity_colors.get(result.blur_severity, (255, 255, 255))
        
        # Add overlay information
        cv2.putText(vis, f"Blur Score: {result.blur_score:.1f}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(vis, f"Severity: {result.blur_severity.upper()}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(vis, f"View Type: {result.view_type}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        cv2.putText(vis, f"Action: {result.recommended_action}", (10, 120), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        return vis



