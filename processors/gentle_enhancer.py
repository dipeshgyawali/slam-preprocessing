# ================================================================

"""
processors/gentle_enhancer.py
Gentle enhancement for blurry frames (adapted from your SimpleEnhancer)
"""

import cv2
import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger(__name__)

class GentleEnhancer:
    """
    Gentle enhancement for endoscopy frames with blur issues
    Focus: minimal noise amplification, preserve tissue appearance
    """
    
    def __init__(self):
        logger.debug("Initialized GentleEnhancer")
    
    def enhance_frame_gentle(self, image: np.ndarray, blur_result) -> Tuple[np.ndarray, str]:
        """
        Apply gentle enhancement based on blur analysis
        
        Args:
            image: Input image
            blur_result: BlurAnalysisResult from blur detector
            
        Returns:
            (enhanced_image, enhancement_method)
        """
        
        severity = blur_result.blur_severity
        view_type = blur_result.view_type
        mean_intensity = blur_result.region_analysis.get('mean_intensity', 128)
        
        # Start with noise reduction
        enhanced = self._denoise_bilateral(image)
        method_used = "none"
        
        try:
            if severity == 'sharp':
                # Sharp images don't need enhancement
                return enhanced, "none"
            
            elif severity == 'moderate':
                # Very gentle enhancement
                if mean_intensity < 100:  # Dark image
                    enhanced = self._brightness_adjustment(enhanced, gamma=1.1)
                
                enhanced = self._gentle_contrast_enhancement(enhanced, strength=1.2)
                enhanced = self._gentle_sharpening(enhanced, strength=0.3)
                method_used = "gentle_moderate"
                
            elif severity == 'blurry':
                # Moderate enhancement
                if mean_intensity < 80:  # Dark image
                    enhanced = self._brightness_adjustment(enhanced, gamma=1.2)
                
                if view_type == 'close_up':
                    enhanced = self._gentle_contrast_enhancement(enhanced, strength=1.4)
                    enhanced = self._gentle_sharpening(enhanced, strength=0.4)
                else:
                    enhanced = self._gentle_contrast_enhancement(enhanced, strength=1.3)
                    enhanced = self._gentle_sharpening(enhanced, strength=0.5)
                
                method_used = "gentle_blurry"
                
            else:  # very_blurry
                # Stronger but still conservative enhancement
                if mean_intensity < 70:
                    enhanced = self._brightness_adjustment(enhanced, gamma=1.3)
                
                enhanced = self._gentle_contrast_enhancement(enhanced, strength=1.6)
                enhanced = self._gentle_sharpening(enhanced, strength=0.7)
                
                # Final cleanup
                enhanced = self._denoise_bilateral(enhanced)
                method_used = "gentle_very_blurry"
                
        except Exception as e:
            logger.warning(f"Enhancement failed: {e}, using denoised only")
            method_used = "failed"
        
        return enhanced, method_used
    
    def _denoise_bilateral(self, image: np.ndarray) -> np.ndarray:
        """Gentle noise reduction while preserving edges"""
        return cv2.bilateralFilter(image, d=5, sigmaColor=40, sigmaSpace=40)
    
    def _gentle_contrast_enhancement(self, image: np.ndarray, strength: float = 1.2) -> np.ndarray:
        """Gentle contrast enhancement using conservative CLAHE"""
        
        if len(image.shape) == 3:
            # Work in LAB color space
            lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            
            # Conservative CLAHE settings
            clip_limit = min(2.0, strength)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
            l_enhanced = clahe.apply(l)
            
            enhanced_lab = cv2.merge([l_enhanced, a, b])
            return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)
        else:
            clip_limit = min(2.0, strength)
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
            return clahe.apply(image)
    
    def _gentle_sharpening(self, image: np.ndarray, strength: float = 0.5) -> np.ndarray:
        """Very gentle sharpening to avoid noise amplification"""
        
        sigma = 1.0
        enhancement_strength = min(strength, 1.0)
        
        if len(image.shape) == 3:
            enhanced = np.zeros_like(image, dtype=np.float32)
            for i in range(3):
                channel = image[:, :, i].astype(np.float32)
                blurred = cv2.GaussianBlur(channel, (0, 0), sigma)
                mask = channel - blurred
                
                # Only enhance significant edges (avoid noise)
                mask = np.where(np.abs(mask) > 3, mask, 0)
                enhanced[:, :, i] = channel + enhancement_strength * mask
            
            return np.clip(enhanced, 0, 255).astype(np.uint8)
        else:
            image_f = image.astype(np.float32)
            blurred = cv2.GaussianBlur(image_f, (0, 0), sigma)
            mask = image_f - blurred
            
            mask = np.where(np.abs(mask) > 3, mask, 0)
            enhanced = image_f + enhancement_strength * mask
            return np.clip(enhanced, 0, 255).astype(np.uint8)
    
    def _brightness_adjustment(self, image: np.ndarray, gamma: float = 1.1) -> np.ndarray:
        """Gentle brightness adjustment using mild gamma correction"""
        
        # Keep gamma close to 1.0
        gamma = max(0.8, min(gamma, 1.5))
        
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in np.arange(0, 256)]).astype(np.uint8)
        return cv2.LUT(image, table)