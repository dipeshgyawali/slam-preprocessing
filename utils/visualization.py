"""
utils/visualization.py  
Visualization utilities for debugging and analysis
"""

import cv2
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

def create_pipeline_visualization(image: np.ndarray, result, blur_detector, 
                                specular_detector, overexposure_detector, 
                                mask_creator) -> np.ndarray:
    """
    Create comprehensive visualization showing all pipeline stages
    
    Args:
        image: Original input image
        result: FrameProcessingResult object
        detectors: The detector objects for re-running analysis
        
    Returns:
        Visualization image showing pipeline stages
    """
    
    try:
        h, w = image.shape[:2]
        
        # Create 2x3 grid layout with reasonable cell size
        max_cell_h, max_cell_w = 300, 400  # Reasonable max sizes
        cell_h = min(max_cell_h, h // 2)
        cell_w = min(max_cell_w, w // 3)
        
        # Ensure minimum size
        cell_h = max(cell_h, 200)
        cell_w = max(cell_w, 300)
        
        # Resize original for grid
        resized_original = cv2.resize(image, (cell_w, cell_h))
        
        # Re-run detections on the RESIZED image to avoid shape mismatches
        blur_result = blur_detector.analyze_frame(resized_original)
        specular_mask, specular_contours, specular_stats = specular_detector.detect_specular_reflections(resized_original)
        overexp_zones = overexposure_detector.create_exposure_zones(resized_original)
        overexp_analysis = overexposure_detector.analyze_exposure_distribution(resized_original, overexp_zones)
        
        # Create individual visualizations (all on resized image now)
        vis_images = []
        
        # 1. Original image
        original_vis = resized_original.copy()
        cv2.putText(original_vis, "ORIGINAL", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        vis_images.append(original_vis)
        
        # 2. Blur analysis
        blur_vis = _create_blur_visualization(resized_original, blur_result)
        vis_images.append(blur_vis)
        
        # 3. Specular detection  
        specular_vis = _create_specular_visualization(resized_original, specular_contours, specular_stats)
        vis_images.append(specular_vis)
        
        # 4. Overexposure analysis
        overexp_vis = _create_overexposure_visualization(resized_original, overexp_zones, overexp_analysis)
        vis_images.append(overexp_vis)
        
        # 5. Final mask (create on resized image to avoid shape issues)
        unusable_mask = mask_creator.create_comprehensive_mask(resized_original, specular_contours, overexp_zones, overexp_analysis)
        mask_vis = _create_mask_visualization(resized_original, unusable_mask)
        vis_images.append(mask_vis)
        
        # 6. Processing decision (use original result data but on resized image)
        decision_vis = _create_decision_visualization(resized_original, result)
        vis_images.append(decision_vis)
        
        # Combine into grid
        grid_h, grid_w = 2, 3
        grid = np.zeros((grid_h * cell_h, grid_w * cell_w, 3), dtype=np.uint8)
        
        for i, vis_img in enumerate(vis_images):
            if vis_img.shape[:2] != (cell_h, cell_w):
                vis_img = cv2.resize(vis_img, (cell_w, cell_h))
            
            row = i // grid_w
            col = i % grid_w
            y1, y2 = row * cell_h, (row + 1) * cell_h
            x1, x2 = col * cell_w, (col + 1) * cell_w
            grid[y1:y2, x1:x2] = vis_img
        
        # Add title and summary
        title_height = 60
        final_vis = np.zeros((grid_h * cell_h + title_height, grid_w * cell_w, 3), dtype=np.uint8)
        final_vis[title_height:] = grid
        
        # Add title
        title = f"Pipeline Analysis: {result.filename}"
        cv2.putText(final_vis, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        
        # Add decision
        decision_text = f"Decision: {result.processing_decision.replace('_', ' ').title()}"
        cv2.putText(final_vis, decision_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        
        return final_vis
        
    except Exception as e:
        # Fallback: create simple text-based visualization
        h, w = image.shape[:2]
        fallback_h, fallback_w = min(400, h), min(600, w)
        fallback = cv2.resize(image, (fallback_w, fallback_h)).copy()
        
        cv2.putText(fallback, f"Visualization Error: {str(e)[:50]}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(fallback, f"Decision: {result.processing_decision}", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(fallback, f"Blur: {result.blur_severity}", (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return fallback

def _create_blur_visualization(image: np.ndarray, blur_result) -> np.ndarray:
    """Create blur analysis visualization"""
    
    vis = image.copy()
    
    # Color code by severity
    severity_colors = {
        'sharp': (0, 255, 0),
        'moderate': (0, 255, 255),
        'blurry': (0, 165, 255),
        'very_blurry': (0, 0, 255)
    }
    
    color = severity_colors.get(blur_result.blur_severity, (255, 255, 255))
    
    # Add overlay
    cv2.putText(vis, "BLUR ANALYSIS", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, f"Score: {blur_result.blur_score:.1f}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(vis, f"Severity: {blur_result.blur_severity.upper()}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    cv2.putText(vis, f"View: {blur_result.view_type}", (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    
    return vis

def _create_specular_visualization(image: np.ndarray, contours: List, stats: Dict) -> np.ndarray:
    """Create specular reflection visualization"""
    
    vis = image.copy()
    
    # Draw contours
    if contours:
        cv2.drawContours(vis, contours, -1, (0, 255, 255), 2)
        
        # Mark centers
        for contour in contours:
            M = cv2.moments(contour)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(vis, (cx, cy), 3, (0, 255, 255), -1)
    
    cv2.putText(vis, "SPECULAR DETECT", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, f"Count: {stats['final_detections']}", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.putText(vis, f"Coverage: {stats['reflection_percentage']:.3f}%", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    
    return vis

def _create_overexposure_visualization(image: np.ndarray, zones: Dict, analysis: Dict) -> np.ndarray:
    """Create overexposure analysis visualization"""
    
    vis = image.copy()
    h, w = vis.shape[:2]
    
    # Create colored overlay for zones
    overlay = vis.copy()
    
    # Color code different exposure levels
    if 'mild' in zones and zones['mild'] is not None and np.any(zones['mild']):
        mild_zone = zones['mild']
        # Ensure correct shape
        if mild_zone.shape[:2] != (h, w):
            if mild_zone.dtype in [np.float32, np.float64]:
                mild_zone = cv2.resize(mild_zone, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                mild_zone = cv2.resize(mild_zone, (w, h), interpolation=cv2.INTER_NEAREST)
        
        mild_overlay = np.zeros_like(vis)
        mild_overlay[:, :] = [0, 255, 255]  # Yellow
        
        # Ensure mild_zone is proper format for stacking
        if mild_zone.dtype in [np.float32, np.float64]:
            mild_alpha = mild_zone
        else:
            mild_alpha = mild_zone.astype(np.float32) / 255.0
            
        mild_mask_3ch = np.stack([mild_alpha, mild_alpha, mild_alpha], axis=2)
        overlay = overlay.astype(np.float32)
        overlay = overlay * (1 - mild_mask_3ch * 0.3) + mild_overlay * mild_mask_3ch * 0.3
        overlay = overlay.astype(np.uint8)
    
    if 'moderate' in zones and zones['moderate'] is not None and np.any(zones['moderate']):
        mod_zone = zones['moderate']
        # Ensure correct shape
        if mod_zone.shape[:2] != (h, w):
            if mod_zone.dtype in [np.float32, np.float64]:
                mod_zone = cv2.resize(mod_zone, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                mod_zone = cv2.resize(mod_zone, (w, h), interpolation=cv2.INTER_NEAREST)
        
        mod_overlay = np.zeros_like(vis)
        mod_overlay[:, :] = [0, 165, 255]  # Orange
        
        if mod_zone.dtype in [np.float32, np.float64]:
            mod_alpha = mod_zone
        else:
            mod_alpha = mod_zone.astype(np.float32) / 255.0
            
        mod_mask_3ch = np.stack([mod_alpha, mod_alpha, mod_alpha], axis=2)
        overlay = overlay.astype(np.float32)
        overlay = overlay * (1 - mod_mask_3ch * 0.4) + mod_overlay * mod_mask_3ch * 0.4
        overlay = overlay.astype(np.uint8)
    
    if 'severe' in zones and zones['severe'] is not None and np.any(zones['severe']):
        sev_zone = zones['severe']
        # Ensure correct shape
        if sev_zone.shape[:2] != (h, w):
            if sev_zone.dtype in [np.float32, np.float64]:
                sev_zone = cv2.resize(sev_zone, (w, h), interpolation=cv2.INTER_LINEAR)
            else:
                sev_zone = cv2.resize(sev_zone, (w, h), interpolation=cv2.INTER_NEAREST)
        
        sev_overlay = np.zeros_like(vis)
        sev_overlay[:, :] = [0, 0, 255]  # Red
        
        if sev_zone.dtype in [np.float32, np.float64]:
            sev_alpha = sev_zone
        else:
            sev_alpha = sev_zone.astype(np.float32) / 255.0
            
        sev_mask_3ch = np.stack([sev_alpha, sev_alpha, sev_alpha], axis=2)
        overlay = overlay.astype(np.float32)
        overlay = overlay * (1 - sev_mask_3ch * 0.5) + sev_overlay * sev_mask_3ch * 0.5
        overlay = overlay.astype(np.uint8)
    
    cv2.putText(overlay, "OVEREXPOSURE", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(overlay, f"Problem: {analysis['problem_percentage']:.1f}%", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    cv2.putText(overlay, f"Rec: {analysis['recommendation'][:12]}", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
    
    return overlay

def _create_mask_visualization(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Create final unusable mask visualization"""
    
    # Resize mask to match image
    h, w = image.shape[:2]
    if mask.shape[:2] != (h, w):
        mask_resized = cv2.resize(mask, (w, h))
    else:
        mask_resized = mask
    
    # Create overlay
    vis = image.copy()
    
    # Red overlay for unusable regions
    red_overlay = np.zeros_like(vis)
    red_overlay[:, :] = [0, 0, 255]
    
    mask_norm = mask_resized.astype(np.float32) / 255.0
    mask_3ch = np.stack([mask_norm, mask_norm, mask_norm], axis=2)
    
    vis = vis.astype(np.float32)
    vis = vis * (1 - mask_3ch * 0.6) + red_overlay * mask_3ch * 0.6
    vis = vis.astype(np.uint8)
    
    unusable_percent = (np.sum(mask_resized > 0) / (h * w)) * 100
    
    cv2.putText(vis, "FINAL MASK", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(vis, f"Unusable: {unusable_percent:.1f}%", (10, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
    cv2.putText(vis, "Red = Unusable", (10, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
    
    return vis

def _create_decision_visualization(image: np.ndarray, result) -> np.ndarray:
    """Create processing decision visualization"""
    
    vis = image.copy()
    
    # Color code by decision
    decision_colors = {
        'use_as_is': (0, 255, 0),
        'use_with_mask': (0, 255, 255),
        'enhance_and_mask': (255, 255, 0),
        'filter_out': (0, 0, 255)
    }
    
    color = decision_colors.get(result.processing_decision, (255, 255, 255))
    
    # Add decision info
    cv2.putText(vis, "FINAL DECISION", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    decision_text = result.processing_decision.replace('_', ' ').title()
    cv2.putText(vis, decision_text, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    
    cv2.putText(vis, f"Quality: {result.final_quality_score:.2f}", (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)
    
    if result.enhancement_applied:
        enhancement_color = (0, 255, 0) if result.enhancement_success else (0, 100, 255)
        cv2.putText(vis, f"Enhanced: {'Yes' if result.enhancement_success else 'Failed'}", 
                   (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.4, enhancement_color, 1)
    
    return vis

def create_summary_visualization(results: Dict, output_path: str):
    """Create overall summary visualization of processing results"""
    
    stats = results['summary_stats']
    frame_results = results['frame_results']
    
    # Create summary image
    summary_img = np.zeros((600, 800, 3), dtype=np.uint8)
    
    # Title
    cv2.putText(summary_img, "ENDOSCOPY PREPROCESSING SUMMARY", 
               (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    
    # Statistics
    y_pos = 100
    stats_text = [
        f"Total Frames: {stats['total_processed']}",
        f"Use As-Is: {stats['use_as_is']} ({100*stats['use_as_is']/stats['total_processed']:.1f}%)",
        f"Use With Mask: {stats['use_with_mask']} ({100*stats['use_with_mask']/stats['total_processed']:.1f}%)",
        f"Enhanced: {stats['enhance_and_mask']} ({100*stats['enhance_and_mask']/stats['total_processed']:.1f}%)",
        f"Filtered Out: {stats['filtered_out']} ({100*stats['filtered_out']/stats['total_processed']:.1f}%)",
        "",
        f"Usable for SLAM: {stats['use_as_is'] + stats['use_with_mask'] + stats['enhance_and_mask']} frames"
    ]
    
    for text in stats_text:
        if text:  # Skip empty lines
            cv2.putText(summary_img, text, (50, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        y_pos += 30
    
    # Save summary
    cv2.imwrite(str(output_path), summary_img)
    logger.info(f"Summary visualization saved to: {output_path}")