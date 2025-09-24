"""
utils/file_utils.py
File handling utilities for the preprocessing pipeline
"""

import os
import cv2
from pathlib import Path
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)

def get_image_files(input_dir: str) -> List[str]:
    """Get all image files from input directory"""
    
    input_path = Path(input_dir)
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif', '.JPG', '.JPEG', '.PNG'}
    
    image_files = []
    for ext in image_extensions:
        image_files.extend(input_path.glob(f'*{ext}'))
        image_files.extend(input_path.glob(f'**/*{ext}'))  # Include subdirectories
    
    # Convert to strings and sort
    image_files = [str(f) for f in image_files]
    image_files.sort()
    
    logger.info(f"Found {len(image_files)} image files in {input_dir}")
    return image_files

def setup_output_directories(output_dir: str) -> Dict[str, Path]:
    """Setup all output directories and return paths"""
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Define directory structure
    directories = {
        'usable_frames': output_path / 'usable_frames',           # Final frames for SLAM
        'slam_masks': output_path / 'slam_masks',                # ADD THIS LINE
        'unusable_masks': output_path / 'unusable_masks', 
        'filtered_out': output_path / 'filtered_out',            # Frames too poor for SLAM
        'visualizations': output_path / 'visualizations',        # Debug visualizations
        'intermediate': output_path / 'intermediate',            # Intermediate detection results
        'comparisons': output_path / 'comparisons',              # Before/after comparisons
        'logs': output_path / 'logs',                           # Processing logs
        'analysis': output_path / 'analysis'                    # Analysis files
    }
    
    # Create all directories
    for name, path in directories.items():
        path.mkdir(parents=True, exist_ok=True)
        logger.debug(f"Created directory: {path}")
    
    # Create README files explaining each directory
    readme_contents = {
        'usable_frames': """USABLE FRAMES FOR SLAM
This directory contains frames that passed quality checks and are suitable for SLAM processing.
- High quality frames are used as-is
- Lower quality frames may have been gently enhanced
- Apply corresponding masks from unusable_masks/ directory to exclude problematic regions
""",
        'unusable_masks': """UNUSABLE REGION MASKS
Binary masks marking regions unsuitable for SLAM feature detection:
- White pixels (255) = unusable regions (specular reflections, overexposure, severe blur)
- Black pixels (0) = usable regions for SLAM
- Mask filename format: {original_name}_unusable_mask.png
""",
        'filtered_out': """FILTERED OUT FRAMES
Frames that failed quality assessment and should not be used for SLAM:
- Too much overexposure or artifacts
- Overall poor image quality
- Consider excluding these from your SLAM sequence
""",
        'visualizations': """DEBUG VISUALIZATIONS
Visual representations of the processing pipeline for each frame:
- Shows detected artifacts and processing decisions
- Useful for understanding why frames were processed a certain way
- Helps tune pipeline parameters
"""
    }
    
    for dir_name, content in readme_contents.items():
        readme_path = directories[dir_name] / 'README.txt'
        with open(readme_path, 'w') as f:
            f.write(content)
    
    return directories

def validate_image(image_path: str) -> bool:
    """Validate that an image can be loaded and has reasonable properties"""
    
    try:
        image = cv2.imread(str(image_path))
        if image is None:
            return False
        
        # Check dimensions
        h, w = image.shape[:2]
        if h < 100 or w < 100:  # Too small
            return False
        if h > 5000 or w > 5000:  # Unreasonably large
            return False
        
        return True
        
    except Exception:
        return False

# ================================================================

