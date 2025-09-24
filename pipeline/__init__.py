
# pipeline/__init__.py
"""
Main pipeline processing logic
"""

from .sequential_processor import EndoscopyPreprocessingPipeline, FrameProcessingResult

__all__ = [
    'EndoscopyPreprocessingPipeline',
    'FrameProcessingResult'
]