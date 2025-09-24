# detectors/aperture_detector.py
import cv2
import numpy as np
import math
from typing import Dict, Any, List, Tuple
import logging

logger = logging.getLogger(__name__)

class ApertureDetector:
    """
    Detects endoscopic aperture (circular/polygonal rim) and produces a mask where:
      - 255 = UNUSABLE (outside aperture + inner margin)
      -   0 = USABLE (inside aperture minus inner margin)

    Robustness improvements vs previous version:
      - Morphological close on foreground before contouring
      - Foreground ratio guard to avoid "aperture == whole frame"
      - Minimum area guard
      - Border-touching / too-big contour rejection
      - Fallback that ALWAYS masks truly dark background as unusable
    """

    def __init__(self, inner_margin_pixels: int = 15, bg_threshold: int = 10):
        """
        Args:
            inner_margin_pixels: pixels to exclude inside the detected rim
            bg_threshold: grayscale threshold below which pixels are considered background (outside scope)
        """
        self.inner_margin_pixels = int(max(0, inner_margin_pixels))
        self.bg_threshold = int(np.clip(bg_threshold, 0, 255))
        logger.debug("Initialized ApertureDetector inner_margin=%d bg_threshold=%d",
                     self.inner_margin_pixels, self.bg_threshold)

    # -------------------------------
    # Public API
    # -------------------------------
    def create_aperture_mask(self, image: np.ndarray) -> Tuple[np.ndarray, Dict]:
        """
        Create mask marking areas outside aperture + inner margin as UNUSABLE.

        Returns:
            aperture_mask: uint8 HxW, 255=unusable, 0=usable
            aperture_info: dict describing detected aperture (or 'general' fallback)
        """
        if image is None or image.size == 0:
            raise ValueError("ApertureDetector.create_aperture_mask: empty image")

        h, w = image.shape[:2]
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # ---- 1) Dynamic dark threshold (handles 'black' that is ~12-20) ----
        # Take a low percentile to capture the background floor, then add a small margin.
        p1 = np.percentile(gray, 1)  # very dark tail
        dyn_thr = int(min(255, max(self.bg_threshold, p1 + 5)))  # e.g., max(10, p1+5)

        # Candidate "dark" pixels
        dark_candidates = (gray <= dyn_thr).astype(np.uint8) * 255

        # ---- 2) Keep only dark regions connected to the frame borders (outside) ----
        # Seed flood-fill from all four corners.
        outside_bg = np.zeros_like(dark_candidates, dtype=np.uint8)
        ff_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)  # OpenCV floodFill mask needs 2px border

        # We flood-fill into a temporary buffer so we don't mutate original.
        tmp = dark_candidates.copy()
        for sx, sy in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
            if tmp[sy, sx] == 255:
                ff_mask[:] = 0
                # Flood fill "dark" background and write 128 into tmp; retrieve the filled region from ff_mask
                cv2.floodFill(tmp, ff_mask, seedPoint=(sx, sy), newVal=128, loDiff=0, upDiff=0)
                outside_bg |= (ff_mask[1:-1, 1:-1] > 0).astype(np.uint8) * 255

        # If nothing got filled (rare), fall back to simple threshold
        if not np.any(outside_bg):
            outside_bg = dark_candidates

        # ---- 3) Try to detect a reliable rim; start mask from outside background ----
        aperture_info = self._detect_aperture_from_frame(image)
        aperture_mask = outside_bg.copy()  # 255 outside already unusable

        # ---- 4) If a believable rim exists, carve inside = usable (0) and apply inner margin ----
        if aperture_info.get("type") in ("circle", "polygon") and aperture_info.get("rim_poly"):
            rim_points = np.array(
                [[int(px * w + 0.5), int(py * h + 0.5)] for px, py in aperture_info["rim_poly"]],
                dtype=np.int32
            )
            cv2.fillPoly(aperture_mask, [rim_points], 0)

            if self.inner_margin_pixels > 0:
                k = 2 * self.inner_margin_pixels + 1  # ensure odd kernel size
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
                # Grow UNUSABLE outward → shrinks the usable interior by 'inner_margin_pixels'
                aperture_mask = cv2.dilate(aperture_mask, kernel, iterations=1)

        # ---- 5) Small cleanup ----
        aperture_mask = cv2.morphologyEx(
            aperture_mask,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        )

        logger.debug(
            "aperture dyn_thr=%d (p1=%.1f, base=%d) unique=%s",
            dyn_thr, p1, self.bg_threshold, np.unique(aperture_mask)
        )

        return aperture_mask, aperture_info


    # -------------------------------
    # Internals
    # -------------------------------
    def _detect_aperture_from_frame(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Heuristic aperture detection with strong guards.
        Returns a dict:
            {
              "type": "circle"|"polygon"|"general",
              "shape": {...},
              "coordinate_mode": "normalized",
              "rim_poly": Optional[List[List[float]]],
            }
        """
        H, W = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

        # Simple heuristic: inside scope is "foreground" (not black background)
        bin_fg = (gray > self.bg_threshold).astype(np.uint8) * 255

        # Bridge gaps in rim; reduce tiny holes/noise
        bin_fg = cv2.morphologyEx(bin_fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        # Guard 1: if almost everything is foreground, treat as general (no rim)
        fg_ratio = bin_fg.mean() / 255.0
        if fg_ratio > 0.95:
            logger.debug("ApertureDetector: fg_ratio=%.3f > 0.95 → general", fg_ratio)
            return self._general_info()

        cnt = self._largest_contour(bin_fg)
        if cnt is None:
            logger.debug("ApertureDetector: no contour → general")
            return self._general_info()

        area = cv2.contourArea(cnt)
        if area < 1000:  # Guard 2: too small to be a valid aperture
            logger.debug("ApertureDetector: contour area too small (%g) → general", area)
            return self._general_info()

        # Guard 3: reject border-hugging or too-large contours
        x, y, w, h = cv2.boundingRect(cnt)
        touches_borders = (x <= 1) or (y <= 1) or (x + w >= W - 1) or (y + h >= H - 1)
        frame_area = H * W
        too_big = area > 0.95 * frame_area

        if touches_borders or too_big:
            logger.debug("ApertureDetector: border/too_big (touch=%s, area=%.3f%%) → general",
                         touches_borders, 100.0 * area / frame_area)
            return self._general_info()

        # Build normalized rim polyline
        pts = cnt.reshape(-1, 2)
        rim_poly: List[List[float]] = [[float(x) / W, float(y) / H] for (x, y) in pts]

        # Circle vs polygon by circularity
        peri = cv2.arcLength(cnt, True)
        circularity = 4.0 * math.pi * area / (peri * peri + 1e-6)

        (cx, cy), radius = cv2.minEnclosingCircle(cnt)
        cx_n, cy_n = float(cx / W), float(cy / H)
        dia_n = 2.0 * radius / min(W, H)

        if circularity > 0.90:
            info = {
                "type": "circle",
                "shape": {"center": [cx_n, cy_n], "diameter": float(dia_n)},
                "coordinate_mode": "normalized",
                "rim_poly": rim_poly,
            }
        else:
            info = {
                "type": "polygon",
                "shape": {"center": [cx_n, cy_n], "diameter": float(dia_n), "sides": 8, "rotation_deg": 0.0},
                "coordinate_mode": "normalized",
                "rim_poly": rim_poly,
            }

        logger.debug("ApertureDetector: detected %s (circ=%.3f, area=%.1f%%)",
                     info["type"], circularity, 100.0 * area / frame_area)
        return info

    @staticmethod
    def _largest_contour(bin_img: np.ndarray):
        contours, _ = cv2.findContours(bin_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return None
        return max(contours, key=cv2.contourArea)

    @staticmethod
    def _general_info() -> Dict[str, Any]:
        return {
            "type": "general",
            "shape": {"center": [0.5, 0.5], "width": 1.0, "height": 1.0},
            "coordinate_mode": "normalized",
            # No rim_poly for general
        }
