"""Build the fixed-size canonical card image both extraction paths receive.

Extracted unchanged from the Phase 4 research loader (``experiments/donut_workshop.py``):
templates are area-resized; photographs are perspective-warped from their
annotated document quadrilateral. Inputs and intermediate work use OpenCV's BGR
order; the returned array is the RGB ``uint8`` handoff the pipelines expect.
"""

import cv2
import numpy as np

CANONICAL_SIZE = (1084, 680)


def _check_bgr(image_bgr: np.ndarray) -> None:
    if not isinstance(image_bgr, np.ndarray) or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError("Expected an H x W x 3 BGR NumPy array.")
    if image_bgr.dtype != np.uint8 or not image_bgr.size:
        raise ValueError("Expected a non-empty uint8 image.")


def canonical_template(image_bgr: np.ndarray, size: tuple[int, int] = CANONICAL_SIZE) -> np.ndarray:
    """Resize a flat template to the canonical size and return RGB pixels."""
    _check_bgr(image_bgr)
    resized = cv2.resize(image_bgr, size, interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def canonical_photo(
    image_bgr: np.ndarray,
    corners_xy,
    size: tuple[int, int] = CANONICAL_SIZE,
) -> np.ndarray:
    """Warp a photographed card from four ordered corners to canonical RGB.

    ``corners_xy`` follows the MIDV ``doc_quad`` order: top-left, top-right,
    bottom-right, bottom-left. Ground-truth corners make this an idealized
    localizer (EXPERIMENT_DESIGN.md section 6.2), not document detection.
    """
    _check_bgr(image_bgr)
    corners = np.asarray(corners_xy, dtype=np.float32)
    if corners.shape != (4, 2):
        raise ValueError("Expected four (x, y) corners.")
    width, height = size
    destination = np.asarray(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], dtype=np.float32)
    transform = cv2.getPerspectiveTransform(corners, destination)
    rectified = cv2.warpPerspective(image_bgr, transform, (width, height))
    return cv2.cvtColor(rectified, cv2.COLOR_BGR2RGB)
