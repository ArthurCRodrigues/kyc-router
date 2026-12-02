"""Frozen Phase 2 controlled degradations, one family at a time.

Extracted from notebooks/03_controlled_degradations.ipynb. The notebook applied
each transform to BGR pixels. Blur, resizing, and exposure act on each channel
independently, so channel order cannot change their result. JPEG's color
conversion assumes BGR, so this RGB API converts to BGR around the encoder to
reproduce the notebook's pixels exactly.

Severity values live in configs/controlled_degradations_v1.json. Degradation
family and severity are benchmark metadata: a deployed router must never receive
them (EXPERIMENT_DESIGN.md section 11.3).
"""

from collections.abc import Mapping
import json
from pathlib import Path

import cv2
import numpy as np

from .geometry import check_rgb

FAMILIES = ("blur", "downsampling", "jpeg", "underexposure", "overexposure")
SEVERITIES = range(6)
_PARAMETER = {"blur": "sigma", "downsampling": "scale", "jpeg": "quality",
              "underexposure": "factor", "overexposure": "factor"}


def load_degradation_config(path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("transform_version") != "v1":
        raise ValueError("Unsupported degradation transform version.")
    for family in FAMILIES:
        if config[family]["parameter"] != _PARAMETER[family]:
            raise ValueError(f"Unexpected parameter for {family}.")
        if set(config[family]["severity"]) != {str(s) for s in SEVERITIES}:
            raise ValueError(f"{family} must define severities 0-5.")
    return config


def apply_blur(image: np.ndarray, sigma: float) -> np.ndarray:
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if sigma == 0:
        return image.copy()
    return cv2.GaussianBlur(image, ksize=(0, 0), sigmaX=sigma)


def apply_downsampling(image: np.ndarray, scale: float) -> np.ndarray:
    """Shrink with area averaging, then enlarge back: detail is lost, size is kept."""
    if not 0 < scale <= 1:
        raise ValueError("scale must be in the interval (0, 1]")
    if scale == 1:
        return image.copy()
    height, width = image.shape[:2]
    small = cv2.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)


def apply_jpeg(image_rgb: np.ndarray, quality: int) -> np.ndarray:
    """Encode/decode round trip; quality 100 is treated as the clean identity."""
    if not 1 <= quality <= 100:
        raise ValueError("quality must be between 1 and 100")
    if quality == 100:
        return image_rgb.copy()
    ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
                               [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise RuntimeError("JPEG encoding failed")
    decoded = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if decoded is None:
        raise RuntimeError("JPEG decoding failed")
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


def apply_exposure(image: np.ndarray, factor: float) -> np.ndarray:
    """Multiply intensities and clip: <1 darkens, >1 brightens and saturates."""
    if factor <= 0:
        raise ValueError("factor must be positive")
    if factor == 1:
        return image.copy()
    return np.clip(image.astype(np.float32) * factor, 0, 255).astype(np.uint8)


_APPLY = {"blur": apply_blur, "downsampling": apply_downsampling, "jpeg": apply_jpeg,
          "underexposure": apply_exposure, "overexposure": apply_exposure}


def degrade(image_rgb: np.ndarray, family: str, severity: int, config: Mapping) -> tuple[np.ndarray, dict]:
    """Return one degraded copy and its contract section 10.6 metadata.

    Severity 0 is an exact clean copy recorded as family ``none``. The source
    array is never modified. No randomness is used, so ``random_seed`` is None.
    """
    check_rgb(image_rgb)
    if family not in FAMILIES:
        raise ValueError(f"Unknown degradation family: {family}")
    if severity not in SEVERITIES:
        raise ValueError("severity must be between 0 and 5")
    value = config[family]["severity"][str(severity)]
    degraded = _APPLY[family](image_rgb, value)
    clean = severity == 0
    metadata = {
        "degradation_family": "none" if clean else family,
        "exposure_direction": None if clean or "exposure" not in family else family.removesuffix("exposure"),
        "severity": severity,
        "parameter_values": {} if clean else {_PARAMETER[family]: value},
        "random_seed": None,
        "transform_version": config["transform_version"],
    }
    return degraded, metadata
