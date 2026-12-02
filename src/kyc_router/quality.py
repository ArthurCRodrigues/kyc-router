"""Cheap image-quality features a router may observe (contract section 11.2).

Every feature is computed from the same canonical RGB array the pipelines
receive, after grayscale conversion. Nothing here knows the degradation family,
severity, identity, ground truth, or any pipeline outcome.

The dark/bright cut-offs are calibration values frozen in
configs/quality_features_v1.json from training/validation observations only.
"""

import json
from pathlib import Path
import time

import cv2
import numpy as np

from .geometry import check_rgb

FEATURES = ("sharpness", "mean_brightness", "contrast", "dark_pixel_fraction", "bright_pixel_fraction")


def load_feature_config(path) -> dict:
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if config.get("feature_version") != "quality_v1" or tuple(config.get("features", ())) != FEATURES:
        raise ValueError("Unsupported quality-feature configuration.")
    dark, bright = config["dark_threshold"], config["bright_threshold"]
    if not (isinstance(dark, int) and isinstance(bright, int) and 0 <= dark < bright <= 255):
        raise ValueError("Thresholds must be integers with 0 <= dark < bright <= 255.")
    return config


def grayscale(image_rgb: np.ndarray) -> np.ndarray:
    check_rgb(image_rgb)
    return cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)


def quality_features(image_rgb: np.ndarray, *, dark_threshold: int, bright_threshold: int) -> dict:
    """Return the five v1 features as plain floats.

    - sharpness: variance of the 3x3 grayscale Laplacian (edge energy);
    - mean_brightness / contrast: grayscale mean and standard deviation, 0-255;
    - dark_pixel_fraction: share of pixels with gray <= dark_threshold;
    - bright_pixel_fraction: share of pixels with gray >= bright_threshold.
    """
    if not 0 <= dark_threshold < bright_threshold <= 255:
        raise ValueError("Thresholds must satisfy 0 <= dark < bright <= 255.")
    gray = grayscale(image_rgb)
    return {
        "sharpness": float(cv2.Laplacian(gray, cv2.CV_64F).var()),
        "mean_brightness": float(gray.mean()),
        "contrast": float(gray.std()),
        "dark_pixel_fraction": float(np.count_nonzero(gray <= dark_threshold) / gray.size),
        "bright_pixel_fraction": float(np.count_nonzero(gray >= bright_threshold) / gray.size),
    }


def timed_quality_features(image_rgb: np.ndarray, config) -> tuple[dict, float]:
    """Features plus their CPU wall time in milliseconds (the router's own cost)."""
    start = time.perf_counter()
    features = quality_features(image_rgb, dark_threshold=config["dark_threshold"],
                                bright_threshold=config["bright_threshold"])
    return features, (time.perf_counter() - start) * 1000
