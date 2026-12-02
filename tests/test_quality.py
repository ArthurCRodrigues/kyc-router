from pathlib import Path
import unittest

import cv2
import numpy as np

from kyc_router.canonical import canonical_photo, canonical_template
from kyc_router.quality import FEATURES, load_feature_config, quality_features, timed_quality_features

ROOT = Path(__file__).resolve().parents[1]


def gray_rgb(values):
    values = np.asarray(values, np.uint8)
    return np.repeat(values[..., None], 3, axis=2)


class QualityFeatureTests(unittest.TestCase):
    def test_frozen_config_loads(self):
        config = load_feature_config(ROOT / "configs/quality_features_v1.json")
        self.assertEqual((config["dark_threshold"], config["bright_threshold"]), (33, 229))
        self.assertEqual(tuple(config["features"]), FEATURES)

    def test_hand_computed_values(self):
        image = gray_rgb([[0, 33, 34, 228], [229, 255, 100, 100]])
        f = quality_features(image, dark_threshold=33, bright_threshold=229)
        self.assertEqual(set(f), set(FEATURES))
        self.assertAlmostEqual(f["mean_brightness"], np.mean([0, 33, 34, 228, 229, 255, 100, 100]))
        self.assertAlmostEqual(f["contrast"], np.std([0, 33, 34, 228, 229, 255, 100, 100]))
        self.assertEqual(f["dark_pixel_fraction"], 2 / 8)   # 0 and 33: the cut-off is inclusive
        self.assertEqual(f["bright_pixel_fraction"], 2 / 8)  # 229 and 255

    def test_flat_image_has_zero_sharpness_and_contrast(self):
        f = quality_features(gray_rgb(np.full((20, 30), 128)), dark_threshold=33, bright_threshold=229)
        self.assertEqual(f["sharpness"], 0.0)
        self.assertEqual(f["contrast"], 0.0)

    def test_blur_lowers_sharpness(self):
        rng = np.random.default_rng(0)
        image = gray_rgb(rng.integers(0, 256, (64, 64)))
        blurred = cv2.GaussianBlur(image, (0, 0), 2.0)
        sharp = quality_features(image, dark_threshold=33, bright_threshold=229)["sharpness"]
        soft = quality_features(blurred, dark_threshold=33, bright_threshold=229)["sharpness"]
        self.assertLess(soft, sharp / 10)

    def test_threshold_order_is_checked(self):
        with self.assertRaises(ValueError):
            quality_features(gray_rgb([[1]]), dark_threshold=200, bright_threshold=100)

    def test_timed_features_match_untimed(self):
        config = load_feature_config(ROOT / "configs/quality_features_v1.json")
        image = gray_rgb(np.arange(256, dtype=np.uint8).reshape(16, 16))
        features, ms = timed_quality_features(image, config)
        self.assertEqual(features, quality_features(image, dark_threshold=33, bright_threshold=229))
        self.assertGreaterEqual(ms, 0)


class CanonicalImageTests(unittest.TestCase):
    def test_template_is_resized_and_converted_to_rgb(self):
        bgr = np.zeros((136, 216, 3), np.uint8)
        bgr[..., 0] = 255  # blue in OpenCV order
        out = canonical_template(bgr, size=(108, 68))
        self.assertEqual(out.shape, (68, 108, 3))
        self.assertTrue((out[..., 2] == 255).all() and (out[..., 0] == 0).all())

    def test_photo_corners_map_to_canonical_frame(self):
        bgr = np.zeros((100, 100, 3), np.uint8)
        bgr[20:80, 10:90] = (0, 0, 255)  # red card on black
        out = canonical_photo(bgr, [(10, 20), (89, 20), (89, 79), (10, 79)], size=(80, 60))
        self.assertEqual(out.shape, (60, 80, 3))
        self.assertGreater(out[..., 0].mean(), 250)  # red channel fills the frame after RGB conversion

    def test_photo_requires_four_corners(self):
        with self.assertRaises(ValueError):
            canonical_photo(np.zeros((10, 10, 3), np.uint8), [(0, 0), (1, 1), (2, 2)])


if __name__ == "__main__":
    unittest.main()
