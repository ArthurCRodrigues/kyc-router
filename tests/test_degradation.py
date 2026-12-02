import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from kyc_router.degradation import FAMILIES, degrade, load_degradation_config

CONFIG = load_degradation_config(Path(__file__).resolve().parents[1] / "configs/controlled_degradations_v1.json")


def card(seed=0):
    rng = np.random.default_rng(seed)
    image = np.full((68, 108, 3), 200, np.uint8)
    image[20:40, 10:90] = rng.integers(0, 80, (20, 80, 3), dtype=np.uint8)
    return image


def notebook_bgr(image_bgr, family, value):
    """Reference copy of notebook 03's BGR transforms."""
    if family == "blur":
        return cv2.GaussianBlur(image_bgr, ksize=(0, 0), sigmaX=value)
    if family == "downsampling":
        h, w = image_bgr.shape[:2]
        small = cv2.resize(image_bgr, (max(1, round(w * value)), max(1, round(h * value))), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    if family == "jpeg":
        ok, encoded = cv2.imencode(".jpg", image_bgr, [cv2.IMWRITE_JPEG_QUALITY, value])
        assert ok
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    return np.clip(image_bgr.astype(np.float32) * value, 0, 255).astype(np.uint8)


class DegradationTests(unittest.TestCase):
    def test_rgb_api_matches_notebook_bgr_pixels(self):
        rgb = card()
        for family in FAMILIES:
            for severity in range(1, 6):
                value = CONFIG[family]["severity"][str(severity)]
                expected = cv2.cvtColor(notebook_bgr(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), family, value), cv2.COLOR_BGR2RGB)
                actual, _ = degrade(rgb, family, severity, CONFIG)
                np.testing.assert_array_equal(actual, expected, err_msg=f"{family} {severity}")

    def test_severity_zero_is_clean_copy_with_none_metadata(self):
        rgb = card()
        for family in FAMILIES:
            out, meta = degrade(rgb, family, 0, CONFIG)
            np.testing.assert_array_equal(out, rgb)
            self.assertIsNot(out, rgb)
            self.assertEqual(meta["degradation_family"], "none")
            self.assertEqual(meta["parameter_values"], {})

    def test_metadata_records_direction_and_parameter(self):
        _, under = degrade(card(), "underexposure", 3, CONFIG)
        _, jpeg = degrade(card(), "jpeg", 2, CONFIG)
        self.assertEqual(under["exposure_direction"], "under")
        self.assertEqual(under["parameter_values"], {"factor": 0.5})
        self.assertIsNone(jpeg["exposure_direction"])
        self.assertEqual(jpeg["parameter_values"], {"quality": 20})
        self.assertEqual(jpeg["transform_version"], "v1")

    def test_source_is_not_modified_and_output_is_deterministic(self):
        rgb = card()
        before = rgb.copy()
        a, _ = degrade(rgb, "jpeg", 4, CONFIG)
        b, _ = degrade(rgb, "jpeg", 4, CONFIG)
        np.testing.assert_array_equal(rgb, before)
        np.testing.assert_array_equal(a, b)

    def test_damage_grows_with_severity(self):
        rgb = card(1)
        for family in FAMILIES:
            change = [np.abs(degrade(rgb, family, s, CONFIG)[0].astype(int) - rgb).mean() for s in range(6)]
            self.assertEqual(change[0], 0)
            self.assertGreater(change[5], change[1], family)

    def test_rejects_unknown_inputs(self):
        with self.assertRaises(ValueError):
            degrade(card(), "rain", 1, CONFIG)
        with self.assertRaises(ValueError):
            degrade(card(), "blur", 6, CONFIG)
        with self.assertRaises(TypeError):
            degrade(card().astype(np.float32), "blur", 1, CONFIG)

    def test_config_must_define_all_levels(self):
        broken = json.loads(json.dumps(CONFIG))
        del broken["jpeg"]["severity"]["5"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "broken.json"
            path.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):
                load_degradation_config(path)


if __name__ == "__main__":
    unittest.main()
