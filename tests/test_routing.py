import json
import unittest

import numpy as np
import pandas as pd

from kyc_router.routing import (is_cascade, predict_expensive, route, summarize_route, tree_from_sklearn,
                                validate_policy)
from kyc_router.schema import REQUIRED_FIELDS

FEATURES = {"sharpness": 100.0, "mean_brightness": 150.0, "contrast": 40.0,
            "dark_pixel_fraction": 0.02, "bright_pixel_fraction": 0.01}


def table(cheap_correct, costly_correct, cheap_valid=None):
    rows = []
    for i, (a, b) in enumerate(zip(cheap_correct, costly_correct)):
        row = {"identity_key": f"id/{i}", "reference_characters": 70, **FEATURES,
               "sharpness": float(50 + 100 * i)}
        for name, correct in (("ocr", a), ("vlm", b)):
            row[f"{name}_correct_fields"] = correct
            row[f"{name}_document_em"] = correct == 7
            row[f"{name}_edit_distance"] = 7 - correct
            row[f"{name}_end_to_end_latency_ms"] = 100.0 if name == "ocr" else 1000.0
            for j, field in enumerate(REQUIRED_FIELDS):
                row[f"{name}_em_{field}"] = j < correct
        row["ocr_semantically_valid"] = True if cheap_valid is None else cheap_valid[i]
        rows.append(row)
    return pd.DataFrame(rows)


class PolicyTest(unittest.TestCase):
    def test_always_and_threshold_directions(self):
        self.assertEqual(route({"kind": "always", "route": "cheap"}, FEATURES), "cheap")
        below = {"kind": "threshold", "feature": "sharpness", "threshold": 150.0, "expensive_when": "below"}
        self.assertEqual(route(below, FEATURES), "expensive")
        self.assertEqual(route({**below, "expensive_when": "above"}, FEATURES), "cheap")

    def test_tree_walks_left_on_less_or_equal(self):
        policy = {"kind": "tree", "root": {"feature": "sharpness", "threshold": 100.0,
                                           "left": {"route": "expensive"}, "right": {"route": "cheap"}}}
        validate_policy(policy)
        self.assertEqual(route(policy, FEATURES), "expensive")
        self.assertEqual(route(policy, {**FEATURES, "sharpness": 100.5}), "cheap")

    def test_tree_rejects_forbidden_inputs(self):
        bad = {"kind": "tree", "root": {"feature": "ocr_correct_fields", "threshold": 3,
                                        "left": {"route": "cheap"}, "right": {"route": "cheap"}}}
        with self.assertRaises(ValueError):
            validate_policy(bad)

    def test_cascade_needs_cheap_validity(self):
        policy = {"kind": "cascade", "escalate_when": "cheap_output_invalid"}
        self.assertTrue(is_cascade(policy))
        self.assertEqual(route(policy, FEATURES, cheap_output_valid=False), "expensive")
        with self.assertRaises(ValueError):
            route(policy, FEATURES)

    def test_sklearn_tree_conversion_matches_sklearn(self):
        from sklearn.tree import DecisionTreeClassifier

        rng = np.random.default_rng(0)
        x = pd.DataFrame(rng.normal(size=(200, 5)) * 50 + 100, columns=list(FEATURES))
        y = (x["contrast"] < 90).astype(int)
        model = DecisionTreeClassifier(max_depth=2, random_state=0).fit(x, y)
        policy = json.loads(json.dumps(tree_from_sklearn(model, list(FEATURES))))
        ours = predict_expensive(policy, x)
        self.assertTrue(np.array_equal(ours, model.predict(x) == 1))


class SummarizeRouteTest(unittest.TestCase):
    def test_oracle_choice_and_cascade_latency(self):
        t = table([7, 3, 5], [6, 7, 5], cheap_valid=[True, False, True])
        oracle = (t.vlm_correct_fields > t.ocr_correct_fields).to_numpy()
        s = summarize_route(t, oracle, cheap="ocr", costly="vlm")
        self.assertEqual(s["correct_fields"], 7 + 7 + 5)
        self.assertEqual(s["expensive_routed"], 1)
        self.assertEqual(s["oracle_agreement"], 1.0)
        cascade = summarize_route(t, predict_expensive({"kind": "cascade", "escalate_when": "cheap_output_invalid"}, t),
                                  cheap="ocr", costly="vlm", cascade=True)
        self.assertEqual(cascade["cheap_runs"], 3)
        self.assertAlmostEqual(cascade["mean_latency_ms"], (100 + 1100 + 100) / 3)


if __name__ == "__main__":
    unittest.main()
