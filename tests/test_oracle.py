import unittest

import numpy as np
import pandas as pd

from kyc_router.oracle import identity_bootstrap, oracle_route, outcome_category, preference, summarize_strategy
from kyc_router.schema import REQUIRED_FIELDS


def paired(ocr_hits, donut_hits, ocr_ms=300.0, donut_ms=500.0):
    """Build rows from per-observation lists of correct-field booleans."""
    rows = []
    for i, (o, d) in enumerate(zip(ocr_hits, donut_hits)):
        row = {"identity_key": f"id/{i // 2}", "reference_characters": 10}
        for name, hits, ms in (("ocr", o, ocr_ms), ("donut", d, donut_ms)):
            for field, hit in zip(REQUIRED_FIELDS, hits):
                row[f"{name}_em_{field}"] = hit
            row[f"{name}_correct_fields"] = sum(hits)
            row[f"{name}_document_em"] = all(hits)
            row[f"{name}_edit_distance"] = 7 - sum(hits)
            row[f"{name}_end_to_end_latency_ms"] = ms
        rows.append(row)
    return pd.DataFrame(rows)


ALL, NONE = [True] * 7, [False] * 7
SIX = [True] * 6 + [False]


class OracleTests(unittest.TestCase):
    def test_ties_go_to_ocr(self):
        self.assertEqual(oracle_route(7, 7), "ocr")
        self.assertEqual(oracle_route(0, 0), "ocr")
        self.assertEqual(oracle_route(5, 6), "donut")
        self.assertEqual(oracle_route(6, 5), "ocr")

    def test_preference_and_outcome_labels(self):
        self.assertEqual(preference(3, 3), "tie")
        self.assertEqual(preference(2, 3), "donut_better")
        self.assertEqual(outcome_category(True, False), "ocr_only")
        self.assertEqual(outcome_category(False, False), "both_wrong")

    def test_fixed_and_oracle_strategies(self):
        table = paired([ALL, SIX, NONE, SIX], [SIX, ALL, NONE, SIX])
        ocr = summarize_strategy(table, [False] * 4)
        donut = summarize_strategy(table, [True] * 4)
        oracle = summarize_strategy(table, table.donut_correct_fields > table.ocr_correct_fields)
        self.assertEqual((ocr["correct_fields"], donut["correct_fields"], oracle["correct_fields"]), (19, 19, 20))
        self.assertEqual(oracle["donut_routed"], 1)
        self.assertEqual(oracle["oracle_agreement"], 1.0)
        self.assertEqual(ocr["oracle_agreement"], 0.75)
        self.assertEqual(oracle["document_matches"], 2)
        self.assertEqual(oracle["zero_correct"], 1)
        self.assertAlmostEqual(oracle["mean_latency_ms"], (300 * 3 + 500) / 4)
        self.assertAlmostEqual(oracle["macro_field_em"], 20 / 28)
        self.assertAlmostEqual(oracle["cer"], 8 / 40)

    def test_macro_is_mean_of_field_accuracies(self):
        table = paired([SIX, SIX], [ALL, ALL])
        result = summarize_strategy(table, [False, False])
        self.assertEqual(result["em_sex"], 0.0)
        self.assertAlmostEqual(result["macro_field_em"], np.mean([1] * 6 + [0]))

    def test_rejects_wrong_choice_length(self):
        with self.assertRaises(ValueError):
            summarize_strategy(paired([ALL], [ALL]), [True, False])

    def test_identity_bootstrap_resamples_whole_groups(self):
        table = pd.DataFrame({"identity_key": ["a", "a", "b", "b"], "x": [1.0, 1.0, 0.0, 0.0]})
        low, high = identity_bootstrap(table, lambda t: t.x.mean(), replicates=500)
        self.assertEqual((low, high), (0.0, 1.0))
        # Every replicate holds whole identities, so the mean is always 0, 0.5, or 1.
        same = identity_bootstrap(table, lambda t: t.x.mean(), replicates=500)
        self.assertEqual((low, high), same)


if __name__ == "__main__":
    unittest.main()
