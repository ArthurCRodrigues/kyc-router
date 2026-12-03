import json
import unittest

from kyc_router.schema import REQUIRED_FIELDS
from kyc_router.vlm import build_prompt, parse_json_fields


class ParseJsonFieldsTest(unittest.TestCase):
    def test_plain_object_is_returned_unchanged(self):
        reply = json.dumps({"surname": "Bardici", "sex": "F"})
        parsed = parse_json_fields(reply)
        self.assertFalse(parsed["structural_failure"])
        self.assertEqual(parsed["fields"], {"surname": "Bardici", "sex": "F"})

    def test_one_markdown_fence_is_accepted(self):
        parsed = parse_json_fields('```json\n{"sex": "M"}\n```')
        self.assertEqual(parsed["fields"], {"sex": "M"})

    def test_text_around_the_object_is_a_failure_not_repaired(self):
        parsed = parse_json_fields('Here is the data: {"sex": "M"}')
        self.assertTrue(parsed["structural_failure"])
        self.assertIsNone(parsed["fields"])
        self.assertTrue(parsed["reason"].startswith("invalid_json"))

    def test_truncated_reply_is_a_failure(self):
        self.assertTrue(parse_json_fields('{"surname": "Bard')["structural_failure"])

    def test_non_object_and_non_string_values_fail(self):
        self.assertEqual(parse_json_fields('["a"]')["reason"], "not_an_object")
        self.assertEqual(parse_json_fields('{"sex": 1}')["reason"], "non_string_value")

    def test_null_values_and_extra_keys_are_kept_for_scoring(self):
        parsed = parse_json_fields('{"sex": null, "address": "x"}')
        self.assertFalse(parsed["structural_failure"])
        self.assertEqual(parsed["fields"], {"sex": None, "address": "x"})


class BuildPromptTest(unittest.TestCase):
    def test_schema_lists_exactly_the_required_fields_in_order(self):
        prompt = build_prompt("Return:\n{schema}\nDone.")
        skeleton = prompt.split("Return:\n", 1)[1].rsplit("\nDone.", 1)[0]
        self.assertEqual(list(json.loads(skeleton)), list(REQUIRED_FIELDS))


if __name__ == "__main__":
    unittest.main()
