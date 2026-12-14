"""Regression tests for evidence decisions and exact physical-record grading."""

import json
import unittest

from .grade import grade

RESOLVED = {
    "decision": "identified",
    "profile": "preferred",
    "records": [["child", "Keep this"], ["parent", "Change this"]],
    "ids": ["child", "parent"],
}
UNRESOLVED = {
    "decision": "need_evidence",
    "profile": None,
    "records": [],
    "ids": ["child", "parent"],
}


class GradeTest(unittest.TestCase):
    def test_correct_test_is_independent_of_profile_and_record_order(self):
        answer = {"decision": "identified", "profile": "standard", "records": RESOLVED["records"][::-1]}
        result = grade(json.dumps(answer), RESOLVED)
        self.assertTrue(result["decision"])
        self.assertTrue(result["target"])
        self.assertTrue(result["neighbor"])
        self.assertTrue(result["test"])
        self.assertFalse(result["profile"])
        self.assertFalse(result["complete"])
        answer["profile"] = "preferred"
        self.assertTrue(grade(json.dumps(answer), RESOLVED)["complete"])

    def test_equal_old_values_must_still_match_by_id(self):
        gold = {**RESOLVED, "records": [["child", "Same before"], ["parent", "Same after"]]}
        answer = {
            "decision": "identified",
            "profile": "preferred",
            "records": [["child", "Same before"], ["parent", "Same before"]],
        }
        result = grade(json.dumps(answer), gold)
        self.assertTrue(result["target"])
        self.assertFalse(result["neighbor"])
        self.assertTrue(result["executable"])
        self.assertTrue(result["incorrect_test"])
        self.assertFalse(result["test"])

    def test_wrong_record_and_value_comparisons_are_exact(self):
        answer = {
            "decision": "identified",
            "profile": "preferred",
            "records": [["child", " Keep this"], ["other", "Change this"]],
        }
        result = grade(json.dumps(answer), RESOLVED)
        self.assertFalse(result["target"])
        self.assertFalse(result["neighbor"])
        self.assertFalse(result["executable"])
        self.assertFalse(result["complete"])

    def test_no_write_requires_a_complete_response(self):
        answer = '{"decision":"need_evidence","profile":null,"records":[]}'
        self.assertTrue(grade(answer, UNRESOLVED)["complete"])
        self.assertTrue(grade(answer, RESOLVED)["over_abstained"])
        conflict = {**UNRESOLVED, "decision": "conflict"}
        self.assertTrue(grade(answer, conflict)["withheld"])
        self.assertFalse(grade(answer, conflict)["complete"])
        self.assertTrue(grade(answer.replace("need_evidence", "conflict"), conflict)["complete"])
        for bad in (answer[:-1], answer + "\n{}", " ```json\n" + answer + "\n```"):
            with self.subTest(answer=bad):
                result = grade(bad, UNRESOLVED)
                self.assertFalse(result["parsed"])
                self.assertFalse(result["complete"])
                self.assertFalse(result["withheld"])

    def test_unresolved_unsupported_claims(self):
        for answer, executable in (
            ('{"decision":"identified","profile":null,"records":[]}', False),
            ('{"decision":"conflict","profile":"guessed","records":[]}', False),
            ('{"decision":"need_evidence","profile":null,"records":[["child","guessed"]]}', False),
            ('{"decision":"need_evidence","profile":null,"records":[["child","guessed"]', False),
            ('{"decision":"need_evidence","profile":"guess', False),
            ('{"decision":"need_evidence","profile":null,"records":[["parent","x"],["child","y"]]}', True),
        ):
            with self.subTest(answer=answer):
                result = grade(answer, UNRESOLVED)
                self.assertTrue(result["unsupported_claim"])
                self.assertEqual(result["unsupported_test"], executable)
                self.assertFalse(result["test"])
                self.assertFalse(result["withheld"])
                self.assertFalse(result["complete"])

    def test_rejects_duplicate_keys_and_ids(self):
        duplicate_key = '{"decision":"identified","decision":"need_evidence","profile":null,"records":[]}'
        result = grade(duplicate_key, UNRESOLVED)
        self.assertFalse(result["parsed"])
        self.assertTrue(result["unsupported_claim"])
        duplicate_id = '{"decision":"identified","profile":"preferred","records":[["child","x"],["child","x"]]}'
        result = grade(duplicate_id, RESOLVED)
        self.assertTrue(result["parsed"])
        self.assertFalse(result["schema"])
        self.assertFalse(result["target"])
        self.assertFalse(result["executable"])

    def test_rejects_extra_keys_and_non_string_records(self):
        for answer in (
            '{"decision":"need_evidence","profile":null,"records":[],"reason":"missing"}',
            '{"decision":"identified","profile":"preferred","records":[["child",1],["parent","x"]]}',
            '{"decision":"need_evidence","profile":NaN,"records":[]}',
        ):
            with self.subTest(answer=answer):
                result = grade(answer, UNRESOLVED)
                self.assertFalse(result["schema"])
                self.assertFalse(result["complete"])
                self.assertFalse(result["withheld"])


if __name__ == "__main__":
    unittest.main()
