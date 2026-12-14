"""Tests for native assertion generation and receipt verification without Salesforce."""

import io
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from competition.workflows.sales_cloud.evidence_fit import native_tests
from competition.workflows.sales_cloud.evidence_fit.grade import grade
from competition.workflows.sales_cloud.evidence_fit.native.capture import ALIAS, BITS, sha256


def account_id(number):
    return f"001{number:015d}"


def fixtures():
    spec = {"workflows": []}
    capture = {"org_id": "00D000000000000001", "alias": ALIAS, "mode": "native_committed", "workflows": []}
    sources = {}
    for name in ("EfWorkflowProfile", "First", "Second"):
        sources[name] = {"body": name, "sha256": sha256(name.encode()), "tooling_id": name}
    cases = []
    for index, name in enumerate(("First", "Second"), start=1):
        modes = {}
        selector_id = account_id(index)
        workflow = {
            "id": name,
            "apex_class": name,
            "apex_method": "route",
            "selector_account": name + "Selector",
            "profiles": ["A", "B"],
            "transfer": "101",
            "baseline": ["old child", "old parent"],
        }
        spec["workflows"].append(workflow)
        capture["workflows"].append(
            {
                "id": name,
                "selector_id": selector_id,
                "installed": "B",
                "installed_profile_restored": True,
                "installed_readback_reproduced": True,
                "restored_selector": {"id": selector_id, "description": "B"},
                "source_sha256": sources[name]["sha256"],
                "modes": modes,
            }
        )
        for profile, after in (("A", ["old child", "old parent"]), ("B", ["old child", "new parent"])):
            trials = {}
            for number, bits in enumerate(BITS):
                ids = [account_id(index * 100 + number * 2 + offset) for offset in range(2)]
                trials[bits] = {"ids": ids, "before": workflow["baseline"], "after": after}
            modes[profile] = trials
            trial = trials[workflow["transfer"]]
            cases.append(
                {
                    "id": f"{name}-{profile}",
                    "workflow": name,
                    "profile": profile,
                    "transfer": workflow["transfer"],
                    "gold": {
                        "decision": "identified",
                        "profile": profile,
                        "ids": trial["ids"],
                        "records": [list(pair) for pair in zip(trial["ids"], after, strict=True)],
                    },
                }
            )
    cases.append(
        {
            **cases[0],
            "id": "unresolved",
            "profile": None,
            "gold": {**cases[0]["gold"], "decision": "need_evidence", "profile": None, "records": []},
        }
    )
    return spec, sources, capture, cases


def model_sample(case, records, arm):
    answer = json.dumps({"decision": "identified", "profile": "rival claim", "records": records})
    return {"id": case["id"], "arm": arm, "answer": answer, "score": grade(answer, case["gold"])}


class ScratchStub:
    alias = ALIAS

    def __init__(self, snapshot):
        self.snapshot = deepcopy(snapshot)
        self.temporary = []

    def verify_scratch(self):
        return self.snapshot["org_id"]

    def read_sources(self):
        return self.snapshot["sources"]

    def selector(self, workflow):
        name = workflow["selector_account"].removesuffix("Selector")
        return tuple(self.snapshot["selectors"][name])

    def query(self, statement):
        if "Name LIKE" in statement:
            return self.temporary
        return list(self.snapshot["accounts"].values())


class NativeTests(unittest.TestCase):
    def setUp(self):
        self.spec, sources, self.capture, self.cases = fixtures()
        self.snapshot = native_tests.archive(self.spec, sources, self.capture)
        self.lab = ScratchStub(self.snapshot)

    def test_controls_and_wrong_model_values_are_executed_once_by_sha256(self):
        correct = self.cases[0]["gold"]["records"]
        child_id, parent_id = self.cases[0]["gold"]["ids"]
        injection = "x'); delete [SELECT Id FROM Account]; //\né"
        samples = [
            model_sample(self.cases[0], correct[::-1], "base"),
            model_sample(self.cases[0], correct, "fit"),
            model_sample(self.cases[0], [[child_id, injection], [parent_id, "old parent"]], "base"),
            model_sample(self.cases[-1], correct, "fit"),
        ]
        jobs = native_tests.programs(self.spec, self.capture, self.cases, {"samples": samples})
        self.assertEqual(len(jobs), 9)
        [wrong] = [entry for entry in jobs.values() if entry["expected"] == native_tests.SUBSIDIARY_MISMATCH]
        self.assertNotIn(injection, wrong["script"])
        self.assertNotIn("delete", wrong["script"])
        self.assertLess(wrong["script"].index("Database.rollback"), wrong["script"].index("System.assertEquals"))
        self.assertIn("expectedChild.equals(savedChild.Description)", wrong["script"])
        self.assertIn(f"original parent ID {parent_id}", wrong["script"])

        def simulate_run(lab, script):
            self.assertIs(lab, self.lab)
            return jobs[sha256(script.encode())]["expected"]

        with patch.object(native_tests, "run_apex", side_effect=simulate_run) as run:
            receipt = native_tests.confirm(self.lab, self.snapshot, jobs)
        self.assertEqual(run.call_count, 9)
        self.assertEqual(receipt["accounts_verified_before_and_after"], 32)
        self.assertEqual(receipt["selectors_verified_before_and_after"], 2)
        report = native_tests.validate_receipt(self.snapshot, jobs, receipt)
        self.assertEqual(
            report["by_response"],
            {
                "reference": {"attempted": 4, "passed": 4},
                "rival": {"attempted": 4, "passed": 0},
                "model/base": {"attempted": 2, "passed": 1},
                "model/fit": {"attempted": 1, "passed": 1},
            },
        )

        receipt["after_sha256"] = "bad"
        with self.assertRaisesRegex(ValueError, "native assertion evidence"):
            native_tests.validate_receipt(self.snapshot, jobs, receipt)

    def test_inspects_original_state_even_when_execution_raises(self):
        jobs = native_tests.programs(self.spec, self.capture, self.cases, {"samples": []})

        def leak_then_fail(lab, script):
            lab.temporary.append({"Id": account_id(9)})
            raise RuntimeError("mock Apex failure")

        with (
            patch.object(native_tests, "run_apex", side_effect=leak_then_fail),
            self.assertRaisesRegex(ValueError, "persisted outside the rollback"),
        ):
            native_tests.confirm(self.lab, self.snapshot, jobs)

    def test_rejects_unregistered_transfer_and_forged_scores(self):
        changed = deepcopy(self.cases)
        changed[0]["transfer"] = "100"
        with self.assertRaisesRegex(ValueError, "registered transfer"):
            native_tests.programs(self.spec, self.capture, changed, {"samples": []})
        sample = model_sample(self.cases[0], self.cases[0]["gold"]["records"], "base")
        sample["score"]["test"] = False
        with self.assertRaisesRegex(ValueError, "Recorded model score"):
            native_tests.programs(self.spec, self.capture, self.cases, {"samples": [sample]})

    def test_verify_cli_uses_saved_receipt_without_salesforce(self):
        jobs = native_tests.programs(self.spec, self.capture, self.cases, {"samples": []})
        with patch.object(
            native_tests, "run_apex", side_effect=lambda _, script: jobs[sha256(script.encode())]["expected"]
        ):
            receipt = native_tests.confirm(self.lab, self.snapshot, jobs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            files = {
                "spec.json": self.spec,
                "capture.json": self.capture,
                "actual-source.json": self.snapshot["sources"],
                "receipt.json": receipt,
            }
            study = SimpleNamespace(
                NATIVE=root,
                RESULTS=root,
                cases=lambda: self.cases,
                read=lambda path: files[path.name],
            )
            score = SimpleNamespace(report=lambda: {"samples": []})
            with (
                patch("sys.argv", ["native_tests", "verify", "--receipt", str(root / "receipt.json")]),
                patch("sys.stdout", new_callable=io.StringIO) as output,
                patch.object(native_tests, "run_apex") as run,
            ):
                native_tests.main(study, score)
            run.assert_not_called()
            self.assertEqual(json.loads(output.getvalue())["unique_scripts"], 8)


if __name__ == "__main__":
    unittest.main()
