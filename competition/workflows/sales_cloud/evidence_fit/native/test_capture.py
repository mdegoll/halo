"""Verify outcome classification and selector restoration on capture failure."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, call

from competition.workflows.sales_cloud.evidence_fit.native.capture import ROOT, Capture, classify


class CaptureTests(unittest.TestCase):
    def test_classify_rejects_two_writes(self):
        before = ["site baseline", "group baseline"]
        for after, expected in (
            (before, "0"),
            (["effect", "group baseline"], "T"),
            (["site baseline", "effect"], "N"),
        ):
            with self.subTest(after=after):
                self.assertEqual(classify(before, after, "effect"), expected)
        with self.assertRaisesRegex(RuntimeError, "unexpected Account change"):
            classify(before, ["effect", "effect"], "effect")

    def test_failed_replay_restores_original_profile(self):
        workflow = json.loads((ROOT / "spec.json").read_bytes())["workflows"][0]
        original = workflow["profiles"][1]
        selector_id = "001000000000001AAA"
        with tempfile.TemporaryDirectory() as directory:
            capture = Capture(Path(directory))
            capture.selector = MagicMock(return_value=(selector_id, original))
            capture.select = MagicMock(return_value=(selector_id, original))
            capture.seed = MagicMock()
            capture.trials = MagicMock(return_value={})
            capture.replay = MagicMock(side_effect=RuntimeError("Apex failed"))
            with self.assertRaisesRegex(RuntimeError, "Apex failed"):
                capture.capture(workflow, {})
            self.assertEqual(
                capture.select.call_args_list,
                [
                    call(workflow, workflow["profiles"][0], existing=selector_id),
                    call(workflow, original, existing=selector_id),
                ],
            )
