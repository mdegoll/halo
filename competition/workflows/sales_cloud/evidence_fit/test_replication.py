"""Detect unpaired cases, edited headlines and unexpected generations in the release artifacts."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import study, verify_replication


class ReplicationTest(TestCase):
    def copy_run(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return shutil.copytree(verify_replication.DIRECTORY, Path(temp.name) / "replication")

    def test_all_paired_tests_are_accounted_for(self):
        result = verify_replication.replay()
        self.assertEqual(sum(map(len, result["paired_tests"].values())), 12)

    def test_reporting_a_different_total_fails(self):
        path = self.copy_run()
        report = study.read(path / "report.json")
        report["totals"]["fit"]["complete"] += 1
        (path / "report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "scores"):
            verify_replication.replay(path)

    def test_switching_the_seed_fails_even_with_new_hash(self):
        path = self.copy_run()
        data = path / "fit.jsonl"
        rows = data.read_text().splitlines()
        rows[0] = json.dumps({**json.loads(rows[0]), "seed": 43})
        data.write_text("\n".join(rows) + "\n")
        report = study.read(path / "report.json")
        report["sha256"]["fit.jsonl"] = study.sha256(data.read_bytes())
        (path / "report.json").write_text(json.dumps(report))
        with self.assertRaisesRegex(ValueError, "paired protocol"):
            verify_replication.replay(path)
