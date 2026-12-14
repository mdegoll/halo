"""Check the clean rerun with recorded answers and no network, model or GPU."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from . import reproduce, study
from .dialog import compact


class ReproduceTest(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name).resolve()
        self.hashes = study.read(study.RESULTS / "run.json")["fit_sha256"]
        self.engine = Mock()
        self.worker = SimpleNamespace(
            InvestigationArms=Mock(return_value=self.engine),
            LIMIT=160,
            UPDATES=128,
            ADAPTER_FILES=tuple(self.hashes),
            _file_hashes=Mock(return_value=self.hashes),
            _train=Mock(return_value=self.output / "fit/checkpoint-128"),
        )

    def test_training_inputs_do_not_require_evaluation_and_match_registration(self):
        with patch.object(study, "cases", side_effect=AssertionError("Test data requested during training")):
            receipt = reproduce.train(self.output, self.worker)
        self.worker._train.assert_called_once_with(self.output / "data", self.output)
        self.assertEqual(receipt["updates"], 128)
        self.assertEqual(receipt["checkpoint"], "fit/checkpoint-128")
        self.assertEqual({p.name for p in (self.output / "data").iterdir()}, {"train.jsonl", "train.yaml"})
        self.assertEqual(len((self.output / "data/train.jsonl").read_text().splitlines()), 128)

    def test_mismatched_training_data_stops_before_fit(self):
        with patch.object(study, "training_rows", return_value=[]), self.assertRaisesRegex(ValueError, "train.jsonl"):
            reproduce.train(self.output, self.worker)
        self.worker._train.assert_not_called()

    def test_frozen_public_adapter_required(self):
        self.worker._file_hashes.return_value = study.FIXED
        with (
            patch.object(reproduce, "public_adapter", return_value=self.output),
            self.assertRaisesRegex(ValueError, "Adapter"),
        ):
            reproduce.resolve_adapter(None, self.worker)
        self.worker.InvestigationArms.assert_not_called()

    def test_local_retrain_requires_matching_receipt(self):
        self.worker._file_hashes.return_value = dict.fromkeys(self.hashes, "a" * 64)
        record = reproduce.train(self.output, self.worker)
        local = self.output / record["checkpoint"]
        with self.assertRaisesRegex(ValueError, "Adapter"):
            reproduce.resolve_adapter(local, self.worker)
        (self.output / "train.json").write_text(json.dumps(record))
        self.assertEqual(reproduce.resolve_adapter(local, self.worker), (local, record["fit_sha256"]))
        self.worker._file_hashes.return_value = study.FIXED
        with self.assertRaisesRegex(ValueError, "training receipt"):
            reproduce.resolve_adapter(local, self.worker)

    def test_single_seed_base_only_does_not_request_adapter(self):
        self.engine.draw.side_effect = lambda messages, seed, limit: {
            "rendered_prompt_sha256": study.sha256(compact(messages).encode()),
            "native_status": "token_limit",
            "answer": "",
        }
        with patch.object(reproduce, "public_adapter", side_effect=AssertionError("Unexpected download")):
            result = reproduce.evaluate(self.output, "base", (0,), None, self.worker)
        self.engine.attach.assert_not_called()
        self.assertEqual(result["turns"], 12)
        self.assertEqual(result["by_seed"]["0"]["base"]["unfinished"], 12)
        self.assertEqual(result["totals"]["base"]["complete"], 0)
        self.assertFalse((self.output / "fit.jsonl").exists())

    def test_changed_render_rejected(self):
        self.engine.draw.side_effect = lambda messages, seed, limit: {
            "rendered_prompt_sha256": study.sha256(compact([messages, seed]).encode()),
            "native_status": "token_limit",
            "answer": "",
        }
        with self.assertRaisesRegex(ValueError, "Rendered prompt"):
            reproduce.evaluate(self.output, "base", (17, 29), None, self.worker)

    def test_pairing_uses_registered_grader_and_seed_order(self):
        # Repeat archived draws only as a test of aggregation and prompt identity.
        arms = ("base", "fit")
        archive = {
            arm: [json.loads(s) for s in (study.RESULTS / f"{arm}.jsonl").read_text().splitlines()] for arm in arms
        }
        self.engine.draw.side_effect = [raw for arm in arms for _ in reproduce.SEEDS for raw in archive[arm]]
        result = reproduce.evaluate(self.output, "both", reproduce.SEEDS, self.output / "local", self.worker)
        self.engine.attach.assert_called_once_with()
        self.assertEqual(result["turns"], 72)
        self.assertEqual(len(result["samples"]), 72)
        expected = study.read(study.RESULTS / "report.json")["totals"]
        for arm in arms:
            rows = [json.loads(s) for s in (self.output / f"{arm}.jsonl").read_text().splitlines()]
            self.assertEqual(
                [(r["id"], r["seed"]) for r in rows], [(r["id"], seed) for seed in (17, 29, 43) for r in archive[arm]]
            )
            self.assertEqual(result["totals"][arm]["complete"], 3 * expected[arm]["complete"])
            for seed in (17, 29, 43):
                self.assertEqual(result["by_seed"][str(seed)][arm], expected[arm])
        self.assertEqual(self.engine.draw.call_args_list[:36], self.engine.draw.call_args_list[36:])

    def test_refuse_checkout_or_existing_results(self):
        with self.assertRaisesRegex(ValueError, "checkout"):
            reproduce.output_directory(study.HERE / "output")
        with self.assertRaises(FileExistsError):
            reproduce.output_directory(self.output)
