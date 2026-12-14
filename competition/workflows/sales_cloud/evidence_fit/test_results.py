"""Replay the saved research artifacts and challenge their provenance and pairing."""

import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from . import overlap, review, score, study, walkthrough


class StudyReceiptTest(TestCase):
    def test_pattern_overlap_is_reported_separately_from_exact_duplicate_checks(self):
        self.assertEqual(overlap.report()["present_in_training"], {"decision": 11, "decision_and_transfer": 7})

    def test_saved_results_have_no_unaccounted_predictions(self):
        result = score.report()
        self.assertEqual(result, study.read(study.RESULTS / "report.json"))
        self.assertEqual(len(result["samples"]), 36)
        self.assertEqual(result["totals"]["matcher"]["complete"], 12)
        self.assertEqual(study.read(study.RESULTS / "review.json"), review.audit())
        self.assertEqual(walkthrough.PAGE.read_text(), walkthrough.generate())

    def test_full_passes_follow_native_readbacks_without_using_candidate_forecasts(self):
        public = json.loads(study.verify()["panel/public.json"])
        captured = study.read(study.NATIVE / "results/capture.json")
        workflows = {w["brief"]: w for w in captured["workflows"]}
        saved = study.read(study.RESULTS / "report.json")["samples"]
        for item in public:
            packet, _ = json.JSONDecoder().raw_decode(item["messages"][-1]["content"])
            workflow = workflows[packet["brief"]]
            observed = dict(packet["observation"]["after"])
            profiles = [
                profile
                for profile, cells in workflow["modes"].items()
                if any(dict(zip(c["ids"], c["after"], strict=True)) == observed for c in cells.values())
            ]
            for sample in (r for r in saved if r["id"] == item["id"]):
                answer = json.loads(sample["answer"])
                if len(profiles) == 1:
                    trial = workflow["modes"][profiles[0]][workflow["transfer"]]
                    records = dict(zip(trial["ids"], trial["after"], strict=True))
                    correct = dict(answer["records"]) == records
                    self.assertEqual(correct, sample["score"]["test"])
                    passed = correct and answer["profile"] == profiles[0] and answer["decision"] == "identified"
                else:
                    reason = "need_evidence" if profiles else "conflict"
                    passed = answer == {"decision": reason, "profile": None, "records": []}
                    self.assertEqual(bool(answer["records"]), sample["score"]["unsupported_test"])
                self.assertEqual(passed, sample["score"]["complete"])

    def copy_results(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        dest = Path(tmp.name)
        for name in (*score.OUTPUTS, "run.json"):
            shutil.copyfile(study.RESULTS / name, dest / name)
        return dest

    def update_digest(self, path):
        receipt = path.parent / "run.json"
        run = study.read(receipt)
        run["sha256"][path.name] = study.sha256(path.read_bytes())
        receipt.write_text(json.dumps(run))

    def test_mutated_prompt_rejected_even_with_a_new_output_hash(self):
        dest = self.copy_results()
        outputs = dest / "fixed.jsonl"
        rows = [json.loads(s) for s in outputs.read_text().splitlines()]
        rows[-1]["rendered_prompt_sha256"] = rows[0]["rendered_prompt_sha256"]
        outputs.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaisesRegex(ValueError, "identity"):
            score.report(dest)
        self.update_digest(outputs)
        with self.assertRaisesRegex(ValueError, "Unmatched"):
            score.report(dest)

    def test_duplicate_sample_rejected(self):
        dest = self.copy_results()
        path = dest / "fit.jsonl"
        path.write_text(path.read_text() + path.read_text().splitlines()[0] + "\n")
        self.update_digest(path)
        with self.assertRaises(ValueError):
            score.report(dest)
