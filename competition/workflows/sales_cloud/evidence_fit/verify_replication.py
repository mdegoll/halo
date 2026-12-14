"""Replay the three-seed comparison offline, including losses on matched transactions."""

import json
import sys

from . import reproduce, score, study
from .dialog import compact

DIRECTORY = study.HERE / "replication"
ARMS = ("base", "fit")


def replay(path=DIRECTORY):
    report = study.read(path / "report.json")
    hardware = study.read(path / "hardware.json")
    hashes = {n: study.sha256((path / n).read_bytes()) for n in ("hardware.json", "base.jsonl", "fit.jsonl")}
    if hashes != report["sha256"] or "H200" not in hardware["gpu"]:
        raise ValueError("Hardware or raw generation hash mismatch")
    adapters = score.check_run(study.RESULTS)
    if (
        report["model"] != reproduce.MODEL
        or report["revision"] != reproduce.REVISION
        or report["fit_sha256"] != adapters["fit"]
        or report["seeds"] != list(reproduce.SEEDS)
        or report["limit"] != 160
        or report["turns"] != 72
    ):
        raise ValueError("Comparison differs from the replication plan")
    cases = study.cases()
    prompts = {
        row["id"]: row["rendered_prompt_sha256"]
        for row in map(json.loads, (study.RESULTS / "base.jsonl").read_text().splitlines())
    }
    samples = []
    for arm in ARMS:
        draws = map(json.loads, (path / f"{arm}.jsonl").read_text().splitlines())
        plan = ((seed, case) for seed in reproduce.SEEDS for case in cases)
        for (seed, case), row in zip(plan, draws, strict=True):
            expected = {
                "arm": arm,
                "model": report["model"],
                "revision": report["revision"],
                "adapter": adapters[arm],
                "id": case["id"],
                "seed": seed,
                "limit": 160,
                "prompt_sha256": study.sha256(compact(case["messages"]).encode()),
                "rendered_prompt_sha256": prompts[case["id"]],
                "gpu": hardware["gpu"],
                "status": "ok" if row["native_status"] == "public" else row["native_status"],
            }
            if (
                any(row[k] != v for k, v in expected.items())
                or row["native_status"] not in ("public", "no_public_text", "token_limit")
                or not 0 < row["generated_tokens"] <= 160
                or (row["status"] == "ok") != bool(row["answer"].strip())
            ):
                raise ValueError("Generation violates the paired protocol")
            samples.append({**score.sample(case, arm, row["answer"], row["status"]), "seed": seed})

    def counts(seed=None):
        return {
            arm: score.totals([s for s in samples if s["arm"] == arm and seed in (None, s["seed"])]) for arm in ARMS
        }

    by_seed = {str(s): counts(s) for s in reproduce.SEEDS}
    if report["samples"] != samples or report["totals"] != counts() or report["by_seed"] != by_seed:
        raise ValueError("Recomputed scores differ from the archived report")
    pairs = {}
    for s in samples:
        if s["expected"] == "identified":
            pairs.setdefault((s["id"], s["seed"]), {})[s["arm"]] = s["score"]["test"]
    changes = {"gained": [], "lost": [], "retained": [], "missed_by_both": []}
    for (key, seed), pair in pairs.items():
        if pair["base"]:
            category = "retained" if pair["fit"] else "lost"
        else:
            category = "gained" if pair["fit"] else "missed_by_both"
        changes[category].append({"id": key, "seed": seed})
    return {"totals": counts(), "by_seed": by_seed, "paired_tests": changes}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(replay(), indent=2) + "\n")
