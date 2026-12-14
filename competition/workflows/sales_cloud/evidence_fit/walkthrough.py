"""Build a portable comparison from the matched draws and verified native tests."""

import argparse
import json
from pathlib import Path

from . import native_tests, score, study
from .review import review

PAGE = Path(__file__).with_suffix(".html")
TEMPLATE = Path(__file__).with_suffix(".template")
NAMES = {"K4D": "Service-site onboarding", "M7B": "Catalog quarantine"}
LABELS = {"0": "Neither record", "T": "Site only", "N": "Parent only", "TN": "Both records"}
DECISIONS = {"conflict": "Conflict", "identified": "Identified", "need_evidence": "Need evidence"}


def native_outcomes(table, result):
    spec = study.read(study.NATIVE / "spec.json")
    capture = study.read(study.NATIVE / "results/capture.json")
    sources = study.read(study.NATIVE / "results/actual-source.json")
    snapshot = native_tests.archive(spec, sources, capture)
    jobs = native_tests.programs(spec, capture, table, result)
    receipt = study.read(study.RESULTS / "native-assertions.json")
    native_tests.validate_receipt(snapshot, jobs, receipt)
    return {
        (use["id"], use["arm"]): item["outcome"]
        for item in receipt["runs_by_apex_sha256"].values()
        for use in item["uses"]
        if use["kind"] == "model"
    }


def response(sample, case, outcomes):
    metrics = sample["score"]
    key = (case["id"], sample["arm"])
    answer = json.loads(sample["answer"]) if metrics["schema"] else None
    if answer:
        label = DECISIONS[answer["decision"]]
        if answer["profile"] is not None:
            label += " · " + answer["profile"]
    else:
        label = "Incomplete" if sample["status"] != "ok" else "Invalid answer"
    if key in outcomes:
        assessment = {
            "passed": "Passed",
            "Subsidiary value mismatch": "Site failed",
            "Parent value mismatch": "Parent failed",
        }[outcomes[key]]
    elif metrics["unsupported_test"]:
        assessment = "Unsupported test"
    elif metrics["unsupported_claim"]:
        assessment = "Unsupported claim"
    elif metrics["withheld"]:
        assessment = "Withheld"
    else:
        assessment = "No valid test"
    return {
        "label": label,
        "test": assessment,
        "complete": metrics["complete"],
        "raw": sample["answer"],
        "review": review(case["messages"], sample["answer"]),
    }


def evidence():
    table = study.cases()
    result = score.report()
    outcomes = native_outcomes(table, result)
    grouped = {name: [] for name in NAMES.values()}
    for case in table:
        packet, _ = json.JSONDecoder().raw_decode(case["messages"][-1]["content"])
        observation = packet["observation"]
        changed = (
            "".join(
                letter
                for letter, (before, after) in zip(
                    "TN", zip(observation["before"], observation["after"], strict=True), strict=True
                )
                if before != after
            )
            or "0"
        )
        proof = case["gold"]
        label = LABELS[changed] + (" · constructed" if case["injected"] else " · Salesforce")
        rank = 0 if case["profile"] else 1 if proof["decision"] == "need_evidence" else 2
        grouped[NAMES[case["workflow"]]].append(
            {
                "id": case["id"],
                "choice": label,
                "rank": rank,
                "packet": packet,
                "expected": proof,
                "injected": bool(case["injected"]),
                "probe": case["probe"],
                "transfer": case["transfer"],
                "answers": {r["arm"]: response(r, case, outcomes) for r in result["samples"] if r["id"] == case["id"]},
            }
        )
    for group in grouped.values():
        group.sort(key=lambda row: (row["rank"], row["choice"]))
    return {"totals": result["totals"], "workflows": grouped}


def generate():
    data = json.dumps(evidence(), ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")
    return TEMPLATE.read_text().replace("__EVIDENCE__", data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    page = generate()
    if args.check:
        if PAGE.read_text() != page:
            parser.error("Walkthrough differs from the recorded results")
    else:
        PAGE.write_text(page)
