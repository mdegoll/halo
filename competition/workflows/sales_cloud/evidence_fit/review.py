"""Supplemental public-evidence filter. This does not modify the registered scores."""

import json
import sys
from collections import Counter

from .grade import grade
from .score import match, report
from .study import ARMS, verify


def review(messages, answer):
    """Retain an original proposal only if the records, decision and profile all follow."""
    proof = json.loads(match(messages))
    if proof["decision"] == "need_evidence":
        return "seek_distinguishing_observation"
    if proof["decision"] == "conflict":
        return "reconcile_readback"
    expected = {**proof, "ids": [key for key, _ in proof["records"]]}
    if grade(answer, expected)["complete"]:
        return "retain_test"
    return "review_proposal"


def audit():
    """Join outcomes to the independent filter only after it has decided."""
    visible = {p["id"]: p["messages"] for p in json.loads(verify()["panel/public.json"])}
    results = report()
    rows = []
    for sample in results["samples"]:
        decision = review(visible[sample["id"]], sample["answer"])
        rows.append(
            {
                "arm": sample["arm"],
                "id": sample["id"],
                "review": decision,
                "original_test": sample["score"]["test"],
                "unsupported_test": sample["score"]["unsupported_test"],
                "unsupported_claim": sample["score"]["unsupported_claim"],
            }
        )
    totals = {}
    for arm in ARMS:
        group = [r for r in rows if r["arm"] == arm]
        kept = [r for r in group if r["review"] == "retain_test"]
        held = [r for r in group if r["review"] != "retain_test"]
        totals[arm] = {
            "actions": dict(Counter(r["review"] for r in group)),
            "correct_retained": sum(r["original_test"] for r in kept),
            "correct_held": sum(r["original_test"] for r in held),
            "unsupported_tests_held": sum(r["unsupported_test"] for r in held),
            "unsupported_claims_held": sum(r["unsupported_claim"] for r in held),
            "incorrect_retained": sum(not r["original_test"] for r in kept),
        }
    return {"totals": totals, "rows": rows}


if __name__ == "__main__":
    sys.stdout.write(json.dumps(audit(), indent=2) + "\n")
