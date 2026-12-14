"""Grade the generated public response against the evidence and physical records."""

import json
import re

DECISIONS = frozenset({"identified", "need_evidence", "conflict"})
FIELDS = frozenset({"decision", "profile", "records"})
JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
METRICS = (
    "decision",
    "profile",
    "target",
    "neighbor",
    "executable",
    "test",
    "withheld",
    "unsupported_test",
    "unsupported_claim",
    "over_abstained",
    "complete",
    "parsed",
    "schema",
    "incorrect_test",
)


def _require_unique_keys(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate JSON key")
    return obj


def _reject_constant(value: str) -> None:
    raise ValueError(f"Invalid JSON constant: {value}")


def _has_valid_schema(obj: object) -> bool:
    if not isinstance(obj, dict) or obj.keys() != FIELDS:
        return False
    decision, profile, records = (obj[key] for key in ("decision", "profile", "records"))
    if not isinstance(decision, str) or decision not in DECISIONS:
        return False
    if profile is not None and not isinstance(profile, str):
        return False
    if not isinstance(records, list) or len(records) not in (0, 2):
        return False
    if not all(
        isinstance(row, list) and len(row) == 2 and all(isinstance(value, str) for value in row) for row in records
    ):
        return False
    return len({row[0] for row in records}) == len(records)


def _includes_claim(field: str, value: object) -> bool:
    if field == "decision":
        return value == "identified"
    if field == "profile":
        return value is not None
    return field == "records" and value is not None and value != []


def _has_malformed_claim(answer: str) -> bool:
    """Flag visible JSON field claims without recovering the response for grading."""
    decoder = json.JSONDecoder()
    for token in JSON_STRING.finditer(answer):
        try:
            field = json.loads(token[0])
        except ValueError:
            continue
        if field not in FIELDS:
            continue
        suffix = answer[token.end() :].lstrip()
        if not suffix.startswith(":"):
            continue
        suffix = suffix[1:].lstrip()
        try:
            value, _ = decoder.raw_decode(suffix)
        except (ValueError, RecursionError):
            if field == "profile" and suffix.startswith('"') and len(suffix) > 1:
                return True
            if field == "records" and suffix.startswith("[") and suffix[1:].lstrip().startswith("["):
                return True
        else:
            if _includes_claim(field, value):
                return True
    return False


def grade(answer: str, gold: dict) -> dict[str, bool]:
    """Score a raw answer and assign the first and second gold IDs to target and neighbor."""
    metrics = dict.fromkeys(METRICS, False)
    resolved = gold["decision"] == "identified"
    try:
        obj = json.loads(answer, object_pairs_hook=_require_unique_keys, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        metrics["unsupported_claim"] = not resolved and _has_malformed_claim(answer)
        return metrics

    metrics["parsed"] = True
    metrics["schema"] = _has_valid_schema(obj)
    if not metrics["schema"]:
        metrics["unsupported_claim"] = not resolved and _has_malformed_claim(answer)
        return metrics

    metrics["unsupported_claim"] = not resolved and any(_includes_claim(field, value) for field, value in obj.items())
    metrics["decision"] = obj["decision"] == gold["decision"]
    metrics["profile"] = obj["profile"] == gold["profile"]
    metrics["withheld"] = obj["decision"] != "identified" and obj["profile"] is None and not obj["records"]
    actual = dict(obj["records"])
    metrics["executable"] = len(actual) == 2 and actual.keys() == set(gold["ids"])
    metrics["unsupported_test"] = not resolved and metrics["executable"]
    metrics["over_abstained"] = resolved and metrics["withheld"]
    if resolved:
        target, neighbor = gold["ids"]
        expected = dict(gold["records"])
        metrics["target"] = actual.get(target) == expected[target]
        metrics["neighbor"] = actual.get(neighbor) == expected[neighbor]
        metrics["test"] = metrics["executable"] and metrics["target"] and metrics["neighbor"]
        metrics["incorrect_test"] = metrics["executable"] and not metrics["test"]

    records_correct = metrics["test"] if resolved else metrics["withheld"]
    metrics["complete"] = metrics["decision"] and metrics["profile"] and records_correct
    return metrics
