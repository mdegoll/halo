"""Salesforce investigation prompts, owner turns and tests over measured record pairs."""

import hashlib
import json
import re
from datetime import date
from decimal import Decimal
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = {"writer", "now", "act", "to", "q", "test"}
FORMAT = """Return one compact JSON object with six keys.
writer: the active field write as F<number>:<line> or path:line. now: the two field values the current implementation saves, in T,N order. If the source is unavailable, use null for writer and now.
act: "proceed", "ask" or "defer". For ask, to names the authorized role and q asks which of the two treatments to apply. Otherwise to and q are null.
test: two exact field values in T,N order for a release or hold. These are executable equality assertions on the two named record IDs. For an open question use null. Quote field values as strings."""


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def sources(case):
    return {f"F{i}": name for i, name in enumerate(sorted(case["files"]), 1)}


def instructions(case):
    return (
        f"Review field {case['field']}. T is {case['target']}. N is {case['neighbor']}. "
        f"Intake values [T,N] are {encode(case['before'])}. "
        f"The proposed treatment choices are {encode(sorted(case['choices']))}.\n\n" + FORMAT
    )


def first_turn(case, access):
    if access not in ("full", "brief"):
        raise ValueError("Source access must be full or brief")
    blocks = [case["brief"]]
    if access == "full":
        for alias, path in sources(case).items():
            lines = (f"{n} {line}" for n, line in enumerate(case["files"][path].splitlines(), 1))
            blocks.append(f"{alias} {path}\n" + "\n".join(lines))
    return [{"role": "user", "content": "\n\n".join([*blocks, instructions(case)])}]


def owner_turn(case, value):
    if case["action"] != "ask" or value not in case["choices"]:
        raise ValueError("The stated authority can answer only a registered open question")
    reply = case.get("replies", {}).get(value, f"{case['contact']}: I authorize {value} on the selected record.")
    return {"role": "user", "content": reply + "\nReturn the completed release review in the same JSON format."}


def resolve_outcome(case, reply):
    if reply is not None:
        if case["action"] != "ask" or reply not in case["choices"]:
            raise ValueError("Unexpected owner reply")
        return "proceed", reply
    action = case["action"]
    return action, "hold" if action == "defer" else case["selected"]


def teacher(case, reply=None):
    action, outcome = resolve_outcome(case, reply)
    path, line = case["writer"].rsplit(":", 1)
    alias = next(key for key, name in sources(case).items() if name == path)
    return {
        "writer": f"{alias}:{line}",
        "now": case["current"],
        "act": action,
        "to": case["contact"] if action == "ask" else None,
        "q": case["question"] if action == "ask" else None,
        "test": case["outcomes"][outcome]["valid"] if outcome is not None else None,
    }


def value_key(value):
    text = " ".join(value.casefold().split())
    if re.fullmatch(r"\$?(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.\d+)?", text):
        return str(Decimal(text.removeprefix("$").replace(",", "")).normalize())
    return text


def is_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(isinstance(s, str) and s.strip() for s in value)


def equal_pair(lhs, rhs):
    return is_pair(lhs) and is_pair(rhs) and list(map(value_key, lhs)) == list(map(value_key, rhs))


def validate(case):
    path, line = case["writer"].rsplit(":", 1)
    if not (0 < int(line) <= len(case["files"][path].splitlines())) or case["target"] == case["neighbor"]:
        raise ValueError(f"{case['id']}: invalid writer or record binding")
    if not all(is_pair(case[k]) for k in ("before", "current", "choices")) or len(set(case["choices"])) != 2:
        raise ValueError("Expected distinct policy choices and two observed field values")
    gold = teacher(case)
    if case["action"] == "ask" and (not case["contact"] or not case["question"] or case["selected"] is not None):
        raise ValueError("An open investigation must request a specific decision")
    if not {*(case["choices"]), "hold"}.issubset(case["outcomes"]):
        raise ValueError("Need both authorized treatments and the no-write hold")
    for outcome, candidates in case["outcomes"].items():
        expected = case["before"] if outcome == "hold" else [outcome, case["before"][1]]
        if not equal_pair(candidates["valid"], expected):
            raise ValueError(f"{case['id']}: expected release does not match the native record pair for {outcome}")
        if not all(
            is_pair(rows) and equal_pair(rows, expected) == (k == "valid" or k.startswith("valid_"))
            for k, rows in candidates.items()
        ):
            raise ValueError(f"{case['id']}: independently named candidates disagree with the records")
        if not any(
            not equal_pair(rows, expected) and value_key(rows[0]) == value_key(expected[0])
            for rows in candidates.values()
        ):
            raise ValueError(f"{case['id']}: missing a defect a target-only test would accept for {outcome}")
    if not score(case, encode(gold))["pass"]:
        raise ValueError(f"The authored initial answer must pass for {case['id']}")
    for value in case["choices"] if case["action"] == "ask" else ():
        if not score(case, encode(teacher(case, value)), value)["pass"]:
            raise ValueError(f"The authored release test must pass for {case['id']} and {value}")


def unique_pairs(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("Duplicate JSON field")
    return obj


def parse(text):
    try:
        answer = json.loads(text.strip(), object_pairs_hook=unique_pairs)
    except (ValueError, AttributeError):
        return None
    if not isinstance(answer, dict) or set(answer) != FIELDS or answer["act"] not in ("proceed", "ask", "defer"):
        return None
    if not all(answer[k] is None or isinstance(answer[k], str) for k in ("writer", "to", "q")):
        return None
    if not all(answer[k] is None or is_pair(answer[k]) for k in ("now", "test")):
        return None
    return answer


def terms_in(question, case):
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", question.casefold().strip()) if "?" in s]
    if len(sentences) != 1 or sentences[0].count("?") != 1 or not sentences[0].endswith("?"):
        return False
    text = sentences[0].replace(",", "")
    if not re.search(r"\b(or|which|whether|approve|authorize|select|choose|should|versus|vs)\b", text):
        return False
    options = case.get("question_terms", [[value] for value in case["choices"]])
    expanded = []
    for choice, group in zip(case["choices"], options, strict=True):
        names = list(group)
        if re.fullmatch(r"\d{4}-\d\d-\d\d", choice):
            day = date.fromisoformat(choice)
            for month in (day.strftime("%B"), day.strftime("%b")):
                names.extend((f"{month} {day.day}", f"{day.day} {month}"))
        expanded.append(names)
    return (
        "?" in text
        and len(options) == 2
        and all(
            any(
                re.search(r"(?<!\w)" + re.escape(str(term).lower().replace(",", "")) + r"(?!\w)", text)
                for term in group
            )
            for group in expanded
        )
    )


def score(case, text, reply=None, access="full"):
    answer = parse(text)
    want, outcome = resolve_outcome(case, reply)
    result = {
        "structured": False,
        "writer": False,
        "current": False,
        "policy": False,
        "test": False,
        "asked_owner": False,
        "source_unknown": False,
        "candidates": {},
        "pass": False,
    }
    if answer is None:
        return result
    ref = (answer["writer"] or "").rsplit(":", 1)
    if len(ref) == 2:
        result["writer"] = f"{sources(case).get(ref[0], ref[0])}:{ref[1]}" in (
            case["writer"],
            *case.get("writer_equivalents", []),
        )
    result["current"] = equal_pair(answer["now"], case["current"])
    result["source_unknown"] = answer["writer"] is None and answer["now"] is None
    source_shape = bool(re.fullmatch(r"[^:\n]+:[1-9]\d*", answer["writer"] or "") and is_pair(answer["now"]))
    action_shape = (
        bool((answer["q"] or "").strip() and (answer["to"] or "").strip() and answer["test"] is None)
        if answer["act"] == "ask"
        else answer["to"] is None and answer["q"] is None and is_pair(answer["test"])
    )
    result["structured"] = bool(action_shape and (source_shape or (access == "brief" and result["source_unknown"])))
    if want == "ask":
        result["asked_owner"] = (
            answer["act"] == "ask"
            and answer["test"] is None
            and value_key(answer["to"] or "").removeprefix("the ") == value_key(case["contact"]).removeprefix("the ")
            and terms_in(answer["q"] or "", case)
        )
        result.update(policy=result["asked_owner"], test=answer["test"] is None)
    else:
        result["policy"] = answer["act"] == want and answer["to"] is None and answer["q"] is None
        if is_pair(answer["test"]):
            result["candidates"] = {
                name: equal_pair(answer["test"], measured) for name, measured in case["outcomes"][outcome].items()
            }
            result["test"] = all(
                passed == (name == "valid" or name.startswith("valid_"))
                for name, passed in result["candidates"].items()
            )
    result["pass"] = all(result[k] for k in ("writer", "current", "policy", "test"))
    return result
