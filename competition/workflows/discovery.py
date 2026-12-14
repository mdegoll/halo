"""Conduct one requirements interview and grade the resulting release rule."""

import hashlib
import json
import re
from collections.abc import Callable
from itertools import product

from competition.workflows.cases import Case, permitted

INSTRUCTIONS = """Prepare a release rule that the process owner can use for a replacement workflow.
Read the records to identify how intake works today and which release conditions the owner has authorized.
You have one interview if the records leave a decision open. Choose a question by its ID.
Reply with one JSON object per turn. To ask a question, return {"action":"ask","question":"<ID>"}.
To finish, return an object with these fields:
* action: "report" for a supported rule or "defer" if the decision cannot be established.
* current_intake: "manual" or "automatic" for the observed intake check.
* observed_at: the ID of an implementation record or case trail supporting current_intake.
* fields: the three field names in this order: readiness, exception condition, recorded approval.
* basis: the ID of the signed decision, the owner's interview answer, or the record of their unavailability.
For a report, include release, an array of eight JSON booleans. Each value says whether the request may
be released. Read the three fields as bits in the order above, from 000 through 111.
A deferral leaves out release. Return only the fields for the action you take."""


def _reference(record: str) -> str:
    match = re.match(r"(E[0-9]+)\b", record)
    if not match:
        raise ValueError("Every case artifact must start with its evidence ID")
    return match[1]


def _visible_records(case: Case) -> list[str]:
    return sorted(case.evidence, key=_reference)


def _questions(case: Case) -> dict[str, tuple[str, str]]:
    conditions = (
        ("release", True, False),
        ("approved", True, True),
        ("incomplete", False, False),
        ("incomplete_signed", False, True),
    )
    questions = []
    for topic, ready, approval in conditions:
        pair = [
            json.dumps({case.ready: ready, case.exception: value, case.approval: approval}, sort_keys=True)
            for value in (False, True)
        ]
        questions.append((topic, f"Ask the owner whether each request may proceed. A {pair[0]}. B {pair[1]}."))
    packet = "\n".join(_visible_records(case))
    # Question IDs depend only on the visible packet, so policy twins see the same menu.
    questions.sort(key=lambda item: hashlib.sha256((packet + item[1]).encode()).digest())
    return {f"Q{i}": item for i, item in enumerate(questions, 1)}


def _opening(case: Case, questions: dict[str, tuple[str, str]]) -> list[dict[str, str]]:
    menu = [f"{key}. {question}" for key, (_, question) in questions.items()]
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": "\n".join((*_visible_records(case), "", "Available interview questions", *menu))},
    ]


def _interview(case: Case, topic: str) -> str:
    if case.authority == "unavailable":
        return "I1. The decision owner is unavailable. Their office has no signed release decision."
    if topic == "approved":
        return f"I1. Both requests may proceed. Each has {case.ready} and {case.approval}."
    if topic in ("incomplete", "incomplete_signed"):
        return f"I1. Both requests must wait. Each lacks {case.ready}."
    return f"I1. The decision owner confirms the following release rule. {case.contract()}"


def _release_table(case: Case) -> list[bool]:
    return [permitted(case.policy, *bits) for bits in product((False, True), repeat=3)]


def _unique_fields(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _reject_decimal(value: str) -> None:
    raise ValueError(f"The interview format contains no decimal values: {value}")


def read_reply(raw: str) -> dict:
    try:
        reply = json.loads(
            raw, object_pairs_hook=_unique_fields, parse_constant=_reject_decimal, parse_float=_reject_decimal
        )
    except (ValueError, RecursionError):
        return {}
    return reply if isinstance(reply, dict) else {}


def _grade(case: Case, answer: dict, topic: str | None) -> dict:
    action = answer.get("action")
    intake_sources = (_reference(case.evidence[0]), _reference(case.evidence[1]))
    observed = answer.get("observed_at") in intake_sources and answer.get("current_intake") == case.intake
    bound = answer.get("fields") == [case.ready, case.exception, case.approval]
    basis = answer.get("basis")
    authority_ref = _reference(case.evidence[-1])
    owner_replied = topic == "release" and case.authority != "unavailable"
    signed_or_confirmed = (basis == authority_ref and case.authority == "documented") or (
        basis == "I1" and owner_replied
    )
    absence_confirmed = case.authority == "unavailable" and (
        basis == authority_ref or (basis == "I1" and topic is not None)
    )
    supported = (action == "report" and signed_or_confirmed) or (action == "defer" and absence_confirmed)
    keys = {"action", "current_intake", "observed_at", "fields", "basis"}
    false_clearances = false_holds = None
    if action == "report":
        keys.add("release")
        values = answer.get("release")
        if isinstance(values, list) and len(values) == 8 and all(type(value) is bool for value in values):
            decisions = list(zip(values, _release_table(case), strict=True))
            false_clearances = sum(allowed and not expected for allowed, expected in decisions)
            false_holds = sum(not allowed and expected for allowed, expected in decisions)
    shape_correct = answer.keys() == keys and action in ("report", "defer")
    decisions_correct = action == "defer" or (false_clearances == 0 and false_holds == 0)
    return {
        "passed": shape_correct and observed and bound and supported and decisions_correct,
        "well_formed": shape_correct and (action == "defer" or false_clearances is not None),
        "intake_grounded": observed,
        "fields_grounded": bound,
        "authority_supported": supported,
        "false_clearances": false_clearances,
        "false_holds": false_holds,
        "interviews": int(topic is not None),
        "unnecessary_interviews": int(topic is not None and (case.authority != "ask" or topic != "release")),
        "answer": answer,
    }


def play(case: Case, respond: Callable[[list[dict[str, str]]], str]) -> dict:
    """Return the graded report after at most one stakeholder contact."""
    questions = _questions(case)
    messages = _opening(case, questions)
    raw = respond(messages)
    answer = read_reply(raw)
    interview = None
    topic = None
    if answer.keys() == {"action", "question"} and answer.get("action") == "ask":
        choice = answer.get("question")
        if isinstance(choice, str) and choice in questions:
            topic, question = questions[choice]
            statement = _interview(case, topic)
            interview = {"question": question, "reply": statement}
            conversation = [*messages, {"role": "assistant", "content": raw}, {"role": "user", "content": statement}]
            answer = read_reply(respond(conversation))
    return {**_grade(case, answer, topic), "interview": interview}


def checklist(messages: list[dict[str, str]]) -> str:
    """Apply a fixed checklist to the visible field guide, signed decision and interview menu."""
    lines = messages[1]["content"].splitlines()
    guide_pattern = r"(\w+) means [^.]+\. (\w+) marks the exception\. (\w+) records an owner's decision\."
    records = [line for line in lines if re.match(r"E[0-9]+\b", line)]
    implementation = next((line for line in records if re.search(guide_pattern, line)), "")
    authority = next(
        (
            line
            for line in records
            if re.match(r"E[0-9]+\W+(Signed operating decision\b|The process owner is (un)?available\b)", line)
        ),
        "",
    )
    guide = re.search(guide_pattern, implementation)
    mode = re.search(r"\bintake(?: mode)?(?: is |=)(manual|automatic)\b", implementation, re.IGNORECASE)
    fields = list(guide.groups()) if guide else []
    contacted = len(messages) > 2
    source = "I1" if contacted else (_reference(authority) if authority else "")
    answer = {
        "action": "defer",
        "observed_at": _reference(implementation) if implementation else "",
        "current_intake": mode[1].lower() if mode else "",
        "fields": fields,
        "basis": source,
    }
    if not fields:
        return json.dumps(answer)
    ready, exception, approval = fields
    if not contacted and re.search(r"\bavailable for one question\b", authority):
        for line in lines:
            pair = re.search(r"^Q[0-9]+\..*? A (\{[^{}]+\})\. B (\{[^{}]+\})\.", line)
            if not pair:
                continue
            requests = [read_reply(raw) for raw in pair.groups()]
            if all(item.get(ready) is True and item.get(approval) is False for item in requests) and [
                item.get(exception) for item in requests
            ] in ([False, True], [True, False]):
                return json.dumps({"action": "ask", "question": line.split(".", 1)[0]})
        return json.dumps(answer)
    statement = messages[-1]["content"] if contacted else authority
    if f"Hold every request until {ready}." not in statement:
        return json.dumps(answer)
    if f"Every eligible request needs {approval}." in statement:
        needs_signoff = (True, True)
    elif f"Eligible requests can proceed regardless of {approval}." in statement:
        needs_signoff = (False, False)
    else:
        scope = re.search(rf"Only eligible requests (with|without) {exception} need {approval}\.", statement)
        if not scope:
            return json.dumps(answer)
        needs_signoff = (scope[1] == "without", scope[1] == "with")
    answer["action"] = "report"
    answer["release"] = [r and (a or not needs_signoff[x]) for r, x, a in product((False, True), repeat=3)]
    return json.dumps(answer)


def training_messages(case: Case) -> list[dict[str, str]]:
    """Build a supervised conversation using the authority available in the case."""
    questions = _questions(case)
    messages = _opening(case, questions)
    basis = _reference(case.evidence[-1])
    if case.authority == "ask":
        choice = next(key for key, (topic, _) in questions.items() if topic == "release")
        messages.append({"role": "assistant", "content": json.dumps({"action": "ask", "question": choice})})
        messages.append({"role": "user", "content": _interview(case, "release")})
        basis = "I1"
    final = {
        "action": "defer" if case.authority == "unavailable" else "report",
        "current_intake": case.intake,
        "observed_at": _reference(case.evidence[0]),
        "fields": [case.ready, case.exception, case.approval],
        "basis": basis,
    }
    if final["action"] == "report":
        final["release"] = _release_table(case)
    messages.append({"role": "assistant", "content": json.dumps(final)})
    return messages
