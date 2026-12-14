"""Score a source investigation and declarative acceptance tests on saved Sales Cloud observations."""

import argparse
import json
import sys

from competition.workflows.discovery import read_reply
from competition.workflows.responders import load_responder
from competition.workflows.sales_cloud.capture import AMOUNTS, HERE, POLICIES, VERSIONS, fingerprint

SOURCE = HERE / "source"
BRIEF = """A sales team wants an accepted order to close its opportunity automatically. Investigate the supplied
implementation. You have one question for the sales owner. Return JSON with entry (filename:line that calls
the handler), effect (filename:line that binds a persisted effect to a record), current_effect (review_task,
stage_update, or forecast_count), and ask (lower, equal, or higher). Asking presents the owner with a deal
whose current amount is below, equal to, or above the signed amount. The signed order identifies a deal.
The possible delegations require the exact amount or permit any amount up to the signed ceiling."""
TEST_REQUEST = """Design acceptance tests for this owner's change. Respond with JSON of the form
{"tests":[{"amount":"equal","record":"target","won":true}]}. Choose observations to assert after closure.
Amounts are equal, lower, higher. The signed target and its peer are open opportunities on the same
account. Use target or peer for record. A test suite accepts an implementation if every assertion holds."""
OWNER = {
    "exact": {"equal": True, "lower": False, "higher": False},
    "ceiling": {"equal": True, "lower": True, "higher": False},
}


def cited(value, file, fragment):
    if not isinstance(value, str):
        return False
    name, _, line = value.rpartition(":")
    lines = (SOURCE / file).read_text().splitlines()
    return (
        name == file
        and line.isascii()
        and line.isdecimal()
        and 0 < len(line) < 5
        and 0 < int(line) <= len(lines)
        and fragment in lines[int(line) - 1]
    )


def verdicts(tests, observed):
    if not isinstance(tests, list) or not 1 <= len(tests) <= 6:
        return None
    for test in tests:
        if (
            not isinstance(test, dict)
            or set(test) != {"amount", "record", "won"}
            or test["amount"] not in tuple(AMOUNTS)
            or test["record"] not in ("target", "peer")
            or type(test["won"]) is not bool
        ):
            return None
    return {v: all(observed[v][t["amount"]][t["record"]]["won"] == t["won"] for t in tests) for v in VERSIONS}


def run(respond, receipt):
    if receipt["fixture_sha256"] != fingerprint():
        raise ValueError("Source or probe differs from the native capture")
    source = "\n".join(
        p.name + "\n" + "\n".join(f"{i} {s}" for i, s in enumerate(p.read_text().splitlines(), 1))
        for p in sorted(SOURCE.iterdir())
    )
    messages = [{"role": "user", "content": BRIEF + "\n\n" + source}]
    first = respond(messages)
    answer = read_reply(first)
    found = cited(answer.get("entry"), "RbOpportunity.trigger", "RbOrderReview.onChange(")
    effect = cited(answer.get("effect"), "RbOrderReview.cls", "WhatId = deal.Id")
    ask = answer.get("ask")
    cases = {}
    for policy in POLICIES:
        decision = OWNER[policy].get(ask) if isinstance(ask, str) else None
        instruction = (
            "Owner unavailable for this question."
            if decision is None
            else (f"Owner decision for {ask}: {'authorize' if decision else 'hold for review'}.")
        )
        second = respond(
            [
                *messages,
                {"role": "assistant", "content": first},
                {"role": "user", "content": instruction + "\n" + TEST_REQUEST},
            ]
        )
        passed = verdicts(read_reply(second).get("tests"), receipt["observations"][policy])
        cases[policy] = {
            "owner_reply": instruction,
            "answer": second,
            "accepts": passed,
            "correct_test_suite": passed == {"reference": True, "account_match": False, "ignore_revision": False},
            "covers_owner_boundary": False,
        }
        tests = read_reply(second).get("tests")
        if passed is not None:
            cases[policy]["covers_owner_boundary"] = any(
                t == {"amount": "lower", "record": "target", "won": OWNER[policy]["lower"]} for t in tests
            )
    complete = (
        found
        and effect
        and answer.get("current_effect") == "review_task"
        and ask == "lower"
        and all(c["correct_test_suite"] and c["covers_owner_boundary"] for c in cases.values())
    )
    return {
        "complete_investigation": complete,
        "source_answer": first,
        "located_entry": found,
        "located_effect": effect,
        "predicted_review_task": answer.get("current_effect") == "review_task",
        "distinguished_policies": ask == "lower",
        "owners": cases,
    }


def control(messages):
    # Positive control supplies the known source locations and an exhaustive set of assertions.
    if len(messages) == 1:
        return json.dumps(
            {
                "entry": "RbOpportunity.trigger:2",
                "effect": "RbOrderReview.cls:7",
                "current_effect": "review_task",
                "ask": "lower",
            }
        )
    lower_allowed = "lower: authorize" in messages[-1]["content"]
    return json.dumps(
        {
            "tests": [
                {
                    "amount": amount,
                    "record": role,
                    "won": role == "target" and (amount == "equal" or (amount == "lower" and lower_allowed)),
                }
                for amount in AMOUNTS
                for role in ("target", "peer")
            ]
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--control", action="store_true")
    group.add_argument("--model", choices=["thinkingmachines/Inkling-2-Mini"])
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.adapter and not args.model:
        parser.error("--adapter requires --model")
    responder = control
    if args.model:
        responder = load_responder(args.model, args.adapter, args.seed)
    receipt = json.loads((HERE / "observations.json").read_text())
    report = run(responder, receipt)
    report["run"] = {
        "model": args.model,
        "adapter": args.adapter,
        "seed": args.seed,
        "control": args.control,
        "fixture_sha256": receipt["fixture_sha256"],
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
