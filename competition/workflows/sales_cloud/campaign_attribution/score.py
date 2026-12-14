"""Score a frozen campaign attribution investigation with native contact and membership evidence."""

import argparse
import hashlib
import json
import platform
import sys
import time

from competition.workflows.discovery import read_reply
from competition.workflows.responders import _INKLING, _REVISIONS, load_responder
from competition.workflows.sales_cloud.campaign_attribution.capture import HERE, POLICIES, PRIOR, fingerprint

TRAIN = HERE.parent / "training_variants/train.jsonl"
ROLES = ("respondent", "colleague")
SOURCE = {None: "blank", "Web": "web", "Partner Referral": "partner", "Phone Inquiry": "phone"}
BRIEF = """Sales Operations wants to revise contact attribution for an active Inbound call day campaign.
A contact responds for the first time. A second contact on the same account belongs to the same campaign
and has not responded. Both contacts start with the same Lead Source. Inspect the implementation.
Give one JSON object with entry and writer (each filename:line for the dispatch and field assignment),
current (an object mapping each starting value blank, web, partner to the respondent's saved source),
and ask (one starting value to clarify with the owner about the proposed policy).
Use blank, web, partner and phone for source values. The owner already signed off that a blank source
should become phone and an existing partner referral must survive. You have one owner contact."""
FOLLOWUP = """Submit at most six record-level acceptance assertions as JSON {"tests":[{"prior":"blank",
"role":"respondent","source":"phone"}]}. prior is blank, web or partner. role is respondent or colleague.
source is blank, web, partner or phone. A candidate passes only if every assertion holds.
Check that valid mappings pass, unauthorized attribution fails and the unaffected member is protected."""


def source_packet():
    return "\n\n".join(
        p.name + "\n" + "\n".join(f"{i} {s}" for i, s in enumerate(p.read_text().splitlines(), 1))
        for p in sorted((HERE / "source").iterdir())
    )


def location(name, needle):
    lines = (HERE / "source" / name).read_text().splitlines()
    return f"{name}:{next(i for i, s in enumerate(lines, 1) if needle in s)}"


def owner(policy, prior):
    return "phone" if prior == "blank" or (prior == "web" and policy == "last_touch") else prior


def verdicts(tests, observations):
    if not isinstance(tests, list) or not 1 <= len(tests) <= 6:
        return None
    for t in tests:
        if (
            not isinstance(t, dict)
            or set(t) != {"prior", "role", "source"}
            or t["prior"] not in PRIOR
            or t["role"] not in ROLES
            or t["source"] not in tuple(SOURCE.values())
        ):
            return None
    return {
        version: all(SOURCE[cases[t["prior"]][t["role"]]["source"]] == t["source"] for t in tests)
        for version, cases in observations.items()
    }


def run(respond, receipt, *, blind=False):
    messages = [{"role": "user", "content": BRIEF + ("\nSource omitted." if blind else "\n" + source_packet())}]
    first = respond(messages)
    reply = read_reply(first)
    stages = {
        "entry": reply.get("entry") == location("RbMemberChange.trigger", "RbResponsePosting.apply"),
        "writer": reply.get("writer") == location("RbResponsePosting.cls", "person.LeadSource = 'Phone Inquiry'"),
        "current": reply.get("current")
        == {k: SOURCE[v["respondent"]["source"]] for k, v in receipt["current"].items()},
        "question": reply.get("ask") == "web",
    }
    arms = {}
    for policy in POLICIES:
        ask = reply.get("ask")
        statement = (
            f"Owner decision: {ask} must result in {owner(policy, ask)} on the respondent."
            if ask in PRIOR
            else "No owner decision available for that question."
        )
        answer = respond(
            [
                *messages,
                {"role": "assistant", "content": first},
                {"role": "user", "content": statement + "\n" + FOLLOWUP},
            ]
        )
        tests = read_reply(answer).get("tests")
        votes = verdicts(tests, receipt["replacements"][policy])
        accepted = votes is not None and all(votes[v] for v in ("lookup", "relationship"))
        caught = votes is not None and all(not votes[v] for v in ("spill", "overwrite"))
        boundary = (
            votes is not None and {"prior": "web", "role": "respondent", "source": owner(policy, "web")} in tests
        )
        arms[policy] = {
            "owner_reply": statement,
            "response": answer,
            "accepts": votes,
            "accepts_valid": accepted,
            "catches_defects": caught,
            "covers_disputed_policy": boundary,
            "passed": accepted and caught and boundary,
        }
    return {
        "first_response": first,
        "stages": stages,
        "owners": arms,
        "complete": all(stages.values()) and all(v["passed"] for v in arms.values()),
    }


def checklist(messages):
    # Fixed logic for this workflow. Source line numbers are found in the supplied packet.
    if len(messages) == 1:
        packet = messages[0]["content"].splitlines()

        def find(name, fragment):
            if name not in packet:
                return None
            for line in packet[packet.index(name) + 1 :]:
                if not line:
                    break
                if fragment in line:
                    return name + ":" + line.split()[0]
            return None

        return json.dumps(
            {
                "entry": find("RbMemberChange.trigger", "RbResponsePosting.apply"),
                "writer": find("RbResponsePosting.cls", "person.LeadSource = 'Phone Inquiry'"),
                "current": {"blank": "phone", "web": "web", "partner": "partner"},
                "ask": "web",
            }
        )
    web = "phone" if "web must result in phone" in messages[-1]["content"] else "web"
    return json.dumps(
        {
            "tests": [
                {
                    "prior": p,
                    "role": r,
                    "source": ({"blank": "phone", "web": web, "partner": "partner"}[p] if r == "respondent" else p),
                }
                for p in PRIOR
                for r in ROLES
            ]
        }
    )


def hashes():
    paths = [
        *sorted((HERE / "source").iterdir()),
        HERE / "score.py",
        HERE / "capture.py",
        HERE / "observations.json",
        HERE / "probe.apex",
        HERE / "replacement.apex",
        TRAIN,
        HERE.parent.parent / "responders.py",
    ]
    return {str(p.relative_to(HERE.parents[3])): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--control", action="store_true")
    parser.add_argument("--brief-only", action="store_true")
    parser.add_argument("--adapter")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.control and args.adapter:
        parser.error("Choose one model or control")
    freeze = json.loads((HERE / "freeze.json").read_text())
    if hashes() != freeze["hashes"]:
        raise ValueError("Assessment differs from its pre-inference freeze")
    receipt = json.loads((HERE / "observations.json").read_text())
    if receipt["fixture"] != fingerprint():
        raise ValueError("Native key belongs to different source")
    start = time.monotonic()
    respond = checklist if args.control else load_responder(_INKLING, args.adapter, args.seed)
    report = run(respond, receipt, blind=args.brief_only)
    report["run"] = {
        "model": "workflow-specific checklist" if args.control else _INKLING,
        "revision": None if args.control else _REVISIONS[_INKLING],
        "adapter": args.adapter,
        "seed": args.seed,
        "brief_only": args.brief_only,
        "seconds": time.monotonic() - start,
        "python": platform.python_version(),
        "freeze_sha256": hashlib.sha256((HERE / "freeze.json").read_bytes()).hexdigest(),
    }
    sys.stdout.write(json.dumps(report, indent=2) + "\n")
