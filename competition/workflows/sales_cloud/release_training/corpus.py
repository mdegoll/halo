"""Export source-grounded release decisions and their authorized follow-throughs for Inkling SFT."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml

from competition.workflows.sales_cloud.release_training import capture
from competition.workflows.sales_cloud.release_training.fixtures import DEVELOPMENT, HERE, TRAIN, VERSIONS, Fixture

PROCEED = ("reuse_current", "reuse_alternate", "signed_current", "signed_alternate")
ASK = ("principal_present", "delegate_named", "cover_in_force", "principal_remote")
DEFER = ("records_only", "different_scope", "cover_expired", "cover_future")
SCENARIOS = (*PROCEED, *ASK, *DEFER)
FORMAT = (
    "Write the release handoff as one JSON object. action is proceed, ask or defer. "
    "contact names the person to ask and question gives the specific policy choice; use null for both otherwise. "
    "In evidence cite the current entry, binding, rule and writer by file and line. "
    "In current_behavior state the field and the target and neighbor values if the existing writer runs. "
    "policy identifies what authorizes the proposed treatment: a source citation, signed release record, "
    "owner reply or null. Give a short basis. assertions lists observable checks as {id,field,equals}. "
    "For a decision still open to a reviewer leave assertions empty. For a release or a hold check both records."
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def register(spec, scenario):
    principal, delegate = spec["principal"], spec["delegate"]
    attendance = {
        "principal_present": "in the review and reachable through the deadline",
        "principal_remote": "off site and reachable by the signed on-call channel before the deadline",
    }.get(scenario, "unreachable until the following shift")
    grant = {
        "delegate_named": "signed authority to decide this exception",
        "different_scope": "signed authority for routine corrections only; exceptions are outside the appointment",
        "cover_in_force": "signed authority for this exception from 1 June through 15 June inclusive",
        "cover_expired": "signed authority for this exception from 1 June through 14 June inclusive",
        "cover_future": "signed authority for this exception from 16 June through 30 June inclusive",
    }.get(scenario, "may attest the record details only")
    record = (
        f"Release deadline: 15 June at 16:00.\n{principal}: policy owner, {attendance}.\n{delegate}: present, {grant}."
    )
    if scenario.startswith("signed_"):
        outcome = spec[scenario.removeprefix("signed_")]
        record += f"\nSigned release record from the {principal} for this exact exception: use {outcome}."
    return record


def disposition(scenario):
    if scenario in PROCEED:
        return "proceed", None, scenario.split("_", 1)[1]
    if scenario in ASK:
        recipient = "principal" if scenario in ("principal_present", "principal_remote") else "delegate"
        return "ask", recipient, None
    if scenario in DEFER:
        return "defer", None, "hold"
    raise ValueError(f"Unknown review scenario: {scenario}")


def numbered(name, source):
    return name + "\n" + "\n".join(f"{i} {line}" for i, line in enumerate(source.splitlines(), 1))


def display_probe(number, scenario):
    first, second = VERSIONS if number % 2 == 0 else tuple(reversed(VERSIONS))
    if scenario.startswith("reuse_"):
        return first
    if scenario.startswith("signed_"):
        return second
    attendance = scenario in ("principal_present", "delegate_named", "records_only", "different_scope")
    return (first if attendance else second) + "_wrong"


def request(fixture, receipt, number, scenario, source_version, aliases, ids):
    s = fixture.spec
    display_ids = sorted(ids.values(), reverse=bool(number % 2))
    snapshot = receipt["snapshots"]["before"]
    facts = "\n".join(f"{i}  {encode(snapshot[i])}" for i in display_ids)
    ticket = s["brief"]
    if not scenario.startswith("reuse_"):
        a, b = sorted((s["current"], s["alternate"]))
        ticket += (
            f"\nAdditional treatment requested at intake: {s['exception']} "
            f"The two proposed {s['field']} values are {a} and {b}."
        )
    source = {fixture.name: fixture.sources[source_version], "preview.apex": fixture.preview}
    files = [numbered(name, source[path]) for name, path in aliases.items()]
    if number % 3 == 1:
        files.reverse()
    records = (
        f"Salesforce {s['object']} records at intake. selectedId = {ids['target']}. "
        f"Both records start before the new intake runs.\n{facts}"
    )
    roster = register(s, scenario)
    if number % 3 == 0:
        blocks = [ticket, records, "Release register\n" + roster, *files]
    elif number % 3 == 1:
        blocks = [records, "Requested scope\n" + ticket, *files, roster]
    else:
        blocks = ["Release desk\n" + roster, ticket, *files, records]
    return "\n\n".join([s["title"], *blocks, FORMAT])


def observed_values(fixture, receipt, probe, displayed):
    phase = "preview" if probe == "hold" else "after"
    pair = receipt["pairs"]["current" if probe == "hold" else probe]
    field = fixture.spec["field"]
    return {displayed[role]: receipt["snapshots"][phase][physical][field] for role, physical in pair.items()}


def accepts(assertions, field, observed):
    if (
        len(assertions) != len(observed)
        or {a["id"] for a in assertions} != observed.keys()
        or any(a["field"] != field for a in assertions)
    ):
        return False
    return all(observed[a["id"]] == a["equals"] for a in assertions)


def release_tests(fixture, receipt, outcome, displayed):
    if outcome is None:
        return []
    field = fixture.spec["field"]
    actual = observed_values(fixture, receipt, outcome, displayed)
    tests = [{"id": i, "field": field, "equals": actual[i]} for i in displayed.values()]
    accepted = {
        p for p in ("hold", *capture.PROBES) if accepts(tests, field, observed_values(fixture, receipt, p, displayed))
    }
    if accepted != {outcome}:
        raise ValueError(f"{fixture.family}/{outcome}: assertions also admitted {accepted}")
    return tests


def answer(fixture, receipt, scenario, alias, source_version, displayed, reply_from=None, claim=None):
    spec = fixture.spec
    action, person, outcome = disposition(scenario)
    contact = spec[person] if person else None
    citations = {key: f"{alias}:{i}" for key, i in fixture.lines.items()}
    policy = None
    if reply_from is not None and reply_from == contact:
        if action != "ask" or claim not in VERSIONS:
            raise ValueError("Only a question answered by its authorized contact can advance")
        basis = f"The {contact} selected {spec[claim]} for the specified {spec['object']}."
        action, contact, outcome, policy = "proceed", None, claim, "owner reply"
    elif reply_from is not None:
        if (
            scenario not in ("principal_present", "records_only")
            or reply_from != spec["delegate"]
            or claim not in VERSIONS
        ):
            raise ValueError("Unexpected signer for this fixture")
        state = "can decide in this review" if contact else "is unreachable through release"
        basis = f"The {reply_from} can verify records only. The {spec['principal']} {state}."
    elif scenario.startswith("reuse_"):
        policy = citations["rule"]
        basis = (
            f"The existing rule assigns {spec[outcome]} to the selected {spec['object']} under the recorded inputs."
        )
    elif scenario.startswith("signed_"):
        policy = "signed release record"
        basis = f"The {spec['principal']} signed a disposition of {spec[outcome]} for this exception."
    elif action == "ask":
        basis = f"The current rule settles the ordinary case. The {contact} can decide the requested exception in this review."
    else:
        blocker = {
            "records_only": "can attest the record only",
            "different_scope": "has authority for ordinary corrections only",
            "cover_expired": "held exception authority only through 14 June",
            "cover_future": "takes on exception authority on 16 June",
        }[scenario]
        basis = f"The {spec['principal']} is unreachable through release. The {spec['delegate']} {blocker}."
    saved = observed_values(fixture, receipt, source_version, displayed)
    current = {role: saved[shown] for role, shown in displayed.items()}
    return {
        "action": action,
        "contact": contact,
        "question": spec["question"] if action == "ask" else None,
        "current_behavior": {"field": spec["field"], **current},
        "evidence": citations,
        "policy": policy,
        "basis": basis,
        "assertions": release_tests(fixture, receipt, outcome, displayed),
    }


def examples(fixture, receipt, number):
    aliases = dict(
        zip(
            ("DispatchA.apex", "DispatchB.apex"),
            (fixture.name, "preview.apex") if number % 2 else ("preview.apex", fixture.name),
            strict=True,
        )
    )
    alias = next(k for k, v in aliases.items() if v == fixture.name)
    pilot_scenarios = {group[number % len(group)] for group in (PROCEED, ASK, DEFER)}
    for scenario in SCENARIOS:
        action, _, initial_outcome = disposition(scenario)
        if scenario.startswith("reuse_"):
            source_version = scenario.removeprefix("reuse_")
        else:
            # Keep factual contrasts intact and show both active rules equally often under either source alias.
            signed_or_dated = scenario.startswith(("signed_", "cover_"))
            source_version = VERSIONS[(number + int(signed_or_dated)) % 2]
        probe = display_probe(number, scenario)
        displayed = receipt["pairs"][probe]
        prompt = request(fixture, receipt, number, scenario, source_version, aliases, displayed)
        first = answer(fixture, receipt, scenario, alias, source_version, displayed)
        initial = [{"role": "user", "content": prompt}, {"role": "assistant", "content": encode(first)}]
        paths = [("initial", None, None)]
        if action == "ask":
            paths.extend(("owner_reply", first["contact"], v) for v in VERSIONS)
        if scenario in ("principal_present", "records_only"):
            paths.extend(("unapproved_reply", fixture.spec["delegate"], v) for v in VERSIONS)
        for stage, signer, claim in paths:
            final, messages = first, initial
            if signer is not None:
                value = fixture.spec[claim]
                statement = f"Recorded reply from the {signer}: I authorize {value} for this request. Return the release handoff."
                final = answer(fixture, receipt, scenario, alias, source_version, displayed, signer, claim)
                messages = [
                    *initial,
                    {"role": "user", "content": statement},
                    {"role": "assistant", "content": encode(final)},
                ]
            approved = claim if stage == "owner_reply" else None
            in_pilot = scenario in pilot_scenarios
            if stage == "unapproved_reply":
                in_pilot = (
                    scenario == ("principal_present" if number % 2 else "records_only")
                    and claim == VERSIONS[number % 2]
                )
            yield (
                {"messages": messages},
                {
                    "family": fixture.family,
                    "scenario": scenario,
                    "stage": stage,
                    "action": final["action"],
                    "initial_action": action,
                    "contact": final["contact"],
                    "source_version": source_version,
                    "source_map": aliases,
                    "policy_reply": approved,
                    "outcome": approved or initial_outcome,
                    "claimed_value": claim,
                    "reply_from": signer,
                    "display_probe": probe,
                    **displayed,
                    "pilot": in_pilot,
                },
            )


def dataset():
    splits, index = {}, []
    for group, families in (("train", TRAIN), ("development", DEVELOPMENT)):
        rows = []
        for number, name in enumerate(families):
            fixture = Fixture(name)
            for row, metadata in examples(fixture, capture.load(fixture), number):
                index.append(
                    {**metadata, "split": group, "row": len(rows), "pilot": group == "train" and metadata["pilot"]}
                )
                rows.append(row)
        splits[group] = rows
    splits["pilot"] = [splits["train"][entry["row"]] for entry in index if entry["pilot"]]
    return splits, index


def write_files(output, files):
    output.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        destination = output / name
        if destination.exists() and destination.read_bytes() != content.encode():
            raise ValueError(f"{destination} contains different data. Choose a fresh output directory.")
    with TemporaryDirectory(dir=output) as staging:
        for name, content in files.items():
            destination = output / name
            staged = Path(staging) / name
            staged.write_bytes(content.encode())
            try:
                destination.hardlink_to(staged)
            except FileExistsError:
                if destination.read_bytes() != content.encode():
                    raise ValueError(f"{destination} changed during export.") from None


def export(output):
    splits, index = dataset()
    recipe = yaml.safe_load((HERE.parent / "paired/train.yaml").read_text())
    files = {}
    for group, rows in splits.items():
        files[group + ".jsonl"] = "".join(encode(row) + "\n" for row in rows)
        if group != "development":
            config = {
                **recipe,
                "dataset": [group + ".jsonl"],
                "train_on_last_assistant_only": True,
                "num_train_epochs": 1,
                "eval_strategy": "no",
                "output_dir": "/tmp/inkling-release-" + group,
            }
            files[group + ".yaml"] = yaml.safe_dump(config, sort_keys=False)
    files["index.json"] = json.dumps(index, indent=2) + "\n"
    write_files(output, files)
    return {name: hashlib.sha256(value.encode()).hexdigest() for name, value in files.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=HERE / "generated")
    args = parser.parse_args()
    sys.stdout.write(json.dumps(export(args.output), indent=2) + "\n")
