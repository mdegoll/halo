"""Run both callback policies on synthetic Web cases and query the committed Salesforce records."""

import argparse
import hashlib
import json
import re
import tempfile
import uuid
from pathlib import Path

from competition.workflows.sales_cloud.capture import sf
from competition.workflows.sales_cloud.training_variants.observe import execute, query

HERE = Path(__file__).resolve().parent
RELEASED = HERE.parents[1] / "policy_cases/case_routing"
SOURCES = {"released": RELEASED / "source/RbCallbackTerms.cls", "alternate": HERE / "RbCallbackTerms.cls"}
PAIR = re.compile(
    r"USER_DEBUG[^\n]*\|RB_AUTHORITY_PAIR=(released|alternate),(Question|Problem),([A-Za-z0-9]{18}),([A-Za-z0-9]{18})\b"
)


def source_hashes():
    released = SOURCES["released"].read_bytes()
    if released.count(b"'Medium'") != 1 or SOURCES["alternate"].read_bytes() != released.replace(
        b"'Medium'", b"'Low'"
    ):
        raise ValueError("Callback source must differ only in the non-Problem priority")
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in SOURCES.items()}


def _id_list(ids):
    return ",".join(f"'{record}'" for record in ids)


def _deploy(alias, work):
    orgs = sf(["org", "list", "--all"], work)["scratchOrgs"]
    matches = [
        org
        for org in orgs
        if alias in (org.get("alias"), org["username"])
        and org.get("isScratch")
        and org.get("status") == "Active"
        and not org.get("isExpired")
    ]
    if len(matches) != 1:
        raise ValueError("Choose one active scratch org by alias or username")
    target = ["--target-org", matches[0]["username"]]
    (work / "sfdx-project.json").write_text(
        json.dumps({"packageDirectories": [{"path": "fixture", "default": True}], "sourceApiVersion": "62.0"})
    )
    classes = work / "fixture/main/default/classes"
    classes.mkdir(parents=True)
    suffix = uuid.uuid4().hex[:12]
    aliases = {variant: f"RbPolicy{variant.capitalize()}{suffix}" for variant in SOURCES}
    deployed = {}
    for variant, name in aliases.items():
        source = SOURCES[variant].read_text().replace("class RbCallbackTerms {", f"class {name} {{")
        (classes / f"{name}.cls").write_text(source)
        (classes / f"{name}.cls-meta.xml").write_text(
            '<ApexClass xmlns="http://soap.sforce.com/2006/04/metadata"><apiVersion>62.0</apiVersion>'
            "<status>Active</status></ApexClass>"
        )
        deployed[name] = source.splitlines()
    sf(["project", "deploy", "start", "--source-dir", "fixture", "--wait", "8", *target], work)
    rows = sf(
        [
            "data",
            "query",
            "--use-tooling-api",
            "--query",
            f"SELECT Name,Body FROM ApexClass WHERE Name IN ({_id_list(aliases.values())})",
            *target,
        ],
        work,
    )["records"]
    if {row["Name"]: row["Body"].splitlines() for row in rows} != deployed:
        raise ValueError("Salesforce returned different Apex class bodies")
    return target, aliases


def validate(receipt):
    """Raise when a stored case or source differs from the one-literal comparison."""
    if receipt["source_sha256"] != source_hashes():
        raise ValueError("Recorded callback sources differ")
    pairs = receipt["pairs"]
    keys = {(p["variant"], p["type"]) for p in pairs}
    ids = {p[role] for p in pairs for role in ("target", "neighbor")}
    if len(pairs) != 4 or keys != {(v, t) for v in SOURCES for t in ("Question", "Problem")} or len(ids) != 8:
        raise ValueError("Expected four distinct Web target and neighbor pairs")
    snapshots = {phase: {r["Id"]: r for r in rows} for phase, rows in receipt["snapshots"].items()}
    if set(snapshots) != {"before", "requested", "after"} or any(
        len(receipt["snapshots"][phase]) != 8 or records.keys() != ids for phase, records in snapshots.items()
    ):
        raise ValueError("Each query must return the eight seeded cases")
    accounts = set()
    for pair in pairs:
        group = pair["type"]
        target = pair["target"]
        neighbor = pair["neighbor"]
        before = snapshots["before"]
        account = before[target]["AccountId"]
        if not account or account in accounts or before[neighbor]["AccountId"] != account:
            raise ValueError("Each case pair needs its own shared account")
        accounts.add(account)
        for record, label in ((target, "Callback target"), (neighbor, "Adjacent case")):
            start = before[record]
            initial = "High" if group == "Question" else "Medium"
            if (start["Subject"], start["Origin"], start["Type"], start["Priority"], start["Description"]) != (
                label,
                "Web",
                group,
                initial,
                None,
            ):
                raise ValueError("Unexpected initial Web case")
            requested = {**start, "Description": "Callback requested"} if record == target else start
            priority = requested["Priority"]
            if record == target:
                priority = (
                    "High" if group == "Problem" else {"released": "Medium", "alternate": "Low"}[pair["variant"]]
                )
            if snapshots["requested"][record] != requested or snapshots["after"][record] != {
                **requested,
                "Priority": priority,
            }:
                raise ValueError(f"Unexpected stored fields for {pair['variant']} {group} {label}")


def capture(alias, work):
    hashes = source_hashes()
    target, aliases = _deploy(alias, work)
    logs = execute((HERE / "seed.apex").read_text(), work, target)
    pairs = [
        {"variant": variant, "type": case_type, "target": subject, "neighbor": neighbor}
        for variant, case_type, subject, neighbor in PAIR.findall(logs)
    ]
    ids = {p[k] for p in pairs for k in ("target", "neighbor")}
    if len(ids) != 8 or len(pairs) != 4:
        raise ValueError("Could not identify the four synthetic pairs")
    soql = f"SELECT Id,AccountId,Subject,Origin,Type,Priority,Description FROM Case WHERE Id IN ({_id_list(sorted(ids))}) ORDER BY Id"
    before = query(soql, work, target)
    targets = _id_list(p["target"] for p in pairs)
    execute(
        f"Set<Id> targets = new Set<Id>{{{targets}}}; List<Case> changes = new List<Case>();"
        "for (Id id : targets) changes.add(new Case(Id=id, Description='Callback requested')); update changes;",
        work,
        target,
    )
    requested = query(soql, work, target)
    extension = (RELEASED / "extension.apex").read_text()
    for variant, name in aliases.items():
        targets = _id_list(p["target"] for p in pairs if p["variant"] == variant)
        execute(
            f"Set<Id> targetIds = new Set<Id>{{{targets}}};\n" + extension.replace("RbCallbackTerms.", name + "."),
            work,
            target,
        )
    after = query(soql, work, target)
    receipt = {
        "source_sha256": hashes,
        "deployed_classes": aliases,
        "pairs": pairs,
        "snapshots": {"before": before, "requested": requested, "after": after},
    }
    validate(receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_org")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        result = capture(args.scratch_org, Path(directory))
    with args.output.open("x") as file:
        file.write(json.dumps(result, indent=2) + "\n")
