"""Price the same two scratch-org opportunities on each candidate, across separate committed transactions."""

import argparse
import hashlib
import json
import re
import shutil
import tempfile
from decimal import Decimal
from pathlib import Path

from competition.workflows.sales_cloud.capture import sf
from competition.workflows.sales_cloud.release_training.capture import literals, resolve_scratch
from competition.workflows.sales_cloud.training_variants.observe import execute, query

HERE = Path(__file__).resolve().parent
WRITER = "classes/RbExtensionQuote.cls"
ROLES = ("target", "neighbor")
AMOUNTS = {"ordinary": "22080.00", "exception": "21000.00"}
PROBES = {
    "preview": ("preview", (0,)),
    **{
        route + suffix: (route, indices)
        for route in AMOUNTS
        for suffix, indices in (("", (0,)), ("_wrong", (1,)), ("_spill", (0, 1)))
    },
}


def provenance():
    names = (f"source/{WRITER}", f"source/{WRITER}-meta.xml", "seed.apex", "candidate.apex")
    return {name: hashlib.sha256((HERE / name).read_bytes()).hexdigest() for name in names}


def money(amount):
    value = Decimal(str(amount))
    if value != value.quantize(Decimal("0.01")):
        raise ValueError("Observed Opportunity amounts must have at most two decimal places")
    return format(value, ".2f")


def amounts(rows, pair):
    return [money(rows[record]["Amount"]) for record in pair]


def validate(receipt):
    hashes = provenance()
    if receipt["source_sha256"] != hashes or receipt["active_body_sha256"] != hashes[f"source/{WRITER}"]:
        raise ValueError("The receipt belongs to another writer or candidate")
    pair = [receipt["ids"][role] for role in ROLES]
    if len(set(pair)) != 2 or not all(re.fullmatch(r"006[A-Za-z0-9]{15}", rid) for rid in pair):
        raise ValueError("Expected two distinct native Opportunity IDs")
    baseline = receipt["intake"]
    if (
        set(baseline) != set(pair)
        or amounts(baseline, pair) != ["24000.00", "24000.00"]
        or any(baseline[rid]["Id"] != rid for rid in pair)
        or len({r["AccountId"] for r in baseline.values()}) != 1
        or [baseline[rid]["Name"] for rid in pair] != ["Canal district renewal", "Harbor district renewal"]
        or {r["StageName"] for r in baseline.values()} != {"Negotiation/Review"}
        or {r["IsClosed"] for r in baseline.values()} != {False}
        or {r["CloseDate"] for r in baseline.values()} != {"2027-03-31"}
    ):
        raise ValueError("The two queried deals differ from the signed intake")
    if set(receipt["transactions"]) != PROBES.keys():
        raise ValueError("Each price needs targeted, wrong-record and both-record writes, plus the no-write preview")
    for name, (route, indices) in PROBES.items():
        probe = receipt["transactions"][name]
        if probe["before"] != baseline or set(probe["after"]) != set(pair):
            raise ValueError(f"{name}: the reset must restore the same complete pair before the test")
        for index, rid in enumerate(pair):
            row = probe["after"][rid]
            expected = AMOUNTS[route] if route != "preview" and index in indices else "24000.00"
            if money(row["Amount"]) != expected or (row | {"Amount": baseline[rid]["Amount"]}) != baseline[rid]:
                raise ValueError(f"{name}: unexpected saved fields for {ROLES[index]}")


def capture(alias, work):
    target = resolve_scratch(alias, work)
    (work / "sfdx-project.json").write_text(
        json.dumps({"packageDirectories": [{"path": "fixture", "default": True}], "sourceApiVersion": "62.0"})
    )
    shutil.copytree(HERE / "source", work / "fixture/main/default")
    soql = "SELECT Body, Status FROM ApexClass WHERE Name = 'RbExtensionQuote'"
    tooling = ["data", "query", "--use-tooling-api", "--query", soql, *target]
    local = (HERE / "source" / WRITER).read_text()
    installed = sf(tooling, work)["records"]
    if not installed:
        sf(["project", "deploy", "start", "--source-dir", "fixture", "--wait", "5", *target], work)
        installed = sf(tooling, work)["records"]
    if (
        len(installed) != 1
        or installed[0]["Status"] != "Active"
        or installed[0]["Body"].splitlines() != local.splitlines()
    ):
        raise ValueError("Scratch class RbExtensionQuote differs from the expected active writer")
    active_body = "\n".join(installed[0]["Body"].splitlines()) + "\n"
    log = execute((HERE / "seed.apex").read_text(), work, target)
    [(selected, neighbor)] = re.findall(r"USER_DEBUG[^\n]*\|RB_EXTENSION_PAIR=(006\w{15}),(006\w{15})\b", log)
    pair = [selected, neighbor]
    soql = (
        f"SELECT Id, AccountId, Name, Amount, IsClosed, StageName, CloseDate "
        f"FROM Opportunity WHERE Id IN ({literals(pair)})"
    )

    def snapshot():
        return {r["Id"]: r for r in query(soql, work, target)}

    receipt = {
        "source_sha256": provenance(),
        "active_body_sha256": hashlib.sha256(active_body.encode()).hexdigest(),
        "ids": dict(zip(ROLES, pair, strict=True)),
        "intake": snapshot(),
        "transactions": {},
    }
    reset = "update new List<Opportunity>{" + ",".join(f"new Opportunity(Id='{i}',Amount=24000)" for i in pair) + "};"
    script = (HERE / "candidate.apex").read_text()
    for name, (route, indices) in PROBES.items():
        execute(reset, work, target)
        before = snapshot()
        if before != receipt["intake"]:
            raise ValueError(f"{name}: both opportunities must match intake before dispatch")
        selected_ids = literals(pair[i] for i in indices)
        preamble = f"List<Id> selectedDeals = new List<Id>{{{selected_ids}}};\nString quoteRoute = '{route}';\n"
        execute(preamble + script, work, target)
        receipt["transactions"][name] = {"before": before, "after": snapshot()}
    validate(receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_org")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output path for the captured Salesforce rows")
    with tempfile.TemporaryDirectory() as directory:
        observed = capture(args.scratch_org, Path(directory))
    with args.output.open("x") as stream:
        stream.write(json.dumps(observed, indent=2) + "\n")
