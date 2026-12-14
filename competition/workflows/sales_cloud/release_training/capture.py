"""Exercise both policy values and record-binding defects on fresh Salesforce scratch records."""

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from competition.workflows.sales_cloud.capture import sf
from competition.workflows.sales_cloud.release_training.fixtures import DEVELOPMENT, HERE, TRAIN, VERSIONS, Fixture
from competition.workflows.sales_cloud.training_variants.observe import execute, query

PROBES = {
    version + suffix: (version, roles)
    for version in VERSIONS
    for suffix, roles in (("", ("target",)), ("_wrong", ("neighbor",)), ("_spill", ("target", "neighbor")))
}
ID = re.compile(r"[a-zA-Z0-9]{18}")
PAIR = re.compile(r"USER_DEBUG[^\n]*\|RB_RELEASE_PAIR=(\w+),([a-zA-Z0-9]{18}),([a-zA-Z0-9]{18})\b")


def resolve_scratch(alias, work):
    orgs = sf(["org", "list", "--all"], work)["scratchOrgs"]
    found = [
        o
        for o in orgs
        if alias in (o["username"], o.get("alias"))
        and o.get("isScratch")
        and o.get("status") == "Active"
        and not o.get("isExpired")
    ]
    if len(found) != 1:
        raise ValueError("Choose one active disposable scratch org")
    return ["--target-org", found[0]["username"]]


def literals(values):
    return ",".join(f"'{v}'" for v in values)


def phase_snapshot(fixture, ids, work, target):
    spec = fixture.spec
    fields = [spec["field"], *spec["inputs"]]
    rows = query(f"SELECT Id,{','.join(fields)} FROM {spec['object']} WHERE Id IN ({literals(ids)})", work, target)
    records = {}
    for row in rows:
        record = {}
        for field in fields:
            value = row
            for part in field.split("."):
                value = value[part] if value is not None else None
            record[field] = value
        records[row["Id"]] = record
    if len(rows) != len(ids) or records.keys() != set(ids):
        raise ValueError("Salesforce must return each seeded record exactly once")
    return records


def validate(fixture, receipt):
    spec = fixture.spec
    pairs, phases = receipt["pairs"], receipt["snapshots"]
    if (fixture.family, fixture.provenance()) != (receipt["family"], receipt["source_sha256"]):
        raise ValueError("Release capture belongs to different Salesforce source")
    if pairs.keys() != PROBES.keys() or any(pair.keys() != {"target", "neighbor"} for pair in pairs.values()):
        raise ValueError("Each source and defect needs a target and neighboring record")
    ids = {record for pair in pairs.values() for record in pair.values()}
    if len(ids) != 2 * len(PROBES) or not all(ID.fullmatch(i) for i in ids):
        raise ValueError("Every probe needs its own fresh Salesforce IDs")
    if phases.keys() != {"before", "preview", "after", "repeat"} or any(
        rows.keys() != ids for rows in phases.values()
    ):
        raise ValueError("Each committed phase must query the same twelve records")
    before = {spec["field"]: spec["initial"], **spec["inputs"]}
    if any(row != before for row in phases["before"].values()) or phases["preview"] != phases["before"]:
        raise ValueError("Seeded evidence or read-only preview differs from the expected records")
    for probe, (version, changed) in PROBES.items():
        for role, record in pairs[probe].items():
            expected_value = spec[version] if role in changed else spec["initial"]
            after = phases["after"][record]
            if after.keys() != before.keys() or after[spec["field"]] != expected_value:
                raise ValueError(f"Unexpected persisted {fixture.family}/{probe}/{role}: {after}")
            if role not in changed and after != phases["before"][record]:
                raise ValueError(f"Unexpected change on the untouched {fixture.family}/{probe}/{role}")
    if phases["repeat"] != phases["after"]:
        raise ValueError("Repeated identical dispatch changed the observed state")


def capture(fixture, target, work):
    listing = literals(PROBES)
    seed = (
        f"for (String probe : new List<String>{{{listing}}}) {{\n"
        + "Boolean selectedFirst = probe.startsWith('current');\n"
        + fixture.seed
        + "\nSystem.debug('RB_RELEASE_PAIR=' + probe + ',' + targetId + ',' + neighborId);\n}"
    )
    pairs = {name: {"target": t, "neighbor": n} for name, t, n in PAIR.findall(execute(seed, work, target))}
    ids = [record for pair in pairs.values() for record in pair.values()]
    if pairs.keys() != PROBES.keys() or len(set(ids)) != 2 * len(PROBES):
        raise ValueError("Salesforce did not identify all fresh fixture pairs")
    phases = {"before": phase_snapshot(fixture, ids, work, target)}
    execute("for (Id selectedId : new List<Id>{" + literals(ids) + "}) {\n" + fixture.preview + "\n}", work, target)
    phases["preview"] = phase_snapshot(fixture, ids, work, target)
    blocks = []
    for version in VERSIONS:
        chosen = [pairs[name][role] for name, (v, roles) in PROBES.items() if v == version for role in roles]
        blocks.append(
            "for (Id selectedId : new List<Id>{" + literals(chosen) + "}) {\n" + fixture.sources[version] + "\n}"
        )
    for phase in ("after", "repeat"):
        execute("\n".join(blocks), work, target)
        phases[phase] = phase_snapshot(fixture, ids, work, target)
    receipt = {"family": fixture.family, "source_sha256": fixture.provenance(), "pairs": pairs, "snapshots": phases}
    validate(fixture, receipt)
    return receipt


def load(fixture):
    receipt = json.loads((HERE / "observations" / (fixture.family + ".json")).read_text())
    validate(fixture, receipt)
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_alias")
    parser.add_argument("output", type=Path)
    parser.add_argument("families", nargs="+", choices=(*TRAIN, *DEVELOPMENT))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        target = resolve_scratch(args.scratch_alias, work)
        for family in args.families:
            path = args.output / (family + ".json")
            if path.exists():
                parser.error(f"Choose a fresh output for {family}")
            measured = capture(Fixture(family), target, work)
            with path.open("x") as stream:
                stream.write(json.dumps(measured, indent=2, sort_keys=True) + "\n")
            sys.stderr.write(f"{family}: six pairs queried before, after preview, after write and after repeat\n")
