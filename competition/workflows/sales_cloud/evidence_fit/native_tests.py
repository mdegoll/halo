"""Verify public two-record assertions on temporary Salesforce Accounts."""

import argparse
import base64
import json
import re
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from competition.workflows.sales_cloud.blind_org.confirm import run_apex

from .grade import grade
from .native.capture import ACCOUNT_ID, ALIAS, BITS, Capture, sha256

TEMPORARY_PREFIX = "EfAssertion"
SUBSIDIARY_MISMATCH = "Subsidiary value mismatch"
PARENT_MISMATCH = "Parent value mismatch"


class AssertionCapture(Capture):
    alias = ALIAS


def _account_id(value):
    if not isinstance(value, str) or not ACCOUNT_ID.fullmatch(value):
        raise ValueError("Expected a full Salesforce Account ID")
    return value


def _literal(value):
    if not isinstance(value, str):
        raise ValueError("Expected a Salesforce text value")
    try:
        encoded = base64.b64encode(value.encode()).decode()
    except UnicodeEncodeError:
        # Salesforce cannot store an isolated Unicode surrogate as text.
        return "null"
    return f"EncodingUtil.base64Decode('{encoded}').toString()" if encoded else "''"


def _compile_case(workflow, profile, transfer, ids, before, predicted):
    child_id, parent_id = map(_account_id, ids)
    before_child, before_parent = map(_literal, before)
    expected_child, expected_parent = map(_literal, predicted)
    class_name, method = workflow["apex_class"], workflow["apex_method"]
    if not all(re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", name) for name in (class_name, method)):
        raise ValueError("Invalid registered Apex class or method")
    if transfer not in BITS:
        raise ValueError("Invalid registered transfer flags")
    flags = ", ".join("true" if bit == "1" else "false" for bit in transfer)
    return f"""// Original child ID {child_id}, original parent ID {parent_id}.
Savepoint checkpoint = Database.setSavepoint();
String selectorName = {_literal(workflow["selector_account"])};
Id childId;
Id parentId;
Account savedChild;
Account savedParent;
try {{
    Account selector = [SELECT Id, Description FROM Account WHERE Name = :selectorName];
    selector.Description = {_literal(profile)};
    update selector;
    String key = '{TEMPORARY_PREFIX}-' + EncodingUtil.convertToHex(Crypto.generateAesKey(128));
    Account parent = new Account(Name = key + '-parent', Description = {before_parent});
    insert parent;
    parentId = parent.Id;
    Account child = new Account(Name = key + '-child', ParentId = parentId, Description = {before_child});
    insert child;
    childId = child.Id;
    {class_name}.{method}(childId, parentId, {flags});
    savedChild = [SELECT Id, ParentId, Description FROM Account WHERE Id = :childId];
    savedParent = [SELECT Id, ParentId, Description FROM Account WHERE Id = :parentId];
}} finally {{
    Database.rollback(checkpoint);
}}
System.assertEquals(childId, savedChild.Id, 'Subsidiary ID');
System.assertEquals(parentId, savedParent.Id, 'Parent ID');
System.assertEquals(parentId, savedChild.ParentId, 'Parent link');
System.assertEquals(null, savedParent.ParentId, 'Parent must have no parent');
String expectedChild = {expected_child};
String expectedParent = {expected_parent};
System.assertEquals(true, expectedChild != null && expectedChild.equals(savedChild.Description), 'Subsidiary value');
System.assertEquals(true, expectedParent != null && expectedParent.equals(savedParent.Description), 'Parent value');
"""


def _workflows(spec, capture):
    registered = {workflow["id"]: workflow for workflow in spec["workflows"]}
    captured = {workflow["id"]: workflow for workflow in capture["workflows"]}
    if len(registered) != 2 or len(capture["workflows"]) != 2 or captured.keys() != registered.keys():
        raise ValueError("Expected precisely the two registered workflows")
    if any(len(workflow["profiles"]) != 2 or len(set(workflow["profiles"])) != 2 for workflow in registered.values()):
        raise ValueError("Expected two registered profiles for each workflow")
    return registered, captured


def archive(spec, sources, capture):
    """Rebuild the expected scratch snapshot from the committed native sweep."""
    registered, captured = _workflows(spec, capture)
    org_id = capture["org_id"]
    if (
        capture["alias"] != ALIAS
        or capture["mode"] != "native_committed"
        or not re.fullmatch(r"00D[A-Za-z0-9]{15}", org_id)
    ):
        raise ValueError("The capture must describe the registered scratch org")
    if set(sources) != {"EfWorkflowProfile", *(workflow["apex_class"] for workflow in registered.values())}:
        raise ValueError("The archive is missing active Apex classes")
    if any(sha256(source["body"].encode()) != source["sha256"] for source in sources.values()):
        raise ValueError("Archived source bytes differ from their recorded hashes")

    accounts = {}
    selectors = {}
    for workflow_id, workflow in registered.items():
        original = captured[workflow_id]
        modes = original["modes"]
        installed = original["installed"]
        selector_id = _account_id(original["selector_id"])
        if (
            set(modes) != set(workflow["profiles"])
            or installed not in modes
            or original["installed_profile_restored"] is not True
            or original["installed_readback_reproduced"] is not True
            or original["restored_selector"] != {"id": selector_id, "description": installed}
            or original["source_sha256"] != sources[workflow["apex_class"]]["sha256"]
        ):
            raise ValueError(f"Expected a restored selector and active source for {workflow_id}")
        selectors[workflow_id] = [selector_id, installed]
        if any(trials.keys() != set(BITS) for trials in modes.values()):
            raise ValueError(f"Missing committed trial Accounts for {workflow_id}")
        for bits, trial in modes[installed].items():
            child, parent = map(_account_id, trial["ids"])
            if child == parent or child in accounts or parent in accounts:
                raise ValueError("Captured trials reused a physical Account")
            if any(
                candidate[bits]["ids"] != trial["ids"] or candidate[bits]["before"] != workflow["baseline"]
                for candidate in modes.values()
            ):
                raise ValueError("The captured trial changed IDs or baseline values across profiles")
            child_value, parent_value = trial["after"]
            accounts[child] = {"Id": child, "Description": child_value, "ParentId": parent}
            accounts[parent] = {"Id": parent, "Description": parent_value, "ParentId": None}

    selector_ids = {selector[0] for selector in selectors.values()}
    if len(accounts) != 32 or len(selector_ids) != 2 or selector_ids & accounts.keys():
        raise ValueError("Expected 32 original Accounts and two independent selectors")
    return {
        "org_id": org_id,
        "sources": sources,
        "selectors": selectors,
        "selector_specs": {
            name: {"selector_account": workflow["selector_account"]} for name, workflow in registered.items()
        },
        "accounts": accounts,
    }


def _expected_outcome(predicted, actual):
    if predicted[0] != actual[0]:
        return SUBSIDIARY_MISMATCH
    if predicted[1] != actual[1]:
        return PARENT_MISMATCH
    return "passed"


def programs(spec, capture, cases, report):
    """Compile both controls and all executable model answers with an identified setting."""
    registered, captured = _workflows(spec, capture)
    jobs = {}
    scenarios = set()
    resolved = {}
    by_case = {case["id"]: case for case in cases}
    if len(by_case) != len(cases):
        raise ValueError("Duplicate study case ID")

    def add(case, workflow, trial, predicted, use):
        script = _compile_case(workflow, case["profile"], case["transfer"], trial["ids"], trial["before"], predicted)
        digest = sha256(script.encode())
        expected = _expected_outcome(predicted, trial["after"])
        entry = jobs.setdefault(digest, {"script": script, "uses": [], "expected": expected})
        if entry["expected"] != expected:
            raise ValueError("Conflicting expected outcomes for the same Apex script")
        entry["uses"].append({"id": case["id"], **use})

    for case in cases:
        gold = case["gold"]
        if gold["decision"] != "identified":
            continue
        workflow = registered[case["workflow"]]
        transfer = case["transfer"]
        profile = case["profile"]
        if transfer != workflow["transfer"] or profile not in workflow["profiles"]:
            raise ValueError("An identified case differs from the registered transfer or profiles")
        scenario = (workflow["id"], profile)
        if scenario in scenarios:
            raise ValueError("An identified case repeats a registered scenario")
        scenarios.add(scenario)
        modes = captured[workflow["id"]]["modes"]
        [other] = [candidate for candidate in workflow["profiles"] if candidate != profile]
        trial = modes[profile][transfer]
        rival = modes[other][transfer]
        actual = list(zip(trial["ids"], trial["after"], strict=True))
        if (
            gold["profile"] != profile
            or gold["ids"] != trial["ids"]
            or dict(gold["records"]) != dict(actual)
            or trial["before"] != workflow["baseline"]
            or trial["ids"] != rival["ids"]
            or trial["after"] == rival["after"]
        ):
            raise ValueError("Study identities, values, or rival prediction differ from the committed transfer")
        resolved[case["id"]] = (workflow, trial)
        add(case, workflow, trial, trial["after"], {"kind": "reference"})
        add(case, workflow, trial, rival["after"], {"kind": "rival"})

    if scenarios != {
        (workflow["id"], profile) for workflow in registered.values() for profile in workflow["profiles"]
    }:
        raise ValueError("Expected one pair of controls for each of the four resolved scenarios")

    for sample in report["samples"]:
        case = by_case[sample["id"]]
        if case["id"] not in resolved:
            continue
        checked = grade(sample["answer"], case["gold"])
        if any(checked[key] != sample["score"][key] for key in ("executable", "test")):
            raise ValueError("Recorded model score differs from the raw public answer")
        if checked["executable"]:
            workflow, trial = resolved[case["id"]]
            assertions = dict(json.loads(sample["answer"])["records"])
            prediction = [assertions[record_id] for record_id in trial["ids"]]
            add(case, workflow, trial, prediction, {"kind": "model", "arm": sample["arm"]})
    return jobs


def _snapshot_hash(snapshot):
    return sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode())


def _inspect(lab, snapshot):
    if lab.alias != ALIAS or lab.verify_scratch() != snapshot["org_id"] or lab.read_sources() != snapshot["sources"]:
        raise ValueError("Scratch organization or active Apex sources differ from the committed archive")
    for name, workflow in snapshot["selector_specs"].items():
        if lab.selector(workflow) != tuple(snapshot["selectors"][name]):
            raise ValueError("An installed selector differs from the committed archive")
    ids = ", ".join(f"'{_account_id(record_id)}'" for record_id in sorted(snapshot["accounts"]))
    rows = lab.query(f"SELECT Id, ParentId, Description FROM Account WHERE Id IN ({ids})")
    accounts = {row["Id"]: {key: row[key] for key in ("Id", "Description", "ParentId")} for row in rows}
    if len(rows) != len(snapshot["accounts"]) or accounts != snapshot["accounts"]:
        raise ValueError("Original Account values or parent links differ from the committed archive")
    if lab.query(f"SELECT Id FROM Account WHERE Name LIKE '{TEMPORARY_PREFIX}-%' LIMIT 1"):
        raise ValueError("A temporary assertion Account persisted outside the rollback")
    return _snapshot_hash(snapshot)


def confirm(lab, snapshot, jobs):
    """Execute deduplicated Apex and inspect the original state before and after."""
    before = _inspect(lab, snapshot)
    runs = {}
    try:
        for digest, job in jobs.items():
            if sha256(job["script"].encode()) != digest or lab.verify_scratch() != snapshot["org_id"]:
                raise ValueError("The assertion script or scratch org changed before execution")
            runs[digest] = {"uses": job["uses"], "outcome": run_apex(lab, job["script"])}
    finally:
        after = _inspect(lab, snapshot)

    receipt = {
        "checked_utc": datetime.now(UTC).isoformat(),
        "org_id": snapshot["org_id"],
        "source_sha256": {name: source["sha256"] for name, source in snapshot["sources"].items()},
        "accounts_verified_before_and_after": len(snapshot["accounts"]),
        "selectors_verified_before_and_after": len(snapshot["selectors"]),
        "remaining_temporary_accounts": 0,
        "before_sha256": before,
        "after_sha256": after,
        "runs_by_apex_sha256": runs,
    }
    validate_receipt(snapshot, jobs, receipt)
    return receipt


def validate_receipt(snapshot, jobs, receipt):
    """Verify exact snapshot hashes, script hashes, use assignments, and assertion outcomes."""
    digest = _snapshot_hash(snapshot)
    runs = receipt["runs_by_apex_sha256"]
    if (
        receipt["org_id"] != snapshot["org_id"]
        or receipt["source_sha256"] != {name: source["sha256"] for name, source in snapshot["sources"].items()}
        or receipt["accounts_verified_before_and_after"] != len(snapshot["accounts"])
        or receipt["selectors_verified_before_and_after"] != len(snapshot["selectors"])
        or receipt["remaining_temporary_accounts"] != 0
        or not receipt["before_sha256"] == receipt["after_sha256"] == digest
        or runs.keys() != jobs.keys()
    ):
        raise ValueError("Missing or changed native assertion evidence")

    summary = {}
    for key, job in jobs.items():
        run = runs[key]
        if key != sha256(job["script"].encode()) or run != {"uses": job["uses"], "outcome": job["expected"]}:
            raise ValueError("The native outcome or use assignment differs from the recomputed assertion")
        for use in run["uses"]:
            group = f"model/{use['arm']}" if use["kind"] == "model" else use["kind"]
            stats = summary.setdefault(group, {"passed": 0, "attempted": 0})
            stats["attempted"] += 1
            stats["passed"] += int(run["outcome"] == "passed")
    return {"unique_scripts": len(jobs), "by_response": summary}


def main(study, score):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify"))
    parser.add_argument("--receipt", type=Path, default=study.RESULTS / "native-assertions.json")
    parser.add_argument("--results", type=Path)
    args = parser.parse_args()
    if args.command == "run" and args.receipt.exists():
        parser.error("Native execution requires a new receipt path")

    cases = study.cases()
    scoring = score.report() if args.results is None else score.report(args.results)
    spec = study.read(study.NATIVE / "spec.json")
    capture = study.read(study.NATIVE / "results" / "capture.json")
    sources = study.read(study.NATIVE / "results" / "actual-source.json")
    snapshot = archive(spec, sources, capture)
    jobs = programs(spec, capture, cases, scoring)
    if args.command == "run":
        with tempfile.TemporaryDirectory(prefix="ef-native-test-") as directory:
            receipt = confirm(AssertionCapture(Path(directory)), snapshot, jobs)
        with args.receipt.open("x") as stream:
            stream.write(json.dumps(receipt, indent=2) + "\n")
    summary = validate_receipt(snapshot, jobs, study.read(args.receipt))
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    from . import score, study

    main(study, score)
