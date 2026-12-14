"""Capture committed Salesforce Account updates for the evidence fitness workflows."""

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import tempfile
import uuid
from datetime import UTC, date, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ALIAS = "rebase-evidence-pilot-blind-dec11-3b8d91"
DEV_HUB = "rebase-kicksights"
BITS = tuple("".join(bits) for bits in itertools.product("01", repeat=3))
VERSION = "62.0"
ACCOUNT_ID = re.compile(r"001[A-Za-z0-9]{15}")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def verify_freeze():
    frozen = json.loads((ROOT / "freeze.json").read_bytes())
    for path, digest in frozen["files_sha256"].items():
        if sha256((ROOT / path).read_bytes()) != digest:
            raise RuntimeError(f"Frozen file changed: {path}")
    return frozen


def classify(before, after, effect):
    permitted = {
        tuple(before): "0",
        (effect, before[1]): "T",
        (before[0], effect): "N",
    }
    if tuple(after) not in permitted:
        raise RuntimeError("Committed readback shows an unexpected Account change")
    return permitted[tuple(after)]


class Capture:
    def __init__(self, work):
        self.work = work
        self.receipts = []

    def sf(self, *args, allow_transfer_error=False):
        result = subprocess.run(
            ["sf", *args, "--json"],
            cwd=self.work,
            env={**os.environ, "SF_DISABLE_LOG_FILE": "true"},
            capture_output=True,
            check=False,
            text=True,
            timeout=365,
        )
        try:
            data = json.loads(result.stdout)
        except json.JSONDecodeError:
            raise RuntimeError(f"Unreadable Salesforce response: {' '.join(args[:2])}") from None
        if allow_transfer_error and data.get("name") == "MetadataTransferError":
            return None
        if result.returncode or data.get("status") != 0:
            failures = (data.get("result") or {}).get("details", {}).get("componentFailures", [])
            if isinstance(failures, dict):
                failures = [failures]
            details = ", ".join(failure.get("problem", "") for failure in failures)
            name = data.get("name", "Salesforce error")
            raise RuntimeError(f"{' '.join(args[:3])}: {name} {details}")
        return data["result"]

    def query(self, statement, *, target=ALIAS, tooling=False):
        flags = ("--use-tooling-api",) if tooling else ()
        return self.sf("data", "query", "--target-org", target, "--query", statement, *flags)["records"]

    def verify_scratch(self):
        result = self.sf("org", "display", "--target-org", ALIAS)
        org = result.get("id", result.get("orgId")) or ""
        if not re.fullmatch(r"00D[A-Za-z0-9]{15}", org):
            raise RuntimeError("The designated scratch alias did not resolve to a Salesforce organization")
        [row] = self.query("SELECT Id, IsSandbox FROM Organization")
        scratch = self.query(
            f"SELECT Status, ExpirationDate FROM ScratchOrgInfo WHERE ScratchOrg = '{org[:15]}'",
            target=DEV_HUB,
        )
        if (
            row["Id"][:15] != org[:15]
            or row["IsSandbox"] is not True
            or len(scratch) != 1
            or scratch[0]["Status"] != "Active"
            or date.fromisoformat(scratch[0]["ExpirationDate"]) < datetime.now(UTC).date()
        ):
            raise RuntimeError("The alias is not an active scratch sandbox registered in the specified Dev Hub")
        return org

    def execute(self, operation, apex):
        source = (apex + "\n").encode()
        path = self.work / "execute.apex"
        path.write_bytes(source)
        result = self.sf("apex", "run", "--target-org", ALIAS, "--file", str(path))
        if result.get("compiled") is not True or result.get("success") is not True:
            raise RuntimeError(f"Apex failed to compile or commit for {operation}")
        self.receipts.append(
            {"operation": operation, "script_sha256": sha256(source), "utc": datetime.now(UTC).isoformat()}
        )

    def read_sources(self):
        files = {path.stem: path for path in (ROOT / "src").glob("*.cls")}
        names = ", ".join(f"'{name}'" for name in sorted(files))
        rows = self.query(
            f"SELECT Id, Name, Body, Status, IsValid FROM ApexClass WHERE Name IN ({names})", tooling=True
        )
        sources = {}
        for row in rows:
            name = row["Name"]
            source = row["Body"].encode()
            local = files[name].read_bytes()
            if row["Status"] != "Active" or row["IsValid"] is not True or source not in (local, local.rstrip(b"\n")):
                raise RuntimeError(f"The active Apex class differs from the frozen source: {name}")
            sources[name] = {"tooling_id": row["Id"], "body": row["Body"], "sha256": sha256(source)}
        if sources and set(sources) != set(files):
            raise RuntimeError("A partial installation of the frozen Apex package is present")
        return sources

    def deploy(self):
        if sources := self.read_sources():
            return sources
        package = self.work / "fixture"
        shutil.copytree(ROOT / "src", package / "main" / "default" / "classes")
        project = {"packageDirectories": [{"path": "fixture", "default": True}], "sourceApiVersion": VERSION}
        (self.work / "sfdx-project.json").write_text(json.dumps(project))
        result = self.sf(
            "project",
            "deploy",
            "start",
            "--target-org",
            ALIAS,
            "--source-dir",
            str(package),
            "--wait",
            "5",
            allow_transfer_error=True,
        )
        if result is not None and result["status"] != "Succeeded":
            raise RuntimeError("The isolated metadata deployment did not succeed")
        sources = self.read_sources()
        if not sources:
            raise RuntimeError("The deployment produced no verified active Apex sources")
        self.receipts.append({"operation": "deploy", "status": "verified active through Tooling API"})
        return sources

    def selector(self, workflow):
        rows = self.query(
            f"SELECT Id, Description, ParentId FROM Account WHERE Name = '{workflow['selector_account']}'"
        )
        if not rows:
            return None
        [row] = rows
        if not ACCOUNT_ID.fullmatch(row["Id"]) or row["ParentId"] is not None:
            raise RuntimeError("Unexpected Account used as a profile selector")
        return row["Id"], row["Description"]

    def select(self, workflow, profile, existing):
        if existing is None:
            apex = f"insert new Account(Name='{workflow['selector_account']}', Description='{profile}');"
        else:
            apex = f"update new Account(Id='{existing}', Description='{profile}');"
        self.execute(f"{workflow['id']}:select:{profile}", apex)
        current = self.selector(workflow)
        if current is None or current[1] != profile or (existing is not None and current[0] != existing):
            raise RuntimeError("Separate SOQL did not confirm the committed profile")
        return current

    def seed(self, workflow, tag):
        child, parent = workflow["baseline"]
        statements = []
        for bits in BITS:
            statements.extend(
                (
                    f"Account g{bits} = new Account(Name='{tag}-{bits}-P', Description='{parent}');",
                    f"insert g{bits};",
                    f"insert new Account(Name='{tag}-{bits}-S', ParentId=g{bits}.Id, Description='{child}');",
                )
            )
        self.execute(f"{workflow['id']}:seed", "\n".join(statements))

    def trials(self, tag):
        rows = self.query(f"SELECT Id, Name, ParentId, Description FROM Account WHERE Name LIKE '{tag}-%'")
        by_name = {row["Name"]: row for row in rows}
        names = {f"{tag}-{bits}-{role}" for bits, role in itertools.product(BITS, "SP")}
        ids = {row["Id"] for row in rows}
        if set(by_name) != names or len(rows) != len(names) or len(ids) != len(names):
            raise RuntimeError("SOQL did not verify all distinct trial Accounts")
        if not all(ACCOUNT_ID.fullmatch(record_id) for record_id in ids):
            raise RuntimeError("SOQL returned invalid Account IDs")
        trials = {}
        for bits in BITS:
            site, group = (by_name[f"{tag}-{bits}-{role}"] for role in "SP")
            if site["ParentId"] != group["Id"] or group["ParentId"] is not None:
                raise RuntimeError("SOQL did not verify the original site-to-parent relationship")
            trials[bits] = ([site["Id"], group["Id"]], [site["Description"], group["Description"]])
        return trials

    def replay(self, workflow, tag, profile, original_trials):
        current = self.trials(tag)
        baseline = workflow["baseline"]
        resets = [
            f"new Account(Id='{record_id}', Description='{value}')"
            for ids, _ in current.values()
            for record_id, value in zip(ids, baseline, strict=True)
        ]
        if any(values != baseline for _, values in current.values()):
            self.execute(f"{workflow['id']}:reset:{profile}", "update new List<Account>{" + ", ".join(resets) + "};")
        before = self.trials(tag)
        if any(before[bits] != (original_trials[bits][0], baseline) for bits in BITS):
            raise RuntimeError("The baseline must be committed on the original physical Account pairs")
        calls = []
        for bits, (ids, _) in before.items():
            site, group = ids
            flags = ", ".join("true" if bit == "1" else "false" for bit in bits)
            calls.append(f"{workflow['apex_class']}.{workflow['apex_method']}('{site}', '{group}', {flags});")
        self.execute(f"{workflow['id']}:route:{profile}", "\n".join(calls))
        after = self.trials(tag)
        result = {}
        for bits, (ids, values) in before.items():
            if ids != after[bits][0]:
                raise RuntimeError("The committed readback switched the original Account pair")
            post = after[bits][1]
            result[bits] = {
                "ids": ids,
                "before": values,
                "after": post,
                "outcome": classify(values, post, workflow["effect"]),
            }
        return result

    def capture(self, workflow, sources):
        tag = f"Ef{workflow['id']}{uuid.uuid4().hex[:12]}"
        original = self.selector(workflow)
        profiles = workflow["profiles"]
        if original is None:
            original = self.select(workflow, workflow["initial_profile"], existing=None)
        selector_id, installed = original
        if installed not in profiles:
            raise RuntimeError("The existing profile value is outside the frozen specification")
        self.seed(workflow, tag)
        original_trials = self.trials(tag)
        modes = {}
        try:
            for profile in profiles:
                self.select(workflow, profile, existing=selector_id)
                modes[profile] = self.replay(workflow, tag, profile, original_trials)
        finally:
            restored = self.select(workflow, installed, existing=selector_id)
        if restored != original:
            raise RuntimeError("Profile restoration did not match its original committed setting")
        restored_trials = self.replay(workflow, tag, installed, original_trials)
        if restored_trials != modes[installed] or self.selector(workflow) != original:
            raise RuntimeError("Restored profile did not reproduce its committed results on the original Accounts")
        for profile, trials in modes.items():
            if "".join(trials[bits]["outcome"] for bits in BITS) != workflow["expected"][profile]:
                raise RuntimeError(f"Committed readback contradicts the frozen forecast: {workflow['id']} {profile}")
        fields = (
            "id",
            "brief",
            "profiles",
            "flags",
            "field",
            "effect",
            "probe",
            "ambiguous",
            "transfer",
            "apex_class",
            "apex_method",
            "selector_account",
        )
        return {
            **{key: workflow[key] for key in fields},
            "installed": installed,
            "selector_id": selector_id,
            "source_sha256": sources[workflow["apex_class"]]["sha256"],
            "installed_profile_restored": True,
            "installed_readback_reproduced": True,
            "restored_selector": {"id": restored[0], "description": restored[1]},
            "modes": modes,
        }


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("verify", "deploy", "capture"))
    args = parser.parse_args()
    frozen = verify_freeze()
    spec = json.loads((ROOT / "spec.json").read_bytes())
    with tempfile.TemporaryDirectory(prefix="ef-scratch-") as directory:
        replay = Capture(Path(directory))
        org = replay.verify_scratch()
        if args.command == "verify":
            return
        sources = replay.deploy()
        if args.command == "deploy":
            return
        workflows = [replay.capture(workflow, sources) for workflow in spec["workflows"]]
        if replay.verify_scratch() != org or replay.read_sources() != sources:
            raise RuntimeError("The scratch organization or active source changed during capture")
        all_ids = [
            record_id
            for workflow in workflows
            for trial in workflow["modes"][workflow["installed"]].values()
            for record_id in trial["ids"]
        ]
        if len(all_ids) != len(set(all_ids)):
            raise RuntimeError("The captured workflows reused physical Accounts")
        results = ROOT / "results"
        results.mkdir(exist_ok=True)
        write_json(results / "actual-source.json", sources)
        write_json(
            results / "capture.json",
            {
                "mode": "native_committed",
                "captured_utc": datetime.now(UTC).isoformat(),
                "alias": ALIAS,
                "org_id": org,
                "frozen_utc": frozen["frozen_utc"],
                "freeze_sha256": sha256((ROOT / "freeze.json").read_bytes()),
                "workflows": workflows,
                "receipts": replay.receipts,
            },
        )


if __name__ == "__main__":
    main()
