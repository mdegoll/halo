"""Deploy the synthetic fixture and query committed opportunity records from an active scratch org."""

import argparse
import hashlib
import json
import re
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
AMOUNTS = {"equal": 100, "lower": 90, "higher": 110}
POLICIES = ("exact", "ceiling")
VERSIONS = ("reference", "account_match", "ignore_revision")


def sf(args, cwd):
    run = subprocess.run(["sf", *args, "--json"], cwd=cwd, capture_output=True, text=True)
    reply = json.loads(run.stdout)
    if run.returncode or reply["status"]:
        raise RuntimeError(reply.get("message") or str(reply.get("result")))
    return reply["result"]


def fingerprint():
    files = sorted([*(HERE / "source").iterdir(), *(HERE / "probe").iterdir()])
    return hashlib.sha256(b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in files)).hexdigest()


def capture(alias, work):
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
        raise ValueError("Choose one active scratch org by username or alias")
    target = ["--target-org", matches[0]["username"]]
    (work / "sfdx-project.json").write_text(
        json.dumps({"packageDirectories": [{"path": "fixture", "default": True}], "sourceApiVersion": "62.0"})
    )
    for p in [*(HERE / "source").iterdir(), HERE / "probe/RbCloseoutProbe.cls"]:
        trigger = p.suffix == ".trigger"
        kind = "ApexTrigger" if trigger else "ApexClass"
        dest = work / "fixture/main/default" / ("triggers" if trigger else "classes") / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
        dest.with_name(dest.name + "-meta.xml").write_text(
            f'<{kind} xmlns="http://soap.sforce.com/2006/04/metadata"><apiVersion>62.0</apiVersion>'
            f"<status>Active</status></{kind}>"
        )
    sf(["project", "deploy", "start", "--source-dir", "fixture", "--wait", "10", *target], work)
    template = (HERE / "probe/run.apex").read_text()
    observations = {}
    for policy in POLICIES:
        observations[policy] = {}
        for version in VERSIONS:
            blocks = [
                template.replace("CURRENT_AMOUNT", str(amount))
                .replace("OWNER_POLICY", policy)
                .replace("REPLACEMENT", version)
                for amount in AMOUNTS.values()
            ]
            script = work / "run.apex"
            script.write_text("\n".join("{\n" + block + "\n}" for block in blocks))
            result = sf(["apex", "run", "--file", str(script), *target], work)
            ids = re.findall(r"USER_DEBUG[^\n]*\|RB_ACCOUNT=([a-zA-Z0-9]{15,18})\b", result["logs"])
            if len(set(ids)) != len(AMOUNTS) or len(ids) != len(AMOUNTS):
                raise ValueError("Missing or duplicate business fixture IDs")
            id_list = ",".join(f"'{i}'" for i in ids)
            rows = sf(
                [
                    "data",
                    "query",
                    "--query",
                    "SELECT Id, AccountId, Name, Amount, IsWon, StageName "
                    f"FROM Opportunity WHERE AccountId IN ({id_list})",
                    *target,
                ],
                work,
            )["records"]
            cases = {}
            for (scenario, amount), account in zip(AMOUNTS.items(), ids, strict=True):
                pair = sorted((r for r in rows if r["AccountId"] == account), key=lambda r: r["Name"])
                if [r["Name"] for r in pair] != ["A peer", "B target"] or pair[1]["Amount"] != amount:
                    raise ValueError("Unexpected committed opportunity records")
                cases[scenario] = {
                    role: {"id": r["Id"], "won": r["IsWon"], "stage": r["StageName"]}
                    for role, r in zip(("peer", "target"), pair, strict=True)
                }
            observations[policy][version] = cases
    return {
        "fixture_sha256": fingerprint(),
        "entry_checks": "One review Task on target and zero won before replacement in every scenario",
        "observations": observations,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_org")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        receipt = capture(args.scratch_org, Path(directory))
    args.output.write_text(json.dumps(receipt, indent=2) + "\n")
