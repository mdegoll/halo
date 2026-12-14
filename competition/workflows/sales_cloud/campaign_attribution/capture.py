"""Capture one native campaign workflow and four candidate writers from committed scratch records."""

import argparse
import hashlib
import json
import re
import tempfile
from pathlib import Path

from competition.workflows.sales_cloud.capture import sf

HERE = Path(__file__).resolve().parent
PRIOR = ("blank", "web", "partner")
POLICIES = ("first_touch", "last_touch")
VERSIONS = ("lookup", "relationship", "spill", "overwrite")


def fingerprint():
    paths = sorted((HERE / "source").iterdir()) + [HERE / "probe.apex", HERE / "replacement.apex"]
    return hashlib.sha256(b"".join(p.name.encode() + b"\0" + p.read_bytes() for p in paths)).hexdigest()


def capture(alias, work):
    matches = [
        o
        for o in sf(["org", "list", "--all"], work)["scratchOrgs"]
        if alias in (o.get("alias"), o["username"])
        and o.get("isScratch")
        and o["status"] == "Active"
        and not o.get("isExpired")
    ]
    if len(matches) != 1:
        raise ValueError("An active scratch org is required")
    target = ["--target-org", matches[0]["username"]]
    (work / "sfdx-project.json").write_text(
        json.dumps({"packageDirectories": [{"path": "fixture", "default": True}], "sourceApiVersion": "62.0"})
    )
    for p in (HERE / "source").iterdir():
        trigger = p.suffix == ".trigger"
        dest = work / "fixture/main/default" / ("triggers" if trigger else "classes") / p.name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(p.read_bytes())
        kind = "ApexTrigger" if trigger else "ApexClass"
        dest.with_name(dest.name + "-meta.xml").write_text(
            f'<{kind} xmlns="http://soap.sforce.com/2006/04/metadata"><apiVersion>62.0</apiVersion><status>Active</status></{kind}>'
        )
    sf(["project", "deploy", "start", "--source-dir", "fixture", "--wait", "8", *target], work)
    result = {"fixture": fingerprint(), "replacements": {p: {} for p in POLICIES}}
    for policy, version in [("current", "current"), *((p, v) for p in POLICIES for v in VERSIONS)]:
        script = (HERE / "probe.apex").read_text()
        if version != "current":
            action = (HERE / "replacement.apex").read_text().replace("POLICY", policy).replace("VERSION", version)
            script = script.replace("Inbound call day", "Replacement sandbox").replace(
                "    System.debug", action + "    System.debug"
            )
        path = work / "invoke.apex"
        path.write_text(script)
        logs = sf(["apex", "run", "--file", str(path), *target], work)["logs"]
        pairs = re.findall(r"USER_DEBUG[^\n]*\|RB_MEMBERS=([A-Za-z0-9]{18}),([A-Za-z0-9]{18})", logs)
        if len(pairs) != 3:
            raise RuntimeError("Missing seeded member IDs")
        ids = ",".join(f"'{x}'" for pair in pairs for x in pair)
        rows = sf(
            [
                "data",
                "query",
                "--query",
                f"SELECT Id,ContactId,HasResponded,Contact.LeadSource FROM CampaignMember WHERE Id IN ({ids})",
                *target,
            ],
            work,
        )["records"]
        keyed = {r["Id"]: r for r in rows}
        observed = {}
        for prior, pair in zip(PRIOR, pairs, strict=True):
            observed[prior] = {}
            for role, member in zip(("respondent", "colleague"), pair, strict=True):
                r = keyed[member]
                if r["HasResponded"] != (role == "respondent"):
                    raise ValueError("Response attribution failed")
                observed[prior][role] = {
                    "member": member,
                    "contact": r["ContactId"],
                    "responded": r["HasResponded"],
                    "source": r["Contact"]["LeadSource"],
                }
        if version == "current":
            result["current"] = observed
        else:
            result["replacements"][policy][version] = observed
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("alias")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = capture(args.alias, Path(tmp))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
