"""Read committed Salesforce evidence around an acceptance signal in an active scratch org."""

import argparse
import json
import re
import tempfile
from pathlib import Path

from competition.workflows.sales_cloud.capture import sf

SIGNALS = {name: spec[1] for name, spec in json.loads(Path(__file__).with_name("variants.json").read_text()).items()}


def execute(code, work, target):
    path = work / "transaction.apex"
    path.write_text(code)
    return sf(["apex", "run", "--file", str(path), *target], work)["logs"]


def query(soql, work, target):
    return [
        {k: v for k, v in r.items() if k != "attributes"}
        for r in sf(["data", "query", "--query", soql, *target], work)["records"]
    ]


def observe(alias, signal, work):
    scratch = [
        org
        for org in sf(["org", "list", "--all"], work)["scratchOrgs"]
        if alias in (org["username"], org.get("alias"))
        and org.get("isScratch")
        and org.get("status") == "Active"
        and not org.get("isExpired")
    ]
    if len(scratch) != 1:
        raise ValueError("An active scratch org is required")
    target = ["--target-org", scratch[0]["username"]]
    log = execute(
        """
Account acct = new Account(Name='Synthetic order investigation'); insert acct;
List<Opportunity> deals = new List<Opportunity>();
for (String label : new List<String>{'Target','Peer'}) {
    deals.add(new Opportunity(Name=label, AccountId=acct.Id, Amount=100, CloseDate=Date.today(),
        StageName='Negotiation/Review'));
}
insert deals;
System.debug('RB_PAIR=' + deals[0].Id + ',' + deals[1].Id);
""",
        work,
        target,
    )
    match = re.search(r"USER_DEBUG[^\n]*\|RB_PAIR=([A-Za-z0-9]{18}),([A-Za-z0-9]{18})\b", log)
    if not match:
        raise RuntimeError("Could not identify the two seeded opportunities")
    intended, peer = match.groups()
    ids = f"('{intended}','{peer}')"
    snapshots = {}
    for phase, change in [
        ("before", None),
        ("ordinary_edit", "NextStep='Awaiting reply'"),
        ("accepted", f"NextStep='{signal}'"),
        ("later_edit", "Description='Reviewed'"),
    ]:
        if change is not None:
            execute(f"update new Opportunity(Id='{intended}',{change});", work, target)
        deals = query(
            f"SELECT Id,Name,Amount,StageName,IsWon,NextStep FROM Opportunity WHERE Id IN {ids} ORDER BY Id",
            work,
            target,
        )
        tasks = query(
            f"SELECT Id,Subject,WhatId,Status,Priority FROM Task WHERE WhatId IN {ids} ORDER BY Id", work, target
        )
        if len(deals) != 2:
            raise ValueError("Missing target or peer after save")
        snapshots[phase] = {"opportunities": deals, "tasks": tasks}
    return {"target": intended, "peer": peer, "snapshots": snapshots}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch_org")
    parser.add_argument("variant", choices=SIGNALS)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        result = observe(args.scratch_org, SIGNALS[args.variant], Path(tmp))
    args.output.write_text(json.dumps(result, indent=2) + "\n")
