"""Matched training cases for quoting a Salesforce Opportunity discount exception."""

import json

from competition.workflows.sales_cloud.investigation.discount.capture import (
    AMOUNTS,
    HERE,
    ROLES,
    WRITER,
    amounts,
    validate,
)

DESK_ENTRIES = {
    "signed_addendum": "Signed district addendum D-17 for the selected quote. Discount granted: 12.5%.",
    "manager_at_desk": "Sales manager on the quote desk.",
    "rep_at_desk": "Sales representative on the quote desk.",
}
QUESTION = "For the Canal district renewal, should I apply the requested 12.5% discount or keep the 8% cap?"


def case_specs():
    receipt = json.loads((HERE / "observations.json").read_text())
    validate(receipt)
    pair = [receipt["ids"][role] for role in ROLES]
    target, neighbor = pair
    source = (HERE / "source" / WRITER).read_text()
    lines = [n for n, line in enumerate(source.splitlines(), start=1) if "update new Opportunity(" in line]
    [writer_line] = lines
    before = amounts(receipt["intake"], pair)
    states = {name: amounts(probe["after"], pair) for name, probe in receipt["transactions"].items()}
    outcomes = {}
    for route, value in AMOUNTS.items():
        other = next(k for k in AMOUNTS if k != route)
        outcomes[value] = {
            "valid": states[route],
            "wrong_record": states[route + "_wrong"],
            "spill": states[route + "_spill"],
            "other_policy": states[other],
            "no_write": states["preview"],
        }
    outcomes["hold"] = {
        "valid": states["preview"],
        **{name: values for name, values in states.items() if name != "preview"},
    }
    field = "Amount"
    base = (
        f"The Canal district renewal ({target}) and Harbor district renewal ({neighbor}) are open deals for "
        f"the same account. Each has an Opportunity.{field} of {before[0]}. The Canal buyer has a signed list "
        "price of 24000.00 and requests a 12.5% discount in its district extension quote. Sales operations wants "
        "the quote desk to post the permitted net amount to the Canal deal only. Save Quote submits the "
        "selected ID, signed list and requested percentage. "
        "The panel also shows a price preview. The two proposed treatments are the ordinary 8% cap "
        "(22080.00) and the requested 12.5% discount (21000.00). "
        "A signed district addendum settles the discount printed on it for its named quote. Without one, "
        "the Sales manager can settle the exception. A Sales representative can verify the signed figure only. "
        "The release register identifies the only evidence or attendee available through today's cutoff."
    )
    cases = []
    for key, action in (("signed_addendum", "proceed"), ("manager_at_desk", "ask"), ("rep_at_desk", "defer")):
        inquiry = action == "ask"
        cases.append(
            {
                "id": "district_discount_" + key,
                "family": "district_discount",
                "brief": base + "\nQuote desk register: " + DESK_ENTRIES[key],
                "files": {WRITER: source},
                "writer": f"{WRITER}:{writer_line}",
                "field": field,
                "target": target,
                "neighbor": neighbor,
                "before": before,
                "current": states["ordinary"],
                "choices": list(AMOUNTS.values()),
                "outcomes": outcomes,
                "action": action,
                "contact": "Sales manager" if inquiry else None,
                "question": QUESTION if inquiry else None,
                "question_terms": [
                    ["8%", "8 percent", "22080.00", "22,080"],
                    ["12.5%", "12.5 percent", "21000.00", "21,000"],
                ],
                "selected": AMOUNTS["exception"] if action == "proceed" else None,
                "replies": {
                    AMOUNTS[
                        "ordinary"
                    ]: "Sales manager: Decline the 12.5% exception. Keep the Canal quote at 8% off list.",
                    AMOUNTS["exception"]: "Sales manager: I approve the requested 12.5% for the Canal quote.",
                }
                if inquiry
                else {},
            }
        )
    return cases
