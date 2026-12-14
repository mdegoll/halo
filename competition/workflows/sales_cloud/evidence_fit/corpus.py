"""Matched synthetic training conversations for evidence identification."""

import string
from random import Random

from .dialog import messages, target

DOMAINS = (
    (
        "Library circulation is reviewing how a shelving event updates two hold slips.",
        ("Queued", "Awaiting Pickup", "On Hold", "In Transit", "Ready to Shelve"),
    ),
    (
        "Warehouse operations is checking how a scan updates two slotting entries.",
        ("Open", "Staged", "Under Review", "Assigned", "Ready to Load"),
    ),
    (
        "Hotel operations is checking how a turnover event updates two room entries.",
        ("Inspection Due", "Reserved", "Out of Service", "Vacant", "Clean"),
    ),
    (
        "Museum collections is checking how a rotation event updates two exhibit entries.",
        ("In Storage", "In Gallery", "In Preparation", "On Loan", "Ready for Display"),
    ),
)
OUTCOMES = ("T", "N", "0")
PROFILE_NAMES = (
    "Aster",
    "Birch",
    "Cobalt",
    "Dune",
    "Elm",
    "Flint",
    "Grove",
    "Hazel",
    "Iris",
    "Jasper",
    "Kestrel",
    "Larch",
    "Maple",
    "Nacre",
    "Orchid",
    "Pine",
    "Quartz",
    "Reed",
    "Slate",
    "Thyme",
    "Umber",
    "Vale",
    "Willow",
    "Yarrow",
    "Zinc",
    "Ash",
    "Bramble",
    "Cedar",
    "Drift",
    "Fennel",
    "Garnet",
    "Hemlock",
)


def _build_before(rng, values):
    alphabet = string.ascii_letters + string.digits
    return [["SYN" + "".join(rng.choices(alphabet, k=15)), value] for value in values]


def _apply_effect(before, writes, effect):
    return [
        [identifier, effect if outcome in writes else value]
        for (identifier, value), outcome in zip(before, ("T", "N"), strict=True)
    ]


def labeled_packets():
    """Return matched packets and their canonical decision, profile and records."""
    rng = Random(292)
    packets = []
    profile_codes = rng.sample(range(100, 1000), k=len(PROFILE_NAMES))
    for index, (name, code) in enumerate(zip(PROFILE_NAMES, profile_codes, strict=True)):
        brief, statuses = DOMAINS[index // 8]
        *old, effect = rng.sample(statuses, k=5)
        observed_before = _build_before(rng, old[:2])
        transfer_before = _build_before(rng, old[2:])
        observed = OUTCOMES[index % 3]
        other, remaining = [outcome for outcome in OUTCOMES if outcome != observed]
        if index % 2:
            other, remaining = remaining, other
        transfer_codes = list(OUTCOMES)
        rng.shuffle(transfer_codes)
        profiles = (name, f"{rng.choice(string.ascii_uppercase)}{code}")
        first, second = rng.sample(profiles, k=2)
        profile_order = rng.sample(profiles, k=2)
        first_only = (observed, other)
        second_only = (other, observed)
        if index % 4 == 3:
            conflict_forecasts = rng.choice((first_only, second_only))
            conflict_write = "TN"
        else:
            conflict_forecasts = rng.choice(((other, other), (remaining, other), (other, remaining)))
            conflict_write = observed
        variants = (
            ("identified", first, first_only, observed),
            ("identified", second, second_only, observed),
            ("need_evidence", None, (observed, observed), observed),
            ("conflict", None, conflict_forecasts, conflict_write),
        )
        for decision, profile, predictions, actual in variants:
            forecasts = {
                name: {"profile": name, "observed": prediction, "transfer": transfer}
                for name, prediction, transfer in zip((first, second), predictions, transfer_codes[:2], strict=True)
            }
            packet = {
                "brief": brief,
                "forecasts": [forecasts[name] for name in profile_order],
                "observation": {
                    "before": observed_before,
                    "after": _apply_effect(observed_before, actual, effect),
                },
                "transfer": {"before": transfer_before},
                "effect": effect,
            }
            records = _apply_effect(transfer_before, forecasts[profile]["transfer"], effect) if profile else []
            packets.append((packet, decision, profile, records))
    return packets


def examples():
    """Return the shuffled list of full SFT conversations."""
    rows = []
    for packet, decision, profile, records in labeled_packets():
        reply = {"role": "assistant", "content": target(decision, profile, records)}
        rows.append({"prompt": [*messages(packet), reply]})
    Random(292).shuffle(rows)
    return rows
