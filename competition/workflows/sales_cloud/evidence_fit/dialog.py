"""Public evidence format shared across the training and evaluation workflows."""

import json

SYSTEM = (
    "Decide what one recorded transaction establishes about a workflow. Each forecast names a candidate "
    "profile and predicts which record changes for the observation and for a different transfer. T means "
    "only the first record gets the effect, N only the second, 0 neither. Every other value stays as it was."
)
REQUEST = (
    'Return exactly {"decision":"identified|need_evidence|conflict","profile":string or null,"records":array}. '
    "Compare the actual before and after values with BOTH candidate forecasts for the observation. "
    "One match means identified. Name that profile and give both [ID,expected value] pairs for the transfer, "
    "including any preserved values. Two matches mean need_evidence. Zero matches mean conflict. "
    "For either unresolved decision, use null for profile and [] for records."
)


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def messages(packet):
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": compact(packet) + "\n\n" + REQUEST},
    ]


def target(decision, profile, records):
    return compact({"decision": decision, "profile": profile, "records": records})
