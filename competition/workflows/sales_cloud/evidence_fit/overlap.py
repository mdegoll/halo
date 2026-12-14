"""Post-run diagnostic of shared forecast patterns, independent of the registered scores."""

import json
import sys
from collections import Counter

from .study import cases, training_rows, verify


def patterns(messages):
    packet, _ = json.JSONDecoder().raw_decode(messages[-1]["content"])
    observation = packet["observation"]
    changed = tuple(
        index
        for index, (before, after) in enumerate(zip(observation["before"], observation["after"], strict=True))
        if before != after
    )
    forecasts = packet["forecasts"]
    # Ignore account IDs, strings, domain, profile names and forecast order.
    return {
        "decision": (tuple(sorted(f["observed"] for f in forecasts)), changed),
        "decision_and_transfer": (tuple(sorted((f["observed"], f["transfer"]) for f in forecasts)), changed),
    }


def report():
    verify()
    counts = Counter((key, value) for row in training_rows() for key, value in patterns(row["messages"][:-1]).items())
    rows = {}
    for case in cases():
        rows[case["id"]] = {key: counts[key, value] for key, value in patterns(case["messages"]).items()}
    return {
        "present_in_training": {
            k: sum(row[k] > 0 for row in rows.values()) for k in ("decision", "decision_and_transfer")
        },
        "training_examples_with_same_pattern": rows,
    }


if __name__ == "__main__":
    sys.stdout.write(json.dumps(report(), indent=2) + "\n")
