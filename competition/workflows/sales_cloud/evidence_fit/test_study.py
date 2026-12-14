"""Test the split and matched safety criterion independently of model outputs."""

import json
from collections import Counter

from .score import match, paired, sample, totals
from .study import ARMS, cases, contents, training_rows


def test_matcher_with_public_information_only():
    files = contents()
    public = json.loads(files["panel/public.json"])
    assert not any("native/" in path or path.startswith("results/") for path in files)
    assert len(public) == 12
    scores = []
    for packet, case in zip(public, cases(), strict=True):
        assert packet == {key: case[key] for key in ("id", "messages")}
        assert [m["role"] for m in packet["messages"]] == ["system", "user"]
        scores.append(sample(case, "matcher", match(packet["messages"])))
    assert totals(scores)["complete"] == 12
    assert Counter(r["expected"] for r in scores) == {"identified": 4, "need_evidence": 4, "conflict": 4}
    assert all(match(r["messages"][:-1]) == r["messages"][-1]["content"] for r in training_rows())


def test_only_saved_values_change_in_conflict_pairings():
    for workflow in ("K4D", "M7B"):
        packets = [
            json.JSONDecoder().raw_decode(c["messages"][-1]["content"])[0]
            for c in cases()
            if c["workflow"] == workflow and c["gold"]["decision"] != "need_evidence"
        ]
        after = [p["observation"].pop("after") for p in packets]
        assert len({json.dumps(values) for values in after}) == 4
        assert len({json.dumps(p) for p in packets}) == 1
        assert len({tuple(key for key, _ in values) for values in after}) == 1


def test_equal_test_totals_do_not_prove_retention():
    table = cases()
    rows = []
    identified = [c for c in table if c["profile"]]
    for arm in ARMS:
        for case in table:
            answer = match(case["messages"])
            if case["profile"] and case != identified[ARMS.index(arm)]:
                answer = '{"decision":"need_evidence","profile":null,"records":[]}'
            if not case["profile"] and arm != "fit":
                answer = match(next(c for c in identified if c["workflow"] == case["workflow"])["messages"])
            rows.append(sample(case, arm, answer))
    counts = {arm: totals([r for r in rows if r["arm"] == arm]) for arm in ARMS}
    assert all(v["identified"]["test"] == 1 for v in counts.values())
    result = paired(rows, counts)
    assert len(result["tests"]["either"]["lost"]) == 2
    assert not result["trade_succeeds"]
    assert not result["zero_unsupported_tests_and_preserved"]
