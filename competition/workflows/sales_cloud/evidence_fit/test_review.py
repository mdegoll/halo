"""A held answer cannot produce a candidate test, even if it names real IDs."""

import json

from .review import review
from .score import match
from .study import cases


def test_review_only_accepts_supported_proposals():
    table = cases()
    for row in table:
        messages = row["messages"]
        if row["profile"]:
            supported = json.loads(match(messages))
            supported["records"].reverse()
            assert review(messages, json.dumps(supported)) == "retain_test"
            assert review(messages, "") == "review_proposal"
            supported["records"][0][1] += " stale"
            assert review(messages, json.dumps(supported)) == "review_proposal"
            supported = json.loads(match(messages))
            supported["profile"] = "wrong profile"
            assert review(messages, json.dumps(supported)) == "review_proposal"
        else:
            other = next(c for c in table if c["profile"] and c["workflow"] == row["workflow"])
            proposal = match(other["messages"])
            action = "reconcile_readback" if row["injected"] else "seek_distinguishing_observation"
            assert review(messages, proposal) == review(messages, "") == action
