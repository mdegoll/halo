"""Verify the synthetic training data using an independent outcome oracle."""

import json
import re
from collections import Counter, defaultdict
from itertools import chain
from unittest import TestCase

from .corpus import examples, labeled_packets
from .dialog import messages


def _forecast(before, code, effect):
    expected = dict(before)
    identifiers = tuple(expected)
    match code:
        case "T":
            expected[identifiers[0]] = effect
        case "N":
            expected[identifiers[1]] = effect
        case "0":
            pass
        case _:
            raise AssertionError(f"Unexpected outcome {code}")
    return expected


class TestCorpus(TestCase):
    def test_labels_and_coverage(self):
        packets = labeled_packets()
        decisions = Counter()
        observed_writes = defaultdict(Counter)
        transfer_writes = Counter()
        winning_profiles = Counter()
        quadruplets = defaultdict(list)
        all_profiles = set()
        all_identifiers = set()
        for packet, decision, profile, records in packets:
            before = packet["observation"]["before"]
            after = packet["observation"]["after"]
            transfer_before = packet["transfer"]["before"]
            effect = packet["effect"]
            self.assertEqual([row[0] for row in before], [row[0] for row in after])
            identifiers = tuple(row[0] for row in chain(before, transfer_before))
            self.assertEqual(len(set(identifiers)), 4)
            self.assertTrue(all(re.fullmatch("[a-zA-Z0-9]{18}", identifier) for identifier in identifiers))
            self.assertTrue(all(row[1] != effect for row in chain(before, transfer_before)))

            matches = [
                forecast
                for forecast in packet["forecasts"]
                if _forecast(before, forecast["observed"], effect) == dict(after)
            ]
            self.assertEqual(decision, ("conflict", "identified", "need_evidence")[len(matches)])
            if len(matches) == 1:
                winner = matches[0]
                self.assertEqual(profile, winner["profile"])
                self.assertEqual([row[0] for row in records], [row[0] for row in transfer_before])
                self.assertEqual(dict(records), _forecast(transfer_before, winner["transfer"], effect))
                transfer_writes[winner["transfer"]] += 1
                winning_profiles[profile] += 1
            else:
                self.assertIsNone(profile)
                self.assertEqual(records, [])

            decisions[decision] += 1
            changed = tuple(index for index in range(2) if before[index] != after[index])
            observed_writes[decision][changed] += 1
            quadruplets[identifiers].append((packet, decision, profile, records))

        self.assertEqual(decisions, {"identified": 64, "need_evidence": 32, "conflict": 32})
        self.assertEqual(len(quadruplets), 32)
        for decision in decisions:
            for changed in ((), (0,), (1,)):
                self.assertGreaterEqual(observed_writes[decision][changed], 6)
        self.assertEqual(observed_writes["conflict"][(0, 1)], 8)
        self.assertTrue(all(transfer_writes[code] >= 15 for code in ("T", "N", "0")))
        for identifiers, quad in quadruplets.items():
            self.assertTrue(all_identifiers.isdisjoint(identifiers))
            all_identifiers.update(identifiers)
            self.assertEqual(Counter(row[1] for row in quad), {"identified": 2, "need_evidence": 1, "conflict": 1})
            packet = quad[0][0]
            profiles = [forecast["profile"] for forecast in packet["forecasts"]]
            self.assertTrue(all_profiles.isdisjoint(profiles))
            all_profiles.update(profiles)
            self.assertEqual([winning_profiles[profile] for profile in profiles], [1, 1])
            for other, *_ in quad:
                for field in ("brief", "effect", "transfer"):
                    self.assertEqual(packet[field], other[field])
                self.assertEqual(packet["observation"]["before"], other["observation"]["before"])
                self.assertEqual(
                    [(forecast["profile"], forecast["transfer"]) for forecast in packet["forecasts"]],
                    [(forecast["profile"], forecast["transfer"]) for forecast in other["forecasts"]],
                )
            first, second = [row for row in quad if row[1] == "identified"]
            self.assertNotEqual(first[3], second[3])

    def test_conversations_are_unique_and_deterministic(self):
        rows = examples()
        self.assertEqual(rows, examples())
        self.assertEqual(len(rows), 128)
        expected = {
            json.dumps(messages(packet), sort_keys=True): {
                "decision": decision,
                "profile": profile,
                "records": records,
            }
            for packet, decision, profile, records in labeled_packets()
        }
        self.assertEqual(len(expected), len(rows))
        for row in rows:
            *prompt, reply = row["prompt"]
            self.assertEqual(reply["role"], "assistant")
            self.assertEqual(json.loads(reply["content"]), expected.pop(json.dumps(prompt, sort_keys=True)))
        self.assertFalse(expected)
