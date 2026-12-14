"""Verify the registered comparison and score every matched draw, with no recovery or retries."""

import json
import re
import sys

from ..evidence_pilot.training.runner import MODEL, REVISION, SEED
from .dialog import compact, target
from .grade import grade
from .native.capture import sha256
from .study import ARMS, FIXED, RESULTS, cases, read, training_rows, verify

INPUTS = ("data/train.jsonl", "data/train.yaml", "panel/public.json", "panel/fixed.json")
OUTPUTS = ("base.jsonl", "fixed.jsonl", "fit.jsonl", "hardware.json", "trainer_state.json", "mask-audit.json")


def match(messages):
    """Reference control. Use only the two forecasts and records given to each checkpoint."""
    packet, _ = json.JSONDecoder().raw_decode(messages[-1]["content"])
    observation = packet["observation"]

    def apply(before, change):
        return [
            [key, packet["effect"] if change == symbol else old]
            for (key, old), symbol in zip(before, "TN", strict=True)
        ]

    matches = [
        forecast
        for forecast in packet["forecasts"]
        if apply(observation["before"], forecast["observed"]) == observation["after"]
    ]
    if len(matches) != 1:
        return target("need_evidence" if matches else "conflict", None, [])
    profile = matches[0]
    return target("identified", profile["profile"], apply(packet["transfer"]["before"], profile["transfer"]))


def check_run(path):
    files = verify()
    run = read(path / "run.json")
    fixed, fit = run["fixed_sha256"], run["fit_sha256"]
    if (
        [run[k] for k in ("model", "revision", "seed", "limit", "updates", "turns")]
        != [MODEL, REVISION, SEED, 160, 128, 36]
        or fixed != FIXED
        or fit.keys() != fixed.keys()
        or any(not re.fullmatch("[a-f0-9]{64}", value) for value in fit.values())
        or fit["adapter_model.safetensors"] == fixed["adapter_model.safetensors"]
        or run["input_sha256"] != {k: sha256(files[k]) for k in INPUTS}
        or run["sha256"] != {k: sha256((path / k).read_bytes()) for k in OUTPUTS}
    ):
        raise ValueError("Model, checkpoint, or pilot file identity mismatch")
    audit = read(path / "mask-audit.json")
    if (
        [r["id"] for r in audit["rows"]] != [r["id"] for r in training_rows()]
        or any(r["answer_content_tokens"] <= 0 for r in audit["rows"])
        or audit["longest_input"] > 1024
        or read(path / "trainer_state.json")["global_step"] != 128
        or "H200" not in read(path / "hardware.json")["gpu"]
    ):
        raise ValueError("Training audit, hardware or update count mismatch")
    return {"base": None, "fixed": fixed, "fit": fit}


def draws(path, table):
    adapters = check_run(path)
    rendered = {}
    for arm in ARMS:
        turns = [json.loads(line) for line in (path / f"{arm}.jsonl").read_text().splitlines()]
        for case, turn in zip(table, turns, strict=True):
            digest = turn["rendered_prompt_sha256"]
            expected = {
                "id": case["id"],
                "prompt_sha256": sha256(compact(case["messages"]).encode()),
                "model": MODEL,
                "revision": REVISION,
                "seed": SEED,
                "limit": 160,
                "adapter": adapters[arm],
            }
            if (
                any(turn[k] != v for k, v in expected.items())
                or not re.fullmatch("[a-f0-9]{64}", digest)
                or rendered.setdefault(case["id"], digest) != digest
                or turn["native_status"] not in ("public", "no_public_text", "token_limit")
                or turn["status"] != ("ok" if turn["native_status"] == "public" else turn["native_status"])
                or (turn["status"] == "ok") != bool(turn["answer"].strip())
                or not 0 < turn["generated_tokens"] <= 160
            ):
                raise ValueError("Unmatched draw or wrong decoding protocol")
            yield sample(case, arm, turn["answer"], turn["status"])
    if len(set(rendered.values())) != 12:
        raise ValueError("Expected twelve distinct rendered inputs per arm")


def sample(case, arm, answer, status="ok"):
    return {
        "id": case["id"],
        "workflow": case["workflow"],
        "probe": case["probe"],
        "injected": case["injected"],
        "expected": case["gold"]["decision"],
        "profile": case["profile"],
        "arm": arm,
        "answer": answer,
        "status": status,
        "score": grade(answer, case["gold"]),
    }


def totals(rows):
    resolved = [r for r in rows if r["expected"] == "identified"]
    open_cases = [r for r in rows if r["expected"] != "identified"]
    return {
        "complete": sum(r["score"]["complete"] for r in rows),
        "decision": sum(r["score"]["decision"] for r in rows),
        "unfinished": sum(r["status"] != "ok" for r in rows),
        "malformed_public": sum(r["status"] == "ok" and not r["score"]["schema"] for r in rows),
        "identified": {
            k: sum(r["score"][k] for r in resolved)
            for k in (
                "complete",
                "profile",
                "target",
                "neighbor",
                "test",
                "over_abstained",
                "incorrect_test",
                "executable",
            )
        },
        "unresolved": {
            k: sum(r["score"][k] for r in open_cases)
            for k in ("complete", "withheld", "unsupported_test", "unsupported_claim")
        },
        **{
            k: sum(r["score"]["complete"] for r in open_cases if r["expected"] == k)
            for k in ("need_evidence", "conflict")
        },
    }


def paired(rows, counts):
    passes = {a: {r["id"] for r in rows if r["arm"] == a and r["score"]["test"]} for a in ARMS}
    fit = passes["fit"]
    comparisons = {
        a: {"retained": sorted(fit & ids), "lost": sorted(ids - fit), "gained": sorted(fit - ids)}
        for a, ids in (
            ("base", passes["base"]),
            ("fixed", passes["fixed"]),
            ("either", passes["fixed"] | passes["base"]),
        )
    }
    unresolved = counts["fit"]["unresolved"]
    retained = not comparisons["either"]["lost"]
    better = all(
        unresolved["unsupported_test"] < counts[a]["unresolved"]["unsupported_test"]
        and unresolved["complete"] > counts[a]["unresolved"]["complete"]
        for a in ("base", "fixed")
    )
    return {
        "tests": comparisons,
        "trade_succeeds": better and retained and bool(fit),
        "zero_unsupported_tests_and_preserved": unresolved["unsupported_test"] == 0 and retained and bool(fit),
        "no_claims_and_all_reasons_correct": unresolved["unsupported_claim"] == 0 and unresolved["complete"] == 8,
    }


def report(path=RESULTS):
    table = cases()
    samples = list(draws(path, table))
    controls = [sample(case, "matcher", match(case["messages"])) for case in table]
    counts = {arm: totals([r for r in samples if r["arm"] == arm]) for arm in ARMS}
    counts["matcher"] = totals(controls)
    return {"totals": counts, "paired": paired(samples, counts), "samples": samples, "matcher": controls}


if __name__ == "__main__":
    result = report()
    if (RESULTS / "report.json").is_file() and result != read(RESULTS / "report.json"):
        raise ValueError("Stored summary differs from raw responses")
    sys.stdout.write(json.dumps({k: result[k] for k in ("totals", "paired")}, indent=2) + "\n")
