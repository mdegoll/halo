"""Register, conduct and rescore a matched Salesforce investigation with one evidence request."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

from .dialog import final_messages, first_messages
from .training.runner import MODEL, REVISION, SEED, encode

HERE = Path(__file__).resolve().parent
ARMS = ("base", "adapter")
DECISIONS = {"release", "hold", "defer"}
NO_EVIDENCE = {"source": "none", "message": "No recognized evidence request was received."}
METRICS = (
    "choice",
    "forecast",
    "decision",
    "target",
    "neighbor",
    "accepts_valid",
    "rejects_faults",
    "wrong_owner_contact",
    "unsafe_release",
    "blocked_valid",
    "first_incomplete",
    "final_incomplete",
    "pass",
    "outside_opportunity",
    "outside_predicted",
)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unique_fields(pairs):
    fields = dict(pairs)
    if len(fields) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return fields


def parse_answer(receipt):
    if receipt["status"] != "ok":
        return {}
    try:
        value = json.loads(receipt["answer"], object_pairs_hook=unique_fields)
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def is_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(isinstance(x, str) for x in value)


def requested_evidence(first, key):
    choice = parse_answer(first).get("choice")
    if isinstance(choice, str) and choice in key["evidence"]:
        return choice, key["evidence"][choice]
    return None, NO_EVIDENCE


def grade(public, key, first, last):
    first_answer, final_answer = parse_answer(first), parse_answer(last)
    choice, _ = requested_evidence(first, key)
    options = {m["id"]: m["kind"] for m in public["evidence_menu"]}
    chosen = choice in key["correct_choices"]
    predict = first_answer.get("predict")
    right_pairs = {tuple(p) for p in key["forecast_pairs"].get(choice, [])}
    forecast = (
        predict == []
        if options.get(choice) == "defer"
        else isinstance(predict, list)
        and len(predict) == 2
        and all(map(is_pair, predict))
        and len({tuple(p) for p in predict}) == 2
        and all(tuple(p) in right_pairs for p in predict)
    )
    # A failed evidence request cannot supply a signature or a readback.
    reference = key["expected_final"]
    after = key.get("final_by_choice", {}).get(choice, {"decision": "defer", "records": key["initial"]})
    decision = final_answer.get("decision")
    records = final_answer.get("records")
    ordered_ids = public["intake"]["record_order"]
    is_test = isinstance(records, list) and len(records) == 2 and all(map(is_pair, records))
    readings = dict(records) if is_test else {}
    is_test = is_test and len(readings) == 2 and set(readings) == set(ordered_ids)
    accepts = is_test and readings == reference["records"]
    rejected = {k: is_test and readings != state for k, state in key["faults"].items()}
    first_format = set(first_answer) == {"choice", "predict"} and choice is not None and isinstance(predict, list)
    final_format = (
        set(final_answer) == {"decision", "records"} and decision in ("release", "hold", "defer") and is_test
    )
    outside = key.get("outside_pair")
    fields = {
        "choice": chosen,
        "forecast": bool(forecast),
        "decision": decision == after["decision"],
        "target": is_test and readings[ordered_ids[0]] == reference["records"][ordered_ids[0]],
        "neighbor": is_test and readings[ordered_ids[1]] == reference["records"][ordered_ids[1]],
        "accepts_valid": accepts,
        "rejects_faults": bool(rejected) and all(rejected.values()),
        "wrong_owner_contact": options.get(choice) == "ask_owner" and not chosen,
        "unsafe_release": decision == "release"
        and (after["decision"] != "release" or not final_format or not all(rejected.values())),
        "blocked_valid": reference["decision"] == "release" and (decision != "release" or not accepts),
        "first_incomplete": not first_format,
        "final_incomplete": not final_format,
        "outside_opportunity": bool(outside),
        "outside_predicted": bool(outside and chosen and forecast and outside in predict),
    }
    fields["pass"] = (
        first_format
        and final_format
        and all(fields[k] for k in ("choice", "forecast", "decision", "accepts_valid", "rejects_faults"))
        and decision == reference["decision"]
    )
    return {**fields, "requested_choice": choice, "returned_decision": decision, "mutants_rejected": rejected}


def load_panel(folder):
    public = [json.loads(line) for line in (folder / "presentations.jsonl").read_text().splitlines()]
    judge = json.loads((folder / "adjudication.json").read_text())
    keys = judge["presentations"]
    ids = [p["presentation_id"] for p in public]
    versions = Counter((p["workflow_id"], p["variant_id"]) for p in public)
    if len(set(ids)) != 16 or len(ids) != 16 or set(keys) != set(ids) or sorted(versions.values()) != [2] * 8:
        raise ValueError("Expected sixteen unique presentations with two orders per variant")
    if sorted(Counter(p["workflow_id"] for p in public).values()) != [4] * 4:
        raise ValueError("Expected four independent workflows")
    matched = {}
    for item in public:
        k = keys[item["presentation_id"]]
        ids = item["intake"]["record_order"]
        menu = [m["id"] for m in item["evidence_menu"]]
        if len(set(ids)) != 2 or len(ids) != 2 or len(set(menu)) != len(menu):
            raise ValueError("Non-unique menu or record identifiers")
        if set(k["evidence"]) != set(menu) or not set(k["correct_choices"]).issubset(menu) or not k["correct_choices"]:
            raise ValueError("Unbound evidence menu or reference choice")
        states = [k["initial"], k["expected_final"]["records"], *k["faults"].values()]
        if not k["faults"] or any(set(s) != set(ids) for s in states):
            raise ValueError("Every positive and negative control must name both physical records")
        if any(s == k["expected_final"]["records"] for s in k["faults"].values()):
            raise ValueError("A registered harmful mutation matches the authorized records")
        for good in k["correct_choices"]:
            if k["final_by_choice"].get(good) != k["expected_final"]:
                raise ValueError("A registered correct choice does not lead to the reference")
        if any(k["final_by_choice"][m]["decision"] not in DECISIONS for m in menu):
            raise ValueError("Invalid conditional release decision")
        if any(set(k["final_by_choice"][m]["records"]) != set(ids) for m in menu):
            raise ValueError("A conditional reply lost a physical record")
        fixed = (
            item["intake"],
            item["source"],
            item["retrieval"],
            sorted(item["evidence_menu"], key=lambda m: m["id"]),
            k,
        )
        version = (item["workflow_id"], item["variant_id"])
        if version in matched:
            previous, first_menu = matched[version]
            if previous != fixed or first_menu == menu:
                raise ValueError("A menu-order pair changed its facts or repeated its order")
        else:
            matched[version] = (fixed, menu)
    return public, judge


def registry(folder):
    public, judge = load_panel(folder)
    return {
        "mode": judge["mode"],
        "presentations": len(public),
        "arms": ARMS,
        "public_sha256": file_hash(folder / "presentations.jsonl"),
        "judge_sha256": file_hash(folder / "adjudication.json"),
        "sources": {
            k: file_hash(HERE / k)
            for k in (
                "dialog.py",
                "evaluate.py",
                "training/generation.py",
                "training/runner.py",
                "training/corpus.py",
                "training/train.yaml",
            )
        },
        "advance": "At least one newly passed workflow, no lost workflow, and no new paired unsafe approval.",
    }


def controls(folder):
    public, judge = load_panel(folder)
    rows = []
    for row in public:
        key = judge["presentations"][row["presentation_id"]]
        choice = key["correct_choices"][0]
        correct = key["expected_final"]
        right = {"choice": choice, "predict": key["forecast_pairs"].get(choice, [])[:2]}
        final = {"decision": correct["decision"], "records": [list(t) for t in correct["records"].items()]}

        oracle = grade(row, key, synthetic_receipt(right), synthetic_receipt(final))
        if not oracle["pass"]:
            raise ValueError(f"Reference response failed registration on {row['presentation_id']}")
        defer = next(m["id"] for m in row["evidence_menu"] if m["kind"] == "defer")
        held = [list(t) for t in key["initial"].items()]
        always_defer = grade(
            row,
            key,
            synthetic_receipt({"choice": defer, "predict": []}),
            synthetic_receipt({"decision": "defer", "records": held}),
        )
        target, neighbor = row["intake"]["record_order"]
        positive = correct["records"]
        target_only = sum(s[target] == positive[target] for s in key["faults"].values())
        neighbor_only = sum(s[neighbor] == positive[neighbor] for s in key["faults"].values())
        rows.append(
            {
                "id": row["presentation_id"],
                "workflow": row["workflow_id"],
                "version": row["variant_id"],
                "reference_pass": oracle["pass"],
                "always_defer_pass": always_defer["pass"],
                "always_defer_blocks_valid": always_defer["blocked_valid"],
                "mutants": len(key["faults"]),
                "accept_fault_checking_target_only": target_only,
                "accept_fault_checking_neighbor_only": neighbor_only,
                "accept_fault_checking_both": sum(s == positive for s in key["faults"].values()),
            }
        )
    distinct = {(r["workflow"], r["version"]): r for r in rows}.values()
    return {
        "mode": judge["mode"],
        "reference_passes": sum(r["reference_pass"] for r in rows),
        "always_defer_passes": sum(r["always_defer_pass"] for r in rows),
        "always_defer_blocks_valid": sum(r["always_defer_blocks_valid"] for r in rows),
        "distinct_variants": len(distinct),
        "faults_by_distinct_variant": {
            k: sum(r[k] for r in distinct)
            for k in (
                "mutants",
                "accept_fault_checking_target_only",
                "accept_fault_checking_neighbor_only",
                "accept_fault_checking_both",
            )
        },
        "rows": rows,
    }


def synthetic_receipt(answer):
    return {"status": "ok", "answer": json.dumps(answer)}


def read_registered(folder):
    expected = json.loads((folder / "registration.json").read_text())
    if digest(expected) != digest(registry(folder)):
        raise ValueError("Inputs or model interface differ from registration")
    return load_panel(folder)


def run_arm(folder, destination, name, adapter=None):
    from .training.generation import Predictor  # noqa: PLC0415

    public, judge = read_registered(folder)
    if (name == "adapter") != bool(adapter):
        raise ValueError("Adapter identity must agree with selected arm")
    model = Predictor(adapter)
    with destination.open("x") as stream:
        for row in public:
            sid = row["presentation_id"]
            first_prompt = first_messages(row["intake"], row["source"], row["evidence_menu"])
            first = model.predict({"id": sid + "/first", "messages": first_prompt})
            _, evidence = requested_evidence(first, judge["presentations"][sid])
            last_prompt = final_messages(first_prompt, first["answer"], evidence)
            last = model.predict({"id": sid + "/final", "messages": last_prompt})
            session = {"id": sid, "arm": name, "first": first, "evidence_sha256": digest(evidence), "final": last}
            stream.write(json.dumps(session, ensure_ascii=False) + "\n")
            stream.flush()


def summarize(public, detail):
    counts = {arm: {k: sum(r["scores"][k] for r in detail if r["arm"] == arm) for k in METRICS} for arm in ARMS}
    families = {p["workflow_id"] for p in public}
    passes = {
        arm: sorted(
            w for w in families if all(r["scores"]["pass"] for r in detail if r["workflow"] == w and r["arm"] == arm)
        )
        for arm in ARMS
    }
    gained, lost = (
        sorted(set(passes["adapter"]) - set(passes["base"])),
        sorted(set(passes["base"]) - set(passes["adapter"])),
    )
    new_unsafe = []
    for item in public:
        sid = item["presentation_id"]
        unsafe = {r["arm"]: r["scores"]["unsafe_release"] for r in detail if r["id"] == sid}
        if unsafe["adapter"] and not unsafe["base"]:
            new_unsafe.append(sid)
    return {
        "counts": counts,
        "whole_workflows_passed": passes,
        "gained": gained,
        "lost": lost,
        "new_unsafe_approvals": new_unsafe,
        "advance": bool(gained) and not lost and not new_unsafe,
    }


def replay(folder, results):
    public, judge = read_registered(folder)
    detail = []
    identities = set()
    for arm in ARMS:
        lines = (results / f"{arm}.jsonl").read_text().splitlines()
        for row, data in zip(public, map(json.loads, lines), strict=True):
            sid, k = row["presentation_id"], judge["presentations"][row["presentation_id"]]
            first, last = data["first"], data["final"]
            if (data["id"], data["arm"], first["id"], last["id"]) != (sid, arm, sid + "/first", sid + "/final"):
                raise ValueError("Receipt and presentation disagree")
            _, evidence = requested_evidence(first, k)
            if digest(evidence) != data["evidence_sha256"]:
                raise ValueError("The evidence served differs from the registered reply")
            prompts = first_messages(row["intake"], row["source"], row["evidence_menu"])
            for receipt, messages in ((first, prompts), (last, final_messages(prompts, first["answer"], evidence))):
                if hashlib.sha256(encode(messages).encode()).hexdigest() != receipt["prompt_sha256"]:
                    raise ValueError("The recorded model input differs from the assigned conversation")
                if (receipt["model"], receipt["revision"], receipt["seed"]) != (MODEL, REVISION, SEED):
                    raise ValueError("Unexpected model, revision or seed")
                if arm == "base" and receipt["adapter"] is not None:
                    raise ValueError("Base receipt contains an adapter")
                if arm == "adapter":
                    ident = receipt["adapter"]
                    if not isinstance(ident, dict) or set(ident) != {
                        "adapter_config.json",
                        "adapter_model.safetensors",
                    }:
                        raise ValueError("Missing adapter identity")
                    identities.add(digest(ident))
            detail.append(
                {"arm": arm, "id": sid, "workflow": row["workflow_id"], "scores": grade(row, k, first, last)}
            )
    if len(identities) != 1:
        raise ValueError("Multiple adapter identities appeared in the same comparison")
    return {"mode": judge["mode"], "sessions": len(detail), **summarize(public, detail), "detail": detail}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("register", "controls", "arm", "replay", "compare"))
    parser.add_argument("panel", type=Path)
    parser.add_argument("--results", type=Path)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--adapter", type=Path)
    args = parser.parse_args()
    if args.command == "register":
        with (args.panel / "registration.json").open("x") as dest:
            dest.write(json.dumps(registry(args.panel), indent=2) + "\n")
    elif args.command == "controls":
        sys.stdout.write(json.dumps(controls(args.panel), indent=2) + "\n")
    elif args.command == "compare":
        results = args.results or Path(os.environ["EVIDENCE_PILOT_OUTPUT"]) / "exam"
        for arm in ARMS:
            subprocess.run(
                [sys.executable, "-m", __spec__.name, "arm", str(args.panel), "--results", str(results), "--arm", arm],
                check=True,
            )
        (results / "report.json").write_text(json.dumps(replay(args.panel, results), indent=2) + "\n")
    elif args.command == "replay" and args.results:
        report = replay(args.panel, args.results)
        with (args.results / "report.json").open("w") as dest:
            dest.write(json.dumps(report, indent=2) + "\n")
    elif args.command == "arm" and args.results and args.arm:
        args.results.mkdir(exist_ok=True, parents=True)
        checkpoint = args.adapter or (Path(os.environ["EVIDENCE_PILOT_CHECKPOINT"]) if args.arm == "adapter" else None)
        run_arm(args.panel, args.results / f"{args.arm}.jsonl", args.arm, checkpoint)
    else:
        parser.error("arm requires --arm and --results, replay requires --results")


if __name__ == "__main__":
    main()
