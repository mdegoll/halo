"""Compare matched Inkling arms on frozen policy decisions and Salesforce record assertions."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

from competition.workflows.responders import _INKLING, _REVISIONS, _local_adapter, load_turn_generator
from competition.workflows.sales_cloud.campaign_attribution import score as campaign
from competition.workflows.sales_cloud.paired import calibrate
from competition.workflows.sales_cloud.policy_cases import panel

STUDY = "campaign_acceptance"


def protocol():
    return {
        "panel": panel.verify_freeze(),
        "grader": panel.digest(Path(__file__).read_bytes()),
        "development": calibrate.verify(),
        "model": _INKLING,
        "revision": _REVISIONS[_INKLING],
        "seeds": list(panel.SEEDS),
    }


def adapter_identity(path):
    directory = _local_adapter(path)
    weights = directory / "adapter_model.safetensors"
    config = directory / "adapter_config.json"
    peft = json.loads(config.read_text())
    if peft["base_model_name_or_path"] != _INKLING or peft.get("revision") not in (None, _REVISIONS[_INKLING]):
        raise ValueError("Adapter configuration conflicts with the pinned Inkling base")
    with weights.open("rb") as f:
        checksum = hashlib.file_digest(f, "sha256").hexdigest()
    return str(directory), {"config": panel.digest(config.read_bytes()), "weights": checksum}


def make_context(development):
    calibration = calibrate.selection(development)
    if calibration["selected"] is None:
        raise ValueError("No allowed budget produced public answers on every development turn")
    return {"protocol": protocol(), "calibration": calibration}


def investigate(name, respond):
    if name != STUDY:
        messages, key = panel.case_packet(panel.CASES[name])
        return panel.grade(respond(messages), key)
    receipt = json.loads((campaign.HERE / "observations.json").read_text())
    return campaign.run(respond, receipt)


def replay(directory, context, adapter, name, seed, generate=None, runtime=None):
    """Replay saved public turns, generating only missing turns when a model is supplied."""
    calls = 0
    statuses = []
    runtimes = []
    limit = context["calibration"]["selected"]

    def respond(messages):
        nonlocal calls
        path = directory / f"{name}-{seed}-{calls}.json"
        calls += 1
        request = {
            "case": name,
            "seed": seed,
            "turn": calls,
            "context": context,
            "adapter": adapter,
            "messages_sha256": panel.digest(json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()),
        }
        if not path.exists() and generate is not None:
            turn = calibrate.sample(generate, messages, seed, limit)
            calibrate.write(path, {"request": request, "runtime": runtime, **turn})
        row = json.loads(path.read_text())
        status = row["status"]
        if (
            row["request"] != request
            or row["sample_seed"] != panel.sample_seed(seed, messages)
            or row["runtime"]["gpu"] != "NVIDIA H200"
            or row["input_tokens"] <= 0
            or not 0 < row["generated_tokens"] <= limit
            or status not in {"limit", "public", "no_public_text"}
            or (status == "public") != bool(row["answer"].strip())
            or (status == "limit" and row["generated_tokens"] != limit)
            or (runtime is not None and row["runtime"] != runtime)
        ):
            raise ValueError(f"Receipt does not match this arm: {path}")
        statuses.append(status)
        runtimes.append(row["runtime"])
        return row["answer"]

    result = investigate(name, respond)
    return result, statuses, runtimes


def arm(directory, context, adapter):
    grounded = {}
    first_steps = {}
    complete = {}
    outcomes = {}
    public = {}
    runtime = None
    for seed in panel.SEEDS:
        for name in (*panel.CASES, STUDY):
            result, statuses, environments = replay(directory, context, adapter, name, seed)
            for environment in environments:
                runtime = runtime or environment
                if runtime != environment:
                    raise ValueError("Generation environment changed within an arm")
            for status in statuses:
                public[status] = public.get(status, 0) + 1
            if name != STUDY:
                grounded[f"{name}/{seed}"] = result["grounded"]
                first_steps[f"{name}/{seed}"] = result
                continue
            complete[str(seed)] = result["complete"]
            for policy, scores in result["owners"].items():
                for version in ("spill", "overwrite", "lookup", "relationship"):
                    votes = scores["accepts"]
                    outcomes[f"{seed}/{policy}/{version}"] = (
                        "unscorable" if votes is None else ("accepted" if votes[version] else "rejected")
                    )
    return {
        "runtime": runtime,
        "public_turns_by_status": public,
        "grounded_decisions": grounded,
        "first_steps": first_steps,
        "complete_campaign": complete,
        "campaign_verdicts": outcomes,
        "campaign_errors": errors(outcomes),
    }


def errors(outcomes):
    total = {
        "defects": 0,
        "missed_defects": 0,
        "unassessed_defects": 0,
        "valid_changes": 0,
        "false_rejections": 0,
        "unassessed_valid_changes": 0,
    }
    for key, value in outcomes.items():
        if key.split("/")[-1] in {"spill", "overwrite"}:
            total["defects"] += 1
            total["missed_defects"] += value == "accepted"
            total["unassessed_defects"] += value == "unscorable"
        else:
            total["valid_changes"] += 1
            total["false_rejections"] += value == "rejected"
            total["unassessed_valid_changes"] += value == "unscorable"
    total["defects_without_detection"] = total["missed_defects"] + total["unassessed_defects"]
    return total


def transitions(before, after):
    if before.keys() != after.keys():
        raise ValueError("Missing matched assessments")
    return {
        "gained": [k for k in before if not before[k] and after[k]],
        "lost": [k for k in before if before[k] and not after[k]],
        "both_pass": [k for k in before if before[k] and after[k]],
        "both_fail": [k for k in before if not before[k] and not after[k]],
    }


def by_workflow(grounded):
    return {name: all(grounded[f"{name}/{s}"] for s in panel.SEEDS) for name in panel.CASES}


def report(base_dir, context, adapter_dir=None, identity=None):
    base = arm(base_dir, context, None)
    data = {
        "decision_workflows": len(panel.CASES),
        "end_to_end_workflows": 1,
        "seeds_per_workflow": len(panel.SEEDS),
        "base": base,
        "paired": None,
    }
    if adapter_dir is not None:
        if identity is None:
            raise ValueError("A paired report requires an identified adapter")
        trained = arm(adapter_dir, context, identity)
        if base["runtime"] != trained["runtime"]:
            raise ValueError("Generation environments differ across arms")
        data["adapter"] = {"identity": identity, **trained}
        data["paired"] = {
            "decisions_by_seed": transitions(base["grounded_decisions"], trained["grounded_decisions"]),
            "decisions_all_seeds_by_workflow": transitions(
                by_workflow(base["grounded_decisions"]), by_workflow(trained["grounded_decisions"])
            ),
            "campaign_by_seed": transitions(base["complete_campaign"], trained["complete_campaign"]),
            "campaign_all_seeds": transitions(
                {STUDY: all(base["complete_campaign"].values())}, {STUDY: all(trained["complete_campaign"].values())}
            ),
        }
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["run", "report"])
    parser.add_argument("development", type=Path)
    parser.add_argument("directory", type=Path, help="Base receipts for report; current arm for run")
    parser.add_argument("--adapter", type=Path, help="Local Halo adapter to identify by weight and config digest")
    parser.add_argument("--trained-receipts", type=Path)
    parser.add_argument("--seeds", nargs="+", choices=panel.SEEDS, type=int, default=panel.SEEDS)
    parser.add_argument("--cases", nargs="+", choices=(*panel.CASES, STUDY), default=(*panel.CASES, STUDY))
    args = parser.parse_args()
    context = make_context(args.development)
    path, identity = adapter_identity(args.adapter) if args.adapter else (None, None)
    if args.mode == "report":
        if bool(identity) != bool(args.trained_receipts):
            parser.error("--adapter and --trained-receipts must be supplied together for a paired report")
        sys.stdout.write(json.dumps(report(args.directory, context, args.trained_receipts, identity), indent=2) + "\n")
        return

    import torch  # noqa: PLC0415
    import transformers  # noqa: PLC0415

    runtime = {
        "gpu": torch.cuda.get_device_name(),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
    }
    if runtime["gpu"] != "NVIDIA H200":
        raise ValueError("Expected one H200")
    generate = load_turn_generator(_INKLING, path)
    for seed in args.seeds:
        for case in args.cases:
            replay(args.directory, context, identity, case, seed, generate, runtime)


if __name__ == "__main__":
    main()
