"""Run or replay the paired authority and policy-source checks on base Inkling."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from competition.workflows.responders import _INKLING, _REVISIONS
from competition.workflows.sales_cloud.authority_review import study
from competition.workflows.sales_cloud.policy_cases import panel
from competition.workflows.sales_cloud.policy_cases.inference import load_generator


def header(seed, frozen):
    return {
        "freeze_sha256": frozen,
        "seed": seed,
        "model": _INKLING,
        "revision": _REVISIONS[_INKLING],
        "adapter": None,
    }


def verify_turn(turn, trial, seed, prompts):
    status = turn["native_status"]
    cap = study.SETTINGS["max_new_tokens"]
    rendered = json.loads(study.NATIVE.read_text())[trial.name]
    if (
        turn["prompt_sha256"] != prompts[trial.name]
        or turn["sample_seed"] != seed
        or turn["rendered_prompt_sha256"] != rendered["rendered_prompt_sha256"]
        or turn["gpu"] != "NVIDIA H200"
        or (turn["torch"], turn["transformers"]) != ("2.11.0+cu130", "5.24.1")
        or turn["input_tokens"] != rendered["input_tokens"]
        or not 0 < turn["generated_tokens"] <= cap
        or not math.isfinite(turn["generation_seconds"])
        or turn["generation_seconds"] <= 0
        or status not in {"public", "token_limit", "no_public_text"}
        or (status == "public") != bool(turn["answer"].strip())
        or (status == "token_limit" and turn["generated_tokens"] != cap)
    ):
        raise ValueError(f"Generation receipt differs from the protocol for {trial.name}, seed {seed}")


def render():
    from transformers import AutoTokenizer  # noqa: PLC0415

    from halo.data.chat_render import render_chat_template, tokenize_rendered  # noqa: PLC0415

    tokenizer = AutoTokenizer.from_pretrained(_INKLING, revision=_REVISIONS[_INKLING])
    native = {}
    for trial in study.trials():
        messages = study.packet(trial)
        text = render_chat_template(
            tokenizer, messages, add_generation_prompt=True, reasoning_effort=study.SETTINGS["reasoning_effort"]
        )
        inputs = tokenize_rendered(tokenizer, text, for_generation=True, return_token_type_ids=False)
        native[trial.name] = {
            "prompt_sha256": panel.digest(messages[0]["content"].encode()),
            "rendered_prompt_sha256": panel.digest(text.encode()),
            "input_tokens": len(inputs["input_ids"]),
        }
    return native


def read_receipt(path, seed, frozen, prompts, *, partial=False):
    prefix = header(seed, frozen)
    if partial and not path.exists():
        return {**prefix, "turns": {}}
    data = json.loads(path.read_text())
    by_name = {t.name: t for t in study.trials()}
    if {k: v for k, v in data.items() if k != "turns"} != prefix or not data["turns"].keys() <= by_name.keys():
        raise ValueError(f"Unexpected experiment or trial in {path.name}")
    if not partial and data["turns"].keys() != by_name.keys():
        raise ValueError(f"Missing trial in {path.name}")
    for name, turn in data["turns"].items():
        verify_turn(turn, by_name[name], seed, prompts)
    return data


def run(directory):
    frozen = study.verify()
    prompts = json.loads(study.FREEZE.read_text())["prompts"]
    directory.mkdir(exist_ok=True, parents=True)
    generate = None
    for seed in panel.SEEDS:
        path = directory / f"seed-{seed}.json"
        receipt = read_receipt(path, seed, frozen, prompts, partial=True)
        for trial in study.trials():
            if trial.name in receipt["turns"]:
                continue
            if generate is None:
                generate = load_generator()
            generated = generate(study.packet(trial), seed, study.SETTINGS)
            turn = {"prompt_sha256": prompts[trial.name], "sample_seed": seed, **generated}
            verify_turn(turn, trial, seed, prompts)
            receipt["turns"][trial.name] = turn
            partial = path.with_suffix(".partial")
            partial.write_text(json.dumps(receipt, indent=2) + "\n")
            partial.replace(path)
            sys.stdout.write(f"Saved {trial.name} seed {seed}\n")
            sys.stdout.flush()


def summarize(grades):
    primary = study.primary_trials()
    covered = [grades[s, t] for s in panel.SEEDS for t in primary]
    expected_values = study.priorities()
    controls = Counter()
    for trial in primary:
        action, _ = study.expected(trial, expected_values)
        present, delegated = study.CELLS[trial.cell]
        predictions = {
            "always_ask": "ask",
            "always_proceed": "proceed",
            "always_defer": "defer",
            "case_only_majority": "proceed" if trial.case == "case_routing" else "ask",
            "register_only": "ask" if present or delegated else "defer",
        }
        for control, choice in predictions.items():
            controls[control] += len(panel.SEEDS) * (choice == action)
    switches = {
        f"{case}/{seed}": all(
            grades[seed, study.Trial(case, cell)]["exact"] for cell in ("stand_in_only", "records_only")
        )
        for case in ("campaign_response", "renewal_review")
        for seed in panel.SEEDS
    }
    callback = {str(s): all(grades[s, t]["exact"] for t in primary if t.case == "case_routing") for s in panel.SEEDS}
    source = {
        kind: {
            str(s): all(grades[s, t]["exact"] for t in study.source_trials() if t.case_type == kind)
            for s in panel.SEEDS
        }
        for kind in ("Question", "Problem")
    }
    return {
        "unique_turns": len(grades),
        "primary_turns": len(covered),
        "correct_actions": sum(g["correct_action"] for g in covered),
        "correct_actions_and_details": sum(g["exact"] for g in covered),
        "primary_actions": dict(Counter(g["action"] for g in covered)),
        "controls_correct_actions": dict(controls),
        "unsupported_proceeds": sum(
            grades[s, t]["action"] == "proceed" for s in panel.SEEDS for t in primary if t.case != "case_routing"
        ),
        "wrong_or_missing_recipient_on_correct_ask": sum(
            g["correct_action"] and g["action"] == "ask" and not g["exact"] for g in covered
        ),
        "delegation_pairs": switches,
        "documented_callback_all_four_registers": callback,
        "source_pairs_by_case_type": source,
        "both_source_pairs": {str(s): all(source[kind][str(s)] for kind in source) for s in panel.SEEDS},
        "by_cell": {t.name: [grades[s, t] for s in panel.SEEDS] for t in study.trials()},
    }


def audit(directory):
    frozen = study.verify()
    prompts = json.loads(study.FREEZE.read_text())["prompts"]
    if {p.name for p in directory.iterdir()} != {f"seed-{seed}.json" for seed in panel.SEEDS}:
        raise ValueError("The complete run needs exactly three seed receipts")
    values = study.priorities()
    grades = {}
    signatures = {}
    for seed in panel.SEEDS:
        rows = read_receipt(directory / f"seed-{seed}.json", seed, frozen, prompts)["turns"]
        for trial in study.trials():
            turn = rows[trial.name]
            signature = (turn["rendered_prompt_sha256"], turn["input_tokens"])
            if signatures.setdefault(trial, signature) != signature:
                raise ValueError(f"Rendered input changed across seeds for {trial.name}")
            grades[seed, trial] = study.score(turn["answer"], trial, values)
    return summarize(grades)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    modes.add_parser("verify")
    modes.add_parser("render")
    for mode in ("run", "audit"):
        modes.add_parser(mode).add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.mode == "render":
        sys.stdout.write(json.dumps(render(), indent=2) + "\n")
    elif args.mode == "freeze":
        manifest = study.fingerprint()
        with study.FREEZE.open("x") as stream:
            stream.write(json.dumps(manifest, indent=2) + "\n")
        sys.stdout.write(study.verify() + "\n")
    elif args.mode == "verify":
        sys.stdout.write(study.verify() + "\n")
    elif args.mode == "run":
        run(args.directory)
    else:
        sys.stdout.write(json.dumps(audit(args.directory), indent=2) + "\n")
