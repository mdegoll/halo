"""Freeze and replay the fitted Inkling adapter against its unwrapped base on the authority study."""

import argparse
import json
import re
import sys
from pathlib import Path

from competition.workflows.sales_cloud.authority_review import evaluate, study
from competition.workflows.sales_cloud.paired import calibrate
from competition.workflows.sales_cloud.paired import evaluate as paired
from competition.workflows.sales_cloud.policy_cases import panel

FREEZE = study.HERE / "companion_freeze.json"
FIT = study.HERE.parent / "paired/pilot/after.json"


def fingerprint():
    fitted = json.loads(FIT.read_text())
    identity = fitted["adapter"]
    base = evaluate.header(panel.SEEDS[0], study.verify())
    config = FIT.parent / "optimizer/adapter_config.json"
    if (
        (fitted["model"], fitted["revision"]) != (base["model"], base["revision"])
        or set(identity) != {"config", "weights"}
        or any(not re.fullmatch(r"[0-9a-f]{64}", value) for value in identity.values())
        or identity["config"] != panel.digest(config.read_bytes())
    ):
        raise ValueError("The fit receipt must identify the study model and the saved adapter configuration")
    sources = (Path(__file__), study.HERE / "engine.py", Path(paired.__file__), Path(calibrate.__file__), FIT, config)
    return {
        "study_freeze_sha256": base["freeze_sha256"],
        "adapter": identity,
        "seeds": list(panel.SEEDS),
        "files": {str(p.relative_to(panel.ROOT)): panel.digest(p.read_bytes()) for p in sources},
        "order": ["base", "trained"],
        "primary": ["correct_action", "exact", "delegation_pairs", "documented_callback_all_four_registers"],
        "secondary": ["source_pairs_by_case_type", "both_source_pairs"],
    }


def verify():
    frozen = FREEZE.read_bytes()
    protocol = fingerprint()
    if json.loads(frozen) != protocol:
        raise ValueError("The companion study differs from its freeze")
    return {
        "companion_sha256": panel.digest(frozen),
        "study_sha256": protocol["study_freeze_sha256"],
        "adapter": protocol["adapter"],
    }


def _read(path, seed, protocol, prompts, arm, *, partial=False):
    frozen = protocol["study_sha256"]
    if arm == "base":
        return evaluate.read_receipt(path, seed, frozen, prompts, partial=partial)
    header = {
        **evaluate.header(seed, frozen),
        "adapter": protocol["adapter"],
        "companion_sha256": protocol["companion_sha256"],
    }
    if partial and not path.exists():
        return {**header, "turns": {}}
    receipt = json.loads(path.read_text())
    trials = {t.name: t for t in study.trials()}
    turns = receipt["turns"]
    if {k: v for k, v in receipt.items() if k != "turns"} != header or not turns.keys() <= trials.keys():
        raise ValueError(f"Trained receipt has the wrong checkpoint, experiment, seed or trials: {path.name}")
    if not partial and turns.keys() != trials.keys():
        raise ValueError(f"Missing trained trials in {path.name}")
    for name, turn in turns.items():
        evaluate.verify_turn(turn, trials[name], seed, prompts)
    return receipt


def _check_protocol(directory, protocol, *, start=False):
    stamp = directory / "protocol.json"
    if start and not stamp.exists():
        if any((directory / arm).exists() for arm in ("base", "trained")):
            raise ValueError("Pairing requires a fresh output or a directory from this companion protocol")
        calibrate.write(stamp, protocol)
    if json.loads(stamp.read_text()) != protocol:
        raise ValueError("Output belongs to a different companion protocol or checkpoint")


def run(directory, adapter, *, model_factory=None):
    protocol = verify()
    path, identity = paired.adapter_identity(adapter)
    if identity != protocol["adapter"]:
        raise ValueError("The supplied checkpoint differs from the fit receipt pinned before comparison")
    _check_protocol(directory, protocol, start=True)
    prompts = json.loads(study.FREEZE.read_text())["prompts"]
    model = None
    attached = False
    for arm in ("base", "trained"):
        for seed in panel.SEEDS:
            output = directory / arm / f"seed-{seed}.json"
            receipt = _read(output, seed, protocol, prompts, arm, partial=True)
            for trial in study.trials():
                if trial.name in receipt["turns"]:
                    continue
                if model is None:
                    if model_factory is None:
                        from competition.workflows.sales_cloud.authority_review.engine import Arms  # noqa: PLC0415

                        model_factory = Arms
                    model = model_factory(Path(path))
                if arm == "trained" and not attached:
                    model.attach()
                    attached = True
                turn = model.generate(study.packet(trial), seed, study.SETTINGS)
                turn.update(prompt_sha256=prompts[trial.name], sample_seed=seed)
                evaluate.verify_turn(turn, trial, seed, prompts)
                receipt["turns"][trial.name] = turn
                calibrate.write(output, receipt)
                sys.stdout.write(f"Saved {arm} {trial.name} seed {seed}\n")
                sys.stdout.flush()


def differences(before, after):
    def primary(summary, key):
        return {
            f"{t.name}/{seed}": grade[key]
            for t in study.primary_trials()
            for seed, grade in zip(panel.SEEDS, summary["by_cell"][t.name], strict=True)
        }

    outcomes = {
        metric: paired.transitions(primary(before, metric), primary(after, metric))
        for metric in ("correct_action", "exact")
    }
    for metric in ("delegation_pairs", "documented_callback_all_four_registers", "both_source_pairs"):
        outcomes[metric] = paired.transitions(before[metric], after[metric])
    outcomes["source_pairs_by_case_type"] = {
        kind: paired.transitions(before["source_pairs_by_case_type"][kind], after["source_pairs_by_case_type"][kind])
        for kind in before["source_pairs_by_case_type"]
    }
    return outcomes


def audit(directory):
    protocol = verify()
    _check_protocol(directory, protocol)
    base = evaluate.audit(directory / "base")
    trained = directory / "trained"
    if {p.name for p in trained.iterdir()} != {f"seed-{s}.json" for s in panel.SEEDS}:
        raise ValueError("Expected exactly three trained seed receipts")
    prompts = json.loads(study.FREEZE.read_text())["prompts"]
    values = study.priorities()
    grades = {}
    for seed in panel.SEEDS:
        receipt = _read(trained / f"seed-{seed}.json", seed, protocol, prompts, "trained")
        for trial in study.trials():
            grades[seed, trial] = study.score(receipt["turns"][trial.name]["answer"], trial, values)
    after = evaluate.summarize(grades)
    return {"protocol": protocol, "base": base, "trained": after, "paired": differences(base, after)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    worker = modes.add_parser("run")
    worker.add_argument("output", type=Path)
    worker.add_argument("--adapter", required=True, type=Path)
    replay = modes.add_parser("audit")
    replay.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        snapshot = fingerprint()
        with FREEZE.open("x") as out:
            out.write(json.dumps(snapshot, indent=2) + "\n")
        sys.stdout.write(verify()["companion_sha256"] + "\n")
    elif args.mode == "run":
        run(args.output, args.adapter)
    else:
        sys.stdout.write(json.dumps(audit(args.output), indent=2) + "\n")
