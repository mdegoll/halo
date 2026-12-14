"""Retrain the registered Inkling adapter or compare it against the base on one H200."""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

from ..evidence_pilot.training.runner import MODEL, REVISION, preflight
from . import score, study
from .dialog import compact

HUB_ID = "mdegoll/halo-inkling-evidence"
SEEDS = (17, 29, 43)
logger = logging.getLogger(__name__)


def output_directory(path):
    if path is None:
        return Path(tempfile.mkdtemp(prefix="inkling-evidence-", dir="/tmp"))
    path = path.resolve()
    if path.is_relative_to(study.cloud.REPO):
        raise ValueError("Choose a fresh output directory outside the checkout")
    path.mkdir(parents=True, exist_ok=False)
    return path


def training_inputs(output):
    """Materialize only the two registered training inputs, independently of the evaluation."""
    lock = study.read(study.LOCK)["worker"]
    folder = output / "data"
    folder.mkdir()
    rows = "".join(compact(row) + "\n" for row in study.training_rows()).encode()
    for name, data in (("train.jsonl", rows), ("train.yaml", (study.HERE / "train.yaml").read_bytes())):
        if study.sha256(data) != lock[f"data/{name}"]:
            raise ValueError(f"Training input {name} differs from registration")
        (folder / name).write_bytes(data)
    return folder


def train(output, worker):
    folder = training_inputs(output)
    checkpoint = worker._train(folder, output)
    return {
        "model": MODEL,
        "revision": REVISION,
        "updates": worker.UPDATES,
        "fit_sha256": worker._file_hashes(checkpoint, worker.ADAPTER_FILES),
        "checkpoint": str(checkpoint.relative_to(output)),
    }


def public_adapter(names):
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    return Path(snapshot_download(HUB_ID, allow_patterns=list(names), token=False))


def resolve_adapter(directory, worker):
    path = directory.resolve() if directory else public_adapter(worker.ADAPTER_FILES)
    original = study.read(study.RESULTS / "run.json")["fit_sha256"]
    hashes = worker._file_hashes(path, worker.ADAPTER_FILES)
    if hashes != original:
        # Freshly trained weights can differ. Bind them to their own training receipt.
        receipt = path.parent.parent / "train.json"
        if not directory or path.name != f"checkpoint-{worker.UPDATES}" or not receipt.is_file():
            raise ValueError("Adapter differs from the published checkpoint")
        record = study.read(receipt)
        if (
            record["model"] != MODEL
            or record["revision"] != REVISION
            or record["updates"] != worker.UPDATES
            or receipt.parent / record["checkpoint"] != path
            or record["fit_sha256"] != hashes
        ):
            raise ValueError("Adapter differs from the training receipt")
    return path, hashes


def evaluate(output, model, seeds, adapter_dir, worker):
    public = json.loads(study.verify()["panel/public.json"])
    arms = ("base", "fit") if model == "both" else (model,)
    path, hashes = resolve_adapter(adapter_dir, worker) if "fit" in arms else (None, None)
    engine = worker.InvestigationArms(path)
    rendered = {}
    records = []
    for arm in arms:
        if arm == "fit":
            if worker._file_hashes(path, worker.ADAPTER_FILES) != hashes:
                raise ValueError("Adapter changed before generation")
            engine.attach()
        with (output / f"{arm}.jsonl").open("x") as stream:
            for seed in seeds:
                logger.info("Generating %s, seed %s", arm, seed)
                for row in public:
                    key, messages = row["id"], row["messages"]
                    draw = engine.draw(messages, seed, worker.LIMIT)
                    digest = draw["rendered_prompt_sha256"]
                    if rendered.setdefault(key, digest) != digest:
                        raise ValueError("Rendered prompt changed across models or seeds")
                    record = {
                        **draw,
                        "status": "ok" if draw["native_status"] == "public" else draw["native_status"],
                        "id": key,
                        "prompt_sha256": study.sha256(compact(messages).encode()),
                        "model": MODEL,
                        "revision": REVISION,
                        "seed": seed,
                        "limit": worker.LIMIT,
                        "adapter": hashes if arm == "fit" else None,
                        "arm": arm,
                    }
                    stream.write(compact(record) + "\n")
                    stream.flush()
                    records.append(record)
    if len(set(rendered.values())) != len(public):
        raise ValueError("Distinct cases rendered identically")
    cases = {row["id"]: row for row in study.cases()}
    samples = [
        {**score.sample(cases[r["id"]], r["arm"], r["answer"], r["status"]), "seed": r["seed"]} for r in records
    ]

    def counts(rows):
        return {arm: score.totals([r for r in rows if r["arm"] == arm]) for arm in arms}

    return {
        "model": MODEL,
        "revision": REVISION,
        "seeds": list(seeds),
        "limit": worker.LIMIT,
        "turns": len(samples),
        "fit_sha256": hashes,
        "sha256": worker._file_hashes(output, ["hardware.json", *(f"{arm}.jsonl" for arm in arms)]),
        "by_seed": {str(seed): counts([r for r in samples if r["seed"] == seed]) for seed in seeds},
        "totals": counts(samples),
        "samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="Fit the registered 128-example LoRA")
    evaluate_parser = commands.add_parser("eval", help="Generate and score all registered evidence cases")
    for command in (train_parser, evaluate_parser):
        command.add_argument("--output", type=Path, help="Fresh directory outside the checkout. Defaults to /tmp.")
    evaluate_parser.add_argument("--model", choices=("base", "fit", "both"), default="both")
    evaluate_parser.add_argument("--seed", type=int, help="Use one seed. Defaults to all of 17, 29 and 43.")
    evaluate_parser.add_argument("--adapter-dir", type=Path, help=f"Use a local checkpoint instead of {HUB_ID}")
    args = parser.parse_args()
    if args.command == "eval" and args.adapter_dir and args.model == "base":
        parser.error("Base-only evaluation takes no adapter")
    logging.basicConfig(level=logging.INFO)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    from . import worker  # noqa: PLC0415

    started = time.monotonic()
    output = output_directory(args.output)
    logger.info("Writing to %s", output)
    preflight(output)
    if args.command == "train":
        filename, result = "train.json", train(output, worker)
    else:
        seeds = (args.seed,) if args.seed is not None else SEEDS
        filename, result = "report.json", evaluate(output, args.model, seeds, args.adapter_dir, worker)
    result["elapsed_seconds"] = round(time.monotonic() - started, 3)
    (output / filename).write_text(json.dumps(result, indent=2) + "\n")
    sys.stdout.write(
        json.dumps({"output": str(output), **{k: v for k, v in result.items() if k != "samples"}}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
