"""Fit the frozen training split and run the three matched generation arms."""

import argparse
import gc
import hashlib
import json
import logging
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from ..evidence_pilot.training.runner import MODEL, REVISION, SEED, audit, preflight
from ..investigation.generation import InvestigationArms

logger = logging.getLogger(__name__)

LIMIT = 160
UPDATES = 128
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
INPUT_FILES = ("data/train.jsonl", "data/train.yaml", "panel/public.json", "panel/fixed.json")
OUTPUT_FILES = ("base.jsonl", "fixed.jsonl", "fit.jsonl", "hardware.json", "trainer_state.json", "mask-audit.json")


def _encode(value):
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False)


def _file_hashes(folder, names):
    hashes = {}
    for name in names:
        with (folder / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


def _validate_rows(rows, *, count, final_role):
    if not isinstance(rows, list) or len(rows) != count:
        raise ValueError(f"Expected {count} rows ending with a {final_role} turn")
    ids = [row["id"] for row in rows]
    if any(not isinstance(identifier, str) or not identifier for identifier in ids) or len(set(ids)) != count:
        raise ValueError("Expected distinct nonempty row IDs")
    for row in rows:
        conversation = row["messages"]
        if not isinstance(conversation, list) or not conversation or conversation[-1]["role"] != final_role:
            raise ValueError(f"{row['id']} must end with a {final_role} turn")


def _train(folder, output):
    logger.info("Caching pinned Inkling tokenizer and model configuration")
    for loader in (AutoTokenizer, AutoConfig, GenerationConfig):
        loader.from_pretrained(MODEL, revision=REVISION)

    logger.info("Auditing native token masks")
    audit(folder)
    shutil.copyfile(folder / "mask-audit.json", output / "mask-audit.json")

    logger.info("Training for %s updates", UPDATES)
    fit = output / "fit"
    with (output / "halo-sft.log").open("x") as log:
        subprocess.run(
            (sys.executable, "/workspace/scripts/training/sft.py", "train.yaml", f"--output_dir={fit}"),
            cwd=folder,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    checkpoint = fit / f"checkpoint-{UPDATES}"
    state = checkpoint / "trainer_state.json"
    if json.loads(state.read_text())["global_step"] != UPDATES:
        raise ValueError(f"Halo must finish exactly {UPDATES} optimizer updates")
    shutil.copyfile(state, output / state.name)
    return checkpoint


def _draw_arm(engine, rows, output, arm, adapter, rendered_prompts):
    logger.info("Generating %s arm", arm)
    with (output / f"{arm}.jsonl").open("x") as stream:
        for row in rows:
            identifier, messages = row["id"], row["messages"]
            draw = engine.draw(messages, SEED, LIMIT)
            rendered_hash = draw["rendered_prompt_sha256"]
            if rendered_prompts.setdefault(identifier, rendered_hash) != rendered_hash:
                raise ValueError(f"{arm}: rendered prompt for {identifier} differs from base")
            record = {
                **draw,
                "status": "ok" if draw["native_status"] == "public" else draw["native_status"],
                "id": identifier,
                "prompt_sha256": hashlib.sha256(_encode(messages).encode()).hexdigest(),
                "model": MODEL,
                "revision": REVISION,
                "seed": SEED,
                "limit": LIMIT,
                "adapter": adapter,
            }
            stream.write(_encode(record) + "\n")
            stream.flush()


def run(input_root, fixed_checkpoint, output):
    started = time.monotonic()
    input_root = input_root.resolve()
    fixed_checkpoint = fixed_checkpoint.resolve()
    output = output.resolve()
    if output.is_relative_to(fixed_checkpoint):
        raise ValueError("Output must be outside the read-only fixed checkpoint")
    output.mkdir(parents=True, exist_ok=False)

    logger.info("Checking hardware and frozen inputs")
    preflight(output)
    input_hashes = _file_hashes(input_root, INPUT_FILES)
    training = [json.loads(line) for line in (input_root / "data/train.jsonl").read_text().splitlines()]
    _validate_rows(training, count=UPDATES, final_role="assistant")
    if any(row["effort"] != "none" for row in training):
        raise ValueError("Expected reasoning effort none on every training row")
    rows = json.loads((input_root / "panel/public.json").read_text())
    _validate_rows(rows, count=12, final_role="user")
    fixed_hashes = _file_hashes(fixed_checkpoint, ADAPTER_FILES)
    if fixed_hashes != json.loads((input_root / "panel/fixed.json").read_text()):
        raise ValueError("Fixed adapter differs from its frozen file hashes")

    fit_checkpoint = _train(input_root / "data", output)
    fit_hashes = _file_hashes(fit_checkpoint, ADAPTER_FILES)
    rendered_prompts = {}
    engine = InvestigationArms(fixed_checkpoint)
    _draw_arm(engine, rows, output, "base", None, rendered_prompts)
    if _file_hashes(fixed_checkpoint, ADAPTER_FILES) != fixed_hashes:
        raise ValueError("Fixed adapter changed before generation")
    engine.attach()
    _draw_arm(engine, rows, output, "fixed", fixed_hashes, rendered_prompts)
    del engine
    gc.collect()
    torch.cuda.empty_cache()

    engine = InvestigationArms(fit_checkpoint)
    engine.attach()
    _draw_arm(engine, rows, output, "fit", fit_hashes, rendered_prompts)
    if _file_hashes(input_root, INPUT_FILES) != input_hashes:
        raise ValueError("Frozen inputs changed during the pilot")

    receipt = {
        "turns": len(rows) * 3,
        "model": MODEL,
        "revision": REVISION,
        "seed": SEED,
        "limit": LIMIT,
        "fixed_sha256": fixed_hashes,
        "fit_sha256": fit_hashes,
        "updates": UPDATES,
        "sha256": _file_hashes(output, OUTPUT_FILES),
        "input_sha256": input_hashes,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    with (output / "run.json").open("x") as stream:
        stream.write(json.dumps(receipt, indent=2) + "\n")
    logger.info("Finished all 36 pilot generations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_root", type=Path)
    parser.add_argument("fixed_checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    run(args.input_root, args.fixed_checkpoint, args.output)


if __name__ == "__main__":
    main()
