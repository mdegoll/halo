"""Repeat a data-processing row with serial and two-worker checkouts on a CPU host."""

import argparse
import hashlib
import json
import logging
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from scripts.benchmarks.reference.judging import is_within_noise
from scripts.benchmarks.reference.launching import create_private_input, render_config
from scripts.benchmarks.reference.rows import load_rows

logger = logging.getLogger(__name__)


def read(path):
    return json.loads(path.read_text())


def ensure_equal(sample, baseline):
    if baseline is not None and baseline != sample:
        raise ValueError("Ordered training data, tokenizer or training metadata changed between launches.")


def launch(args, row, role, revision, index, first):
    record = args.scratch / f"{index}-{role}"
    record.mkdir()
    with tempfile.TemporaryDirectory(dir=args.scratch) as directory:
        root = Path(directory)
        sample = root / "input" / args.sample.name
        create_private_input(args.sample, sample)
        env = dict(
            os.environ,
            HALO_STREAM_PACKED_TEXT="1",
            HALO_DATASET_NUM_PROC=str(args.workers),
            RAYON_NUM_THREADS=str(args.workers),
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            PYTHONPATH=str(revision),
            PYTHONDONTWRITEBYTECODE="1",
            HF_HOME=str(root / "hf"),
            HF_DATASETS_CACHE=str(root / "datasets"),
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
            HF_DATASETS_DISABLE_PROGRESS_BARS="1",
            HOME=str(root / "home"),
            XDG_CACHE_HOME=str(root / "cache"),
            HALO_DATA_ROOT=str(root / "halo"),
            TMPDIR=directory,
            REF_DATA=str(sample),
            REF_MODEL_DIR=str(args.tokenizer),
            REF_OUT=str(record / "recording.json"),
            REF_OUTPUT_DIR=str(root / "output"),
        )
        Path(env["HOME"]).mkdir()
        config = record / "config.yaml"
        config.write_text(render_config((revision / row["config"]).read_text(), env))
        script = "scripts/benchmarks/reference/preparation.py"
        start = time.monotonic()
        with (record / "launch.log").open("wb") as log:
            subprocess.run(
                [sys.executable, script, "data-processing", str(config)],
                cwd=revision,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        seconds = time.monotonic() - start
        result = read(record / "recording.json")
        if not result["workers"] == len(result["cpus_pinned"]) == args.workers:
            raise ValueError("The CPU affinity and worker count must match the requested budget.")
        if result["input_rows"] != 100000 or result["content_sha256"] != args.output_sha256:
            raise ValueError("The output does not match the original Halo run on all 100,000 documents.")
        if "Streamed 100000 Parquet records" not in (record / "launch.log").read_text():
            raise ValueError("Both checkouts must stream the local Parquet file.")
        prepared = root / "output" / "prepared"
        metadata = read(prepared / "metadata.json")
        metadata.pop("created_at")
        keys = (
            "content_sha256",
            "batch_digests",
            "output_columns",
            "output_rows",
            "output_tokens",
            "tokenizer_sha256",
        )
        signature = {key: result[key] for key in keys}
        signature["metadata"] = metadata
        signature["features"] = read(prepared / "train/dataset_info.json")["features"]
        timing = {
            "pair": index,
            "first": first,
            "arm": role,
            "elapsed_s": seconds,
            "prep_s": result["total_s"],
            "rate": result["input_rows_per_second"],
        }
        (record / "timing.json").write_text(json.dumps(timing, indent=2) + "\n")
        return signature, timing


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("serial", "two", "tokenizer", "sample", "scratch"):
        parser.add_argument("--" + option, type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--row", required=True)
    parser.add_argument("--output-sha256", required=True)
    parser.add_argument("--workers", type=int, choices=(4, 8), required=True)
    args = parser.parse_args()
    row = load_rows()[args.row]
    sidecar = read(args.sample.with_suffix(".parquet.sha256"))
    with args.sample.open("rb") as sample:
        digest = hashlib.file_digest(sample, "sha256").hexdigest()
    if (
        digest != sidecar["file_sha256"]
        or sidecar["revision"] != row["dataset"]["revision"]
        or sidecar["rows"] != 100000
    ):
        raise ValueError("Use the row's pinned FineWeb-Edu sample and sidecar.")
    if (args.serial / row["config"]).read_bytes() != (args.two / row["config"]).read_bytes():
        raise ValueError("The two reference configs differ.")
    if args.serial == args.two:
        raise ValueError("Supply separate serial and two-worker checkouts.")
    args.scratch.mkdir(parents=True)
    revisions = {"serial": args.serial, "two": args.two}
    reference = None
    rates = {"serial": [], "two": []}
    for index in range(5):
        order = ("serial", "two") if index % 2 else ("two", "serial")
        for role in order:
            signature, timing = launch(args, row, role, revisions[role], index, order[0])
            ensure_equal(signature, reference)
            reference = signature
            if index:
                rates[role].append(timing["rate"])
            logger.info("%s", json.dumps(timing))
    logger.info("Throughput ratio %s", statistics.median(rates["two"]) / statistics.median(rates["serial"]))
    logger.info("Within reference noise %s", is_within_noise(rates["serial"], rates["two"]))


if __name__ == "__main__":
    main()
