"""Sample actual scratch files throughout four full, output-checked GPT-OSS bakes."""
import hashlib
import json
import os
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

STUDY = Path("/study")
SAMPLE = STUDY / "fineweb.parquet"
MODEL = STUDY / "public-models/gpt-oss"
TREES = {name: STUDY / ("gpt-" + name) for name in ("stream", "mask")}
sys.path.insert(0, str(TREES["stream"]))
from scripts.benchmarks.reference.launching import render_config
from scripts.benchmarks.reference.rows import load_rows


def footprint(root):
    sizes = {}
    for folder, _, files in os.walk(root):
        for name in files:
            path = Path(folder) / name
            try:
                entry = path.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(entry.st_mode):
                sizes[(entry.st_dev, entry.st_ino)] = entry.st_size
    return sum(sizes.values())


def read(path):
    return json.loads(path.read_text())


def launch(label, records, number):
    tree = TREES[label]
    row = load_rows()["gpt-oss-20b-data-processing-cpu16"]
    with tempfile.TemporaryDirectory() as name:
        root = Path(name)
        (root / "home").mkdir()
        config = records / f"{number}-{label}.yaml"
        rec = records / f"{number}-{label}.json"
        env = dict(os.environ, PYTHONPATH=str(tree), REF_DATA=str(SAMPLE), REF_MODEL_DIR=str(MODEL),
                   REF_OUTPUT_DIR=str(root / "out"), REF_OUT=str(rec), HOME=str(root / "home"),
                   TMPDIR=name, HF_HOME=str(root / "hub"), HF_DATASETS_CACHE=str(root / "datasets"),
                   XDG_CACHE_HOME=str(root / "cache"), HALO_DATA_ROOT=str(root / "halo"))
        config.write_text(render_config((tree / row["config"]).read_text(), env))
        maximum, samples, longest_gap = 0, 0, 0.0
        with (records / f"{number}-{label}.log").open("w") as out:
            process = subprocess.Popen([sys.executable, "scripts/benchmarks/reference/preparation.py",
                                        "data-processing", str(config)], cwd=tree, env=env, stdout=out,
                                       stderr=subprocess.STDOUT)
            previous = time.monotonic()
            while process.poll() is None:
                maximum = max(maximum, footprint(root))
                samples += 1
                current = time.monotonic()
                longest_gap = max(longest_gap, current - previous)
                previous = current
                time.sleep(.1)
            if process.returncode:
                raise RuntimeError((records / f"{number}-{label}.log").read_text()[-3500:])
        final = footprint(root / "out" / "prepared")
        assert final > 0
        result = read(rec)
        assert result["workers"] == len(result["cpus_pinned"]) == 4 and result["input_rows"] == 100000
        assert result["sample"]["file_sha256"] == read(SAMPLE.with_suffix(".parquet.sha256"))["file_sha256"]
        assert result["content_sha256"] == read(STUDY / "gpt-local-audit.json")["output_sha256"]
        sig = {k: result[k] for k in ("content_sha256", "batch_digests", "output_tokens", "output_rows", "output_columns")}
        meta = read(root / "out/prepared/metadata.json")
        meta.pop("created_at")
        sig["metadata"] = meta
        sig["types"] = read(root / "out/prepared/train/dataset_info.json")["features"]
        return dict(order_index=number, version=label, maximum_sampled_file_bytes=max(maximum, footprint(root)),
                    published_bytes=final, samples=samples, longest_poll_gap_s=round(longest_gap, 3)), sig


if __name__ == "__main__":
    with SAMPLE.open("rb") as data:
        assert hashlib.file_digest(data, "sha256").hexdigest() == read(SAMPLE.with_suffix(".parquet.sha256"))["file_sha256"]
    measurements = []
    reference = None
    with tempfile.TemporaryDirectory() as records:
        for index, side in enumerate(("mask", "stream", "stream", "mask"), 1):
            measure, sig = launch(side, Path(records), index)
            if reference is None:
                reference = sig
            assert reference == sig
            measurements.append(measure)
            print(measure, flush=True)
    result = dict(revisions=read(STUDY / "gpt-local-audit.json")["revisions"], sample=read(SAMPLE.with_suffix(".parquet.sha256")),
                  hardware="local linux/amd64 Halo Hopper 1.3.0 on Apple Silicon, four pinned CPUs",
                  scope="logical regular file lengths in each fresh scratch root, including final output, excluding pre-existing input and tokenizer; each inode counted once",
                  period_s=.1, measurements=measurements, output_sha256=reference["content_sha256"],
                  packed_rows=reference["output_rows"], tokens=reference["output_tokens"],
                  digest_partitions=len(reference["batch_digests"]),
                  blocks=sum(len(values) for values in reference["batch_digests"].values()),
                  batch_digests=reference["batch_digests"])
    (STUDY / "disk-study.json").write_text(json.dumps(result, indent=2) + "\n")
