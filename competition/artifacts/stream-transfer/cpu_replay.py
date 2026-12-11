"""Time full cold FineWeb bakes from two checkouts using the selected row's own preparation clock."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def run(args):
    sys.path.insert(0, str(args.stream))
    from scripts.benchmarks.reference.judging import is_within_noise
    from scripts.benchmarks.reference.launching import create_private_input, render_config
    from scripts.benchmarks.reference.rows import load_rows

    row = load_rows()[args.row]
    control, treatment = args.control_label, args.treatment_label
    assert control != treatment
    trees = {control: args.mask, treatment: args.stream}
    assert args.scratch.is_absolute() and not args.scratch.exists()
    args.scratch.mkdir(parents=True)
    stamp = read(args.sample.with_suffix(".parquet.sha256"))
    with args.sample.open("rb") as reader:
        assert hashlib.file_digest(reader, "sha256").hexdigest() == stamp["file_sha256"]
    assert stamp["revision"] == row["dataset"]["revision"] and stamp["rows"] == 100000
    assert (trees[control]/row["config"]).read_bytes() == (trees[treatment]/row["config"]).read_bytes()
    reference = None
    measures = {k: [] for k in trees}
    for i in range(5):
        order = (treatment, control) if i % 2 == 0 else (control, treatment)
        for label in order:
            record = args.scratch / f"{i}-{label}"
            record.mkdir()
            with tempfile.TemporaryDirectory(dir=args.scratch) as td:
                tmp = Path(td)
                private = tmp / "input" / args.sample.name
                create_private_input(args.sample, private)
                env = dict(os.environ, HALO_STREAM_PACKED_TEXT="1", HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                           HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_DATASETS_DISABLE_PROGRESS_BARS="1",
                           RAYON_NUM_THREADS=str(args.workers), HALO_DATASET_NUM_PROC=str(args.workers),
                           TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", PYTHONPATH=str(trees[label]),
                           REF_DATA=str(private), REF_MODEL_DIR=str(args.model), REF_OUTPUT_DIR=str(tmp/"out"),
                           REF_OUT=str(record/"recording.json"), HF_HOME=str(tmp/"hf"),
                           HF_DATASETS_CACHE=str(tmp/"datasets"), TMPDIR=td, HOME=str(tmp/"home"),
                           XDG_CACHE_HOME=str(tmp/"cache"), HALO_DATA_ROOT=str(tmp/"halo"))
                Path(env["HOME"]).mkdir()
                config = record / "config.yaml"
                config.write_text(render_config((trees[label]/row["config"]).read_text(), env))
                start = time.monotonic()
                with (record/"launch.log").open("wb") as out:
                    subprocess.run([sys.executable, "scripts/benchmarks/reference/preparation.py",
                                    "data-processing", str(config)], cwd=trees[label], env=env,
                                   stdout=out, stderr=subprocess.STDOUT, check=True)
                seconds = time.monotonic() - start
                rec = read(record/"recording.json")
                assert rec["workers"] == len(rec["cpus_pinned"]) == args.workers
                assert rec["input_rows"] == 100000 and rec["sample"]["file_sha256"] == stamp["file_sha256"]
                assert rec["digest_columns"] == rec["output_columns"] == ["input_ids","seq_lengths"]
                assert rec["content_sha256"] == args.output_sha256
                baked = tmp/"out"/"prepared"
                for rel in ("metadata.json","train/dataset_info.json"):
                    shutil.copyfile(baked/rel, record/Path(rel).name)
                metadata = read(record/"metadata.json")
                metadata.pop("created_at")
                evidence = {key: rec[key] for key in ("content_sha256","batch_digests","output_columns",
                            "output_rows","output_tokens","tokenizer_sha256","versions")}
                evidence.update(metadata=metadata, features=read(record/"dataset_info.json")["features"])
                if reference is None:
                    reference = evidence
                assert evidence == reference
                timing = dict(pair=i, order=order, seconds=seconds, prep=rec["total_s"],
                              rate=rec["input_rows_per_second"])
                (record/"timing.json").write_text(json.dumps(timing)+"\n")
                if i:
                    measures[label].append(timing)
                print(i, label, rec["total_s"], round(seconds,2), flush=True)
    rates = [[p["rate"] for p in measures[side]] for side in (control,treatment)]
    ratios = [a["prep"]/b["prep"] for a,b in zip(measures[control],measures[treatment],strict=True)]
    result = dict(clock=measures, gain=statistics.median(rates[1])/statistics.median(rates[0]),
                  noise=is_within_noise(*rates), by_first=[statistics.median(ratios[::2]),statistics.median(ratios[1::2])],
                  output=reference["content_sha256"], rows=reference["output_rows"], tokens=reference["output_tokens"])
    (args.scratch/"summary.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("mask","stream","model","sample","scratch"):
        parser.add_argument("--"+key,type=lambda s:Path(s).resolve(),required=True)
    parser.add_argument("--row",required=True)
    parser.add_argument("--workers",type=int,default=8)
    parser.add_argument("--control-label",default="mask")
    parser.add_argument("--treatment-label",default="stream")
    parser.add_argument("--output-sha256",required=True)
    run(parser.parse_args())
