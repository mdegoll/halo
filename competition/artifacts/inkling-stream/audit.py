"""Recheck the recorded mask and stream pairs with Halo's pinned preparation checks."""

import argparse
import json
import statistics
import sys
from pathlib import Path

from scripts.benchmarks.reference.judging import judge_point
from scripts.benchmarks.reference.rows import WHOLE_SAMPLE

EXPECTED = "c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed"


def read(path):
    return json.loads(path.read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(folder):
    data = read(folder / "summary.json")
    shared = read(folder / "comparison.json")
    records = data["launches"]
    order = ["MS", "SM", "SM", "MS"]
    expected = ["SM", *order] if data["stage"] == "cpu" else ["MS", *(pair[::-1] for pair in order)]
    require(data["valid"] and data["orders"] == expected[1:] and len(records) == 10, "incomplete run")
    require(data["input"] == read(folder / "input.json"), "sample mismatch")
    require(shared["content_sha256"] == data["content_sha256"] == EXPECTED, "different ordered output")
    require(shared["digest_columns"] == ["input_ids", "seq_lengths"], "digest coverage")
    require(len(shared["batch_digests"]["0"]) == 92 and shared["digest_block_rows"] == 256, "block count")
    require(
        (shared["input_rows"], shared["output_rows"], shared["output_tokens"]) == (100000, 23469, 95781865),
        "record counts",
    )
    require(shared["types"] == dict.fromkeys(shared["digest_columns"], "list<item: int32>"), "schema")
    require(len(shared["cpus_pinned"]) == shared["workers"] == 16, "CPU count")
    warmups = {}
    runs = {"base": [], "head": []}
    sample_paths = set()
    for index, record in enumerate(records):
        arm = "".join(expected)[index]
        label = f"{index:02d}-{arm}"
        require(record["label"] == label and record["side"] == arm, f"order mismatch at {label}")
        require(record["phase"] == ("timed" if index >= 2 else "warmup"), f"phase mismatch at {label}")
        run = read(folder / (label + ".json"))
        sample_paths.add(run["sample"]["path"])
        require(run["sample"]["file_sha256"] == data["input"]["file_sha256"] == shared["sample_sha256"], label)
        require(record["streamed"] == (arm == "S"), "wrong path " + label)
        require(record["prep_s"] == run["total_s"] and record["cpu_s"] == run["cpu_seconds"], "clock " + label)
        for key, value in shared.items():
            if key not in {"sample_sha256", "metadata", "types"}:
                require(run[key] == value, f"{label} changed {key}")
        side = "head" if arm == "S" else "base"
        run.update(launch_seconds=record["whole_s"], launch_dir=label)
        if index < 2:
            warmups[side] = run
        else:
            runs[side].append(run)
    require(len(sample_paths) == len(records), "input path reused")
    for metric in ("prep_s", "whole_s", "cpu_s"):
        medians = {s: statistics.median(r[metric] for r in records[2:] if r["side"] == s) for s in "MS"}
        require(medians == data["medians"][metric], "wrong median " + metric)
        require(medians["M"] / medians["S"] == data["ratios"][metric], "wrong ratio " + metric)
    pairs = []
    for index in range(2, len(records), 2):
        pair = records[index : index + 2]
        sides = {r["side"]: r for r in pair}
        item = {"order": "".join(sides)}
        for name in ("prep", "whole"):
            item[name + "_ratio"] = sides["M"][name + "_s"] / sides["S"][name + "_s"]
        pairs.append(item)
    require(pairs == data["pair_results"], "incorrect paired ratios")
    verdict = judge_point(WHOLE_SAMPLE, runs["base"], runs["head"], ["batch_digests"], unit="rows", warm_ups=warmups)
    require(not verdict["fit_problems"] and all(c["pass"] for c in verdict["checks"].values()), str(verdict))
    overview = {
        "prep_speedup": data["ratios"]["prep_s"],
        "launch_speedup": data["ratios"]["whole_s"],
        "prep_wins": sum(item["prep_ratio"] > 1 for item in pairs),
        "launch_wins": sum(item["whole_ratio"] > 1 for item in pairs),
        "pairs_at_least_5x": sum(item["prep_ratio"] >= 5 for item in pairs),
        "within_noise": verdict["within_noise"],
        "checks": {k: v["pass"] for k, v in verdict["checks"].items()},
    }
    return shared, {"overview": overview, "comparison": "mask as base, streaming as head", "point": verdict}


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("runs", nargs="+", type=Path)
    args.add_argument("--out", type=Path)
    opts = args.parse_args()
    reference = None
    for folder in opts.runs:
        shared, report = check(folder)
        comparable = {k: v for k, v in shared.items() if k != "cpus_pinned"}
        if reference is None:
            reference = comparable
        require(reference == comparable, "cross-host discrepancy in " + str(folder))
        name = folder.parent.name if folder.name == "results" else folder.name
        sys.stdout.write(f"{name} {json.dumps(report['overview'])}\n")
        if opts.out:
            opts.out.mkdir(exist_ok=True, parents=True)
            (opts.out / (name + ".json")).write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
