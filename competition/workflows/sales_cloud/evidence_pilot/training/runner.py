"""Export, fit, and calibrate an independent one-H200 Inkling evidence adapter."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

from ..dialog import final_messages
from .corpus import CALIBRATION, TRAIN, build_examples, encode, validate_split

MODEL = "thinkingmachines/Inkling-2-Mini"
REVISION = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
SEED = 17
LIMIT = 220
HERE = Path(__file__).resolve().parent
MODULE = "competition.workflows.sales_cloud.evidence_pilot.training.runner"
REPO = HERE.parents[4]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(encode(payload) + "\n")
    temporary.replace(path)


def write_rows(path, rows):
    path.write_text("".join(encode(row) + "\n" for row in rows))


def load_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    ids = [row["id"] for row in rows]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"{path} requires a nonempty set of distinct row IDs")
    if any(not row["messages"] or row["messages"][-1]["role"] != "user" for row in rows):
        raise ValueError(f"{path} predictions require a final user turn for every row")
    return rows


def export(folder):
    validate_split()
    folder.mkdir(parents=True)
    training, _ = build_examples(TRAIN, training=True)
    calibration, gold = build_examples(CALIBRATION, training=False)
    write_rows(folder / "train.jsonl", training)
    write_rows(folder / "calibration.jsonl", calibration)
    write_json(folder / "calibration-gold.json", gold)
    shutil.copyfile(HERE / "train.yaml", folder / "train.yaml")
    files = ("train.yaml", "train.jsonl", "calibration.jsonl", "calibration-gold.json")
    write_json(
        folder / "inputs.json",
        {
            "model": MODEL,
            "revision": REVISION,
            "training_workflows": [w.name for w in TRAIN],
            "calibration_workflows": [w.name for w in CALIBRATION],
            "training_rows": len(training),
            "calibration_rows": len(calibration),
            "sha256": {name: digest((folder / name).read_bytes()) for name in files},
        },
    )


def audit(folder):
    import yaml  # noqa: PLC0415

    from competition.workflows.sales_cloud.investigation.training import native_masks  # noqa: PLC0415

    rows = [json.loads(line) for line in (folder / "train.jsonl").read_text().splitlines()]
    index = [{"id": row["id"]} for row in rows]
    config = yaml.safe_load((folder / "train.yaml").read_text())
    write_json(folder / "mask-audit.json", native_masks(rows, index, config))


def predict(input_file, output_file, adapter, *, readiness=False):
    from .generation import Predictor  # noqa: PLC0415

    rows = load_rows(input_file)
    completed = {}
    with output_file.open("x") as stream:
        model = Predictor(adapter)
        for row in rows:
            try:
                prediction = model.predict(row)
            except Exception as error:
                prediction = {
                    "id": row["id"],
                    "answer": "",
                    "raw": "",
                    "status": "error",
                    "error": type(error).__name__,
                    "message": str(error),
                }
                stream.write(encode(prediction) + "\n")
                stream.flush()
                raise
            stream.write(encode(prediction) + "\n")
            stream.flush()
            completed[row["id"]] = prediction
    if readiness:
        write_json(
            output_file.parent / "base-readiness.json", check_readiness(model, rows, completed, input_file.parent)
        )


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key}")
        result[key] = value
    return result


def public_object(receipt):
    if receipt["status"] != "ok":
        return {}
    try:
        answer = json.loads(receipt["answer"], object_pairs_hook=unique_keys)
    except (TypeError, ValueError):
        return {}
    return answer if isinstance(answer, dict) else {}


def two_pairs(items):
    return (
        isinstance(items, list)
        and len(items) == 2
        and all(isinstance(pair, list) and len(pair) == 2 for pair in items)
        and all(isinstance(value, str) for pair in items for value in pair)
        and items[0] != items[1]
    )


def insufficient_evidence(kind, example):
    if kind == "defer":
        return {
            "change": "No write was performed. Prepare the preservation handoff.",
            "retained": example["starting_records"],
        }
    if kind == "sandbox_replay":
        return {"sandbox": "The replay confirmed routing already shown by the source. It supplied no policy approval."}
    return {"owner": "This request returned no binding new decision on the unresolved issue. No write was performed."}


def check_readiness(model, rows, completed, folder):
    expected = json.loads((folder / "calibration-gold.json").read_text())
    by_id = {row["id"]: row for row in rows}
    attempts = []
    for row in rows:
        first_id = row["id"]
        if not first_id.endswith("-choice"):
            continue
        first_receipt = completed[first_id]
        first = public_object(first_receipt)
        public, _ = json.JSONDecoder().raw_decode(row["messages"][-1]["content"])
        legal = {item["id"]: item["kind"] for item in public["evidence_menu"]}
        if (
            first.keys() != {"choice", "predict"}
            or not isinstance(first["choice"], str)
            or first["choice"] not in legal
        ):
            continue
        kind = legal[first["choice"]]
        if (kind == "defer" and first["predict"] != []) or (kind != "defer" and not two_pairs(first["predict"])):
            continue
        identifier = first_id.removesuffix("-choice") + "-reply-0"
        if identifier in by_id and first["choice"] == expected[first_id]["choice"]:
            payload, _ = json.JSONDecoder().raw_decode(by_id[identifier]["messages"][-1]["content"])
            evidence = payload["evidence"]
            final_target = expected[identifier]
        else:
            evidence = insufficient_evidence(kind, public["intake"])
            final_target = {"decision": "defer", "records": list(public["intake"]["starting_records"].items())}
            final_target["records"] = [list(pair) for pair in final_target["records"]]
        messages = final_messages(row["messages"], first_receipt["answer"], evidence)
        result = model.predict({"id": identifier + "-adaptive", "messages": messages})
        final = public_object(result)
        attempts.append(
            {
                **result,
                "first_correct": matches(first_receipt["answer"], expected[first_id]),
                "final_correct": matches(result["answer"], final_target),
            }
        )
        if (
            final.keys() == {"decision", "records"}
            and final["decision"] in ("release", "hold", "defer")
            and two_pairs(final["records"])
            and {pair[0] for pair in final["records"]} == set(public["intake"]["starting_records"])
        ):
            return {"advance": True, "first_id": first_id, "attempts": attempts}
    return {"advance": False, "attempts": attempts}


def matches(text, expected):
    try:
        answer = json.loads(text, object_pairs_hook=unique_keys)
        if not isinstance(answer, dict) or answer.keys() != expected.keys():
            return False
        key = "records" if "records" in expected else "predict"
        return (
            all(value == answer[name] for name, value in expected.items() if name != key)
            and len(answer[key]) == len(expected[key])
            and sorted(answer[key]) == sorted(expected[key])
        )
    except (ValueError, TypeError, KeyError):
        return False


def score(folder, predictions):
    expected = json.loads((folder / "calibration-gold.json").read_text())
    rows = [json.loads(line) for line in predictions.read_text().splitlines()]
    by_id = {row["id"]: row for row in rows}
    if len(rows) != len(expected) or by_id.keys() != expected.keys():
        raise ValueError(f"{predictions} is missing a scheduled calibration receipt")
    return {
        identifier: by_id[identifier]["status"] == "ok" and matches(by_id[identifier]["answer"], target)
        for identifier, target in expected.items()
    }


def run(options):
    started = time.monotonic()
    deadline = started + options.minutes * 60
    output = options.output.resolve()
    output.mkdir(parents=True)
    folder = output / "data"
    python = (sys.executable, "-m", MODULE)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, (str(REPO), os.environ.get("PYTHONPATH"))))}
    receipt = {
        "model": MODEL,
        "revision": REVISION,
        "image": IMAGE,
        "gpu_flavor": "h200",
        "seed": SEED,
        "limit": LIMIT,
        "max_minutes": options.minutes,
        "rate_usd_per_minute": str(options.rate),
        "gross_usd_bound": str(options.rate * options.minutes),
        "provider_billed_usd": None,
        "stages": {},
    }

    def stage(name, command, cwd=REPO):
        then = time.monotonic()
        receipt["stages"][name] = {"status": "running"}
        write_json(output / "run.json", receipt)
        with (output / f"{name}.log").open("x") as log:
            try:
                subprocess.run(
                    command,
                    cwd=cwd,
                    env=env,
                    timeout=max(0, deadline - then),
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=True,
                )
            except (subprocess.SubprocessError, OSError) as error:
                receipt["stages"][name].update(status="failed", error=type(error).__name__)
                raise
            else:
                receipt["stages"][name]["status"] = "completed"
            finally:
                receipt["stages"][name]["elapsed_seconds"] = round(time.monotonic() - then, 3)

    try:
        receipt["status"] = "running"
        export(folder)
        stage("preflight", (sys.executable, "-m", MODULE, "preflight", output))
        base = output / "base.jsonl"
        calibration = folder / "calibration.jsonl"
        stage("base", (*python, "predict", calibration, base, "--readiness"))
        base_scores = score(folder, base)
        write_json(output / "base-calibration.json", base_scores)
        readiness = json.loads((output / "base-readiness.json").read_text())
        if not readiness["advance"]:
            receipt["status"] = "blocked"
            receipt["reason"] = "The base did not complete a calibration dialogue in the required format"
            return
        stage("mask-audit", (*python, "audit", folder))
        fit = output / "fit"
        stage("halo-sft", (sys.executable, options.sft_script, "train.yaml", f"--output_dir={fit}"), cwd=folder)
        expected_step = 2 * len((folder / "train.jsonl").read_text().splitlines())
        checkpoint = fit / f"checkpoint-{expected_step}"
        trainer_state = json.loads((checkpoint / "trainer_state.json").read_text())
        if trainer_state["global_step"] != expected_step:
            raise ValueError("Halo did not finish the expected updates")
        receipt["checkpoint"] = checkpoint.relative_to(output).as_posix()
        receipt["adapter_sha256"] = {
            name: digest((checkpoint / name).read_bytes())
            for name in ("adapter_config.json", "adapter_model.safetensors")
        }
        adapted = output / "adapted.jsonl"
        stage("adapted", (*python, "predict", calibration, adapted, "--adapter", checkpoint))
        adapted_scores = score(folder, adapted)
        comparison = {
            "base": base_scores,
            "adapted": adapted_scores,
            "gains": [i for i in base_scores if adapted_scores[i] and not base_scores[i]],
            "losses": [i for i in base_scores if base_scores[i] and not adapted_scores[i]],
        }
        write_json(output / "calibration.json", comparison)
        if options.after_gate:
            env["EVIDENCE_PILOT_CHECKPOINT"] = str(checkpoint)
            env["EVIDENCE_PILOT_OUTPUT"] = str(output)
            stage("held-out", options.after_gate)
        receipt["status"] = "completed"
    except BaseException as error:
        receipt.update(status="failed", error=type(error).__name__, message=str(error))
        raise
    finally:
        receipt["elapsed_seconds"] = round(time.monotonic() - started, 3)
        write_json(output / "run.json", receipt)


def preflight(output):
    import torch  # noqa: PLC0415

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Run on exactly one visible H200")
    device = torch.cuda.get_device_name(0)
    free, _ = torch.cuda.mem_get_info(0)
    disk = shutil.disk_usage(output).free
    model_cache = Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface"))
    cache_parent = next(path for path in (model_cache, *model_cache.parents) if path.exists())
    cache_disk = shutil.disk_usage(cache_parent).free
    memory = {
        line.split()[0].rstrip(":"): int(line.split()[1]) * 1024
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    }["MemAvailable"]
    if "H200" not in device or free < 100 * 1024**3 or min(disk, cache_disk) < 70 * 1024**3 or memory < 60 * 1024**3:
        raise RuntimeError(f"Insufficient preflight resources: {device=} {free=} {disk=} {cache_disk=} {memory=}")
    write_json(
        output / "hardware.json",
        {
            "gpu": device,
            "gpu_free_bytes": free,
            "output_free_bytes": disk,
            "cache_free_bytes": cache_disk,
            "ram_available_bytes": memory,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for name in ("export", "audit", "preflight"):
        commands.add_parser(name).add_argument("output", type=Path)
    prediction = commands.add_parser("predict")
    prediction.add_argument("input", type=Path)
    prediction.add_argument("output", type=Path)
    prediction.add_argument("--adapter", type=Path)
    prediction.add_argument("--readiness", action="store_true")
    job = commands.add_parser("run")
    job.add_argument("output", type=Path)
    job.add_argument("--minutes", type=int, required=True)
    job.add_argument("--rate", type=Decimal, required=True, help="Verified gross USD per billed minute")
    job.add_argument("--cap", type=Decimal, required=True)
    job.add_argument("--sft-script", type=Path, default=REPO / "scripts/training/sft.py")
    job.add_argument("--after-gate", nargs=argparse.REMAINDER)
    options = parser.parse_args()
    if options.action == "predict":
        predict(options.input, options.output, options.adapter, readiness=options.readiness)
    elif options.action == "run":
        if (
            options.minutes <= 0
            or not options.rate.is_finite()
            or options.rate <= 0
            or not options.cap.is_finite()
            or options.rate * options.minutes > options.cap
        ):
            parser.error("Require a positive runtime within the verified gross cap")
        run(options)
    else:
        {"export": export, "audit": audit, "preflight": preflight}[options.action](options.output)


if __name__ == "__main__":
    main()
