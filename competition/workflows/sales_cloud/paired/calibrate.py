"""Select a public-answer budget using only the development workflow."""

import argparse
import json
import sys
from pathlib import Path

from competition.workflows.discovery import read_reply
from competition.workflows.responders import _INKLING, _REVISIONS, _inkling_text, load_turn_generator
from competition.workflows.sales_cloud.policy_cases import panel

HERE = Path(__file__).resolve().parent
BUDGETS = (384, 768, 1536, 3072)
DEV_SEED = 17


def packets():
    dev = json.loads((HERE / "development.json").read_text())
    for task in dev["turns"]:
        yield task["name"], [{"role": "user", "content": task["task"] + "\n\n" + dev["source"]}], task["key"]


def protocol():
    paths = [HERE / "development.json", Path(__file__), panel.ROOT / "competition/workflows/responders.py"]
    return {
        "model": _INKLING,
        "revision": _REVISIONS[_INKLING],
        "seed": DEV_SEED,
        "budgets": list(BUDGETS),
        "hashes": {path.name: panel.digest(path.read_bytes()) for path in paths},
    }


def verify():
    if json.loads((HERE / "development-freeze.json").read_text()) != protocol():
        raise ValueError("Development protocol differs from its freeze")
    return panel.digest((HERE / "development-freeze.json").read_bytes())


def sample(generate, messages, seed, limit):
    rng = panel.sample_seed(seed, messages)
    turn = generate(messages, max_new_tokens=limit, sample_seed=rng)
    answer = _inkling_text(turn.text) if turn.text else ""
    status = "limit" if turn.text is None else ("public" if answer.strip() else "no_public_text")
    return {
        "sample_seed": rng,
        "answer": answer,
        "status": status,
        "input_tokens": turn.input_tokens,
        "generated_tokens": turn.generated_tokens,
    }


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2) + "\n")
    temp.replace(path)


def selection(directory):
    frozen = verify()
    rows = []
    for name, messages, key in packets():
        record = json.loads((directory / f"{name}.json").read_text())
        if (
            record["protocol"] != frozen
            or record["case"] != name
            or record["gpu"] != "NVIDIA H200"
            or record["sample_seed"] != panel.sample_seed(DEV_SEED, messages)
            or not 0 < record["generated_tokens"] <= max(BUDGETS)
            or record["status"] not in {"limit", "no_public_text", "public"}
            or (record["status"] == "public") != bool(record["answer"].strip())
            or (record["status"] == "limit" and record["generated_tokens"] != max(BUDGETS))
        ):
            raise ValueError(f"Invalid development receipt: {name}")
        rows.append((record, key))
    counts = []
    for limit in BUDGETS:
        public = [(row, key) for row, key in rows if row["status"] == "public" and row["generated_tokens"] <= limit]
        counts.append(
            {"limit": limit, "public": len(public), "correct": sum(read_reply(r["answer"]) == k for r, k in public)}
        )
    return {
        "protocol": frozen,
        "turns": len(rows),
        "counts": counts,
        "selected": next((c["limit"] for c in counts if c["public"] == len(rows)), None),
        "receipts": {name: panel.digest((directory / f"{name}.json").read_bytes()) for name, _, _ in packets()},
    }


def run(directory):
    import torch  # noqa: PLC0415

    frozen = verify()
    gpu = torch.cuda.get_device_name()
    if gpu != "NVIDIA H200":
        raise ValueError(f"Expected NVIDIA H200, got {gpu}")
    generate = None
    for name, messages, _ in packets():
        path = directory / f"{name}.json"
        if not path.exists():
            if generate is None:
                generate = load_turn_generator(_INKLING, None)
            row = sample(generate, messages, DEV_SEED, max(BUDGETS))
            write(path, {"protocol": frozen, "gpu": gpu, "case": name, **row})
            sys.stdout.write(f"{name} {row['status']} {row['generated_tokens']}\n")
    sys.stdout.write(json.dumps(selection(directory)) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("run", "select"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.operation == "run":
        run(args.directory)
    else:
        sys.stdout.write(json.dumps(selection(args.directory), indent=2) + "\n")
