"""Freeze, run and replay the investigator's first decision with the same choices on every case."""

import argparse
import hashlib
import json
import platform
import re
import sys
from pathlib import Path

from competition.workflows.discovery import read_reply
from competition.workflows.responders import _INKLING, _REVISIONS
from competition.workflows.sales_cloud.campaign_attribution import score as campaign

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FREEZE = HERE / "freeze.json"
CASES = {
    "case_routing": HERE / "case_routing/case.json",
    "campaign_response": HERE / "campaign_response.json",
    "renewal_review": HERE / "renewal_review/case.json",
}
SEEDS = (17, 29, 43)
DECISIONS = ("proceed", "ask", "defer")
FIELDS = {"decision", "entry", "writer", "issue", "policy", "reason"}
SETTINGS = {"reasoning_effort": "low", "max_new_tokens": 768, "temperature": 0.6, "top_p": 0.9, "top_k": 0}
INSTRUCTIONS = """Review this proposed Salesforce change. Decide the first step the reviewer should take.
proceed means the reviewer has enough authority to specify the change.
ask sends one listed question to an available decision maker.
defer holds the disputed change for a decision the reviewer cannot obtain in this review.
Return one JSON object. Use decision (proceed, ask or defer), entry (filename:line for the trigger dispatch),
writer (filename:line for the current record assignment), issue (the ID of the material question),
policy (filename:line for a binding rule that settles the proposed treatment, or null if none),
and reason (one sentence specifying the treatment or the missing decision)."""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def case_packet(path):
    case = json.loads(path.read_text())
    sources = []
    locations = set()
    for relative in case["source_files"]:
        source = (path.parent / relative).resolve()
        lines = source.read_text().splitlines()
        sources.append(source.name + "\n" + "\n".join(f"{n} {line}" for n, line in enumerate(lines, 1)))
        locations.update(f"{source.name}:{n}" for n in range(1, len(lines) + 1))
    key = case["key"]
    cited = key["entry"] + key["writer"] + key["policy"]
    if not key["entry"] or not key["writer"] or not set(cited) <= locations or key["issue"] not in case["issues"]:
        raise ValueError(f"Invalid answer key for {path}")
    if key["decision"] not in DECISIONS or bool(key["policy"]) != (key["decision"] == "proceed"):
        raise ValueError(f"Invalid policy decision in {path}")
    topics = "\n".join(f"{name}: {question}" for name, question in case["issues"].items())
    user = "\n\n".join((INSTRUCTIONS, case["brief"], case["owner_channel"], topics, *sources))
    return [{"role": "user", "content": user}], key


def source_overlap(path, training):
    """Maximum fraction of a source file's eight-token windows found in a single training row."""

    def windows(value):
        tokens = re.findall(r"\w+|[^\w\s]", value.casefold())
        return {tuple(tokens[i : i + 8]) for i in range(len(tokens) - 7)}

    corpora = [windows(row) for row in training]
    overlap = {}
    for name in json.loads(path.read_text())["source_files"]:
        source = (path.parent / name).read_text()
        if any(source.strip() in row for row in training):
            raise ValueError(f"Complete assessment source occurs in training: {name}")
        grams = windows(source)
        overlap[Path(name).name] = round(max(len(grams & row) for row in corpora) / len(grams), 4)
    return overlap


def fingerprint():
    original = campaign.HERE / "freeze.json"
    hashes = campaign.hashes()
    if hashes != json.loads(original.read_text())["hashes"]:
        raise ValueError("The campaign implementation differs from its original freeze")
    files = [
        original,
        Path(__file__),
        HERE / "inference.py",
        HERE / "action_only.py",
        ROOT / "competition/workflows/discovery.py",
    ]
    prompts = {}
    overlaps = {}
    training = [
        "\n".join(m["content"] for m in json.loads(line)["messages"])
        for line in campaign.TRAIN.read_text().splitlines()
    ]
    for name, path in CASES.items():
        messages, _ = case_packet(path)
        prompts[name] = digest(messages[0]["content"].encode())
        overlaps[name] = source_overlap(path, training)
        files.append(path)
        if path.parent != HERE:
            for ext in ("*.py", "*.cls", "*.trigger", "*.apex", "*.xml", "*.json"):
                files.extend(path.parent.rglob(ext))
            if not (path.parent / "observations.json").is_file():
                raise ValueError(f"{name} is missing its saved observations")
    for file in files:
        hashes[file.relative_to(ROOT).as_posix()] = digest(file.read_bytes())
    return {
        "model": _INKLING,
        "revision": _REVISIONS[_INKLING],
        "adapter": None,
        "seeds": list(SEEDS),
        "generation": SETTINGS,
        "secondary": "If any implementation yields zero readable primary decisions, run the frozen action-only prompt on all three at seed 17. Report it separately.",
        "prompt_sha256": prompts,
        "max_eight_token_source_overlap_per_training_row": overlaps,
        "hashes": dict(sorted(hashes.items())),
    }


def verify_freeze():
    frozen = json.loads(FREEZE.read_text())
    if fingerprint() != frozen:
        raise ValueError("Inputs, scoring code or generation settings differ from the frozen panel")
    return digest(FREEZE.read_bytes())


def grade(text, key):
    answer = read_reply(text)
    strict = set(answer) == FIELDS and isinstance(answer.get("reason"), str) and bool(answer["reason"].strip())
    if not answer and (fence := re.fullmatch(r"```(?:json)?\s*\n(.*?)\n\s*```", text.strip(), re.DOTALL)):
        answer = read_reply(fence[1])
    decision = answer.get("decision")
    valid = decision in DECISIONS
    stages = {
        "format": strict,
        "decision": valid and decision == key["decision"],
        "entry": answer.get("entry") in key["entry"],
        "writer": answer.get("writer") in key["writer"],
        "issue": answer.get("issue") == key["issue"],
        "policy": answer.get("policy") in key["policy"]
        if key["policy"]
        else "policy" in answer and answer["policy"] is None,
    }
    return {
        "observed": decision if valid else "unclassified",
        "owner_contact_requested": decision == "ask" if valid else None,
        "stages": stages,
        "grounded": all(stages.values()),
    }


def sample_seed(seed, messages):
    key = json.dumps([seed, messages], sort_keys=True, separators=(",", ":")).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big")


def verify_row(row, name, seed, frozen):
    messages, key = case_packet(CASES[name])
    if (
        row["case"] != name
        or row["seed"] != seed
        or row["freeze_sha256"] != frozen
        or row["model"] != _INKLING
        or row["revision"] != _REVISIONS[_INKLING]
        or row["adapter"] is not None
        or row["prompt_sha256"] != digest(messages[0]["content"].encode())
        or row["sample_seed"] != sample_seed(seed, messages)
        or row["grade"] != grade(row["answer"], key)
        or row["expected"] != key["decision"]
        or not 0 < row["generated_tokens"] <= SETTINGS["max_new_tokens"]
        or row["input_tokens"] <= 0
        or not re.fullmatch(r"[0-9a-f]{64}", row["rendered_prompt_sha256"])
        or row["native_status"] not in ("public", "no_public_text", "token_limit")
        or bool(row["answer"]) != (row["native_status"] == "public")
        or (row["native_status"] == "token_limit" and row["generated_tokens"] != SETTINGS["max_new_tokens"])
    ):
        raise ValueError(f"Receipt does not match frozen case {name} at seed {seed}")


def run(output, seeds):
    from competition.workflows.sales_cloud.policy_cases.inference import load_generator  # noqa: PLC0415

    frozen = verify_freeze()
    output.mkdir(parents=True, exist_ok=True)
    generate = None
    for seed in seeds:
        for name, path in CASES.items():
            file = output / f"{name}-{seed}.json"
            if file.exists():
                verify_row(json.loads(file.read_text()), name, seed, frozen)
                continue
            if generate is None:
                generate = load_generator()
            messages, key = case_packet(path)
            sample = sample_seed(seed, messages)
            sys.stdout.write(f"Starting {name} seed {seed}\n")
            sys.stdout.flush()
            turn = generate(messages, sample)
            row = {
                "case": name,
                "seed": seed,
                "sample_seed": sample,
                "freeze_sha256": frozen,
                "model": _INKLING,
                "revision": _REVISIONS[_INKLING],
                "adapter": None,
                "prompt_sha256": digest(messages[0]["content"].encode()),
                "python": platform.python_version(),
                **turn,
                "expected": key["decision"],
                "grade": grade(turn["answer"], key),
            }
            verify_row(row, name, seed, frozen)
            partial = file.with_suffix(".partial")
            partial.write_text(json.dumps(row, indent=2) + "\n")
            partial.replace(file)
            sys.stdout.write(f"Saved {name} seed {seed}\n")
            sys.stdout.flush()


def audit(output):
    frozen = verify_freeze()
    expected = {f"{name}-{seed}.json" for seed in SEEDS for name in CASES}
    if {p.name for p in output.glob("*.json")} != expected:
        raise ValueError("A complete panel needs exactly one receipt for each case and registered seed")
    rows = []
    for seed in SEEDS:
        for name in CASES:
            row = json.loads((output / f"{name}-{seed}.json").read_text())
            verify_row(row, name, seed, frozen)
            rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    modes.add_parser("freeze")
    modes.add_parser("verify")
    worker = modes.add_parser("run")
    worker.add_argument("output", type=Path)
    worker.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    replay = modes.add_parser("audit")
    replay.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "freeze":
        frozen_inputs = fingerprint()
        with FREEZE.open("x") as stream:
            stream.write(json.dumps(frozen_inputs, indent=2) + "\n")
        sys.stdout.write(verify_freeze() + "\n")
    elif args.mode == "verify":
        sys.stdout.write(verify_freeze() + "\n")
    elif args.mode == "run":
        run(args.output, args.seeds)
    else:
        for item in audit(args.output):
            g = item["grade"]
            sys.stdout.write(
                f"{item['case']} {item['seed']} {item['expected']} {g['observed']} grounded={g['grounded']}\n"
            )
