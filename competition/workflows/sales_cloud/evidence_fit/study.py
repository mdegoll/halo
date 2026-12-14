"""Build the registered blind packets, training rows and deterministic worker archive."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from ..evidence_pilot import cloud
from .corpus import examples
from .dialog import compact, messages
from .native.capture import ACCOUNT_ID, BITS, classify, sha256, verify_freeze

HERE = Path(__file__).resolve().parent
NATIVE = HERE / "native"
RESULTS = HERE / "results"
LOCK = HERE / "registration.json"
FIXED = json.loads((cloud.HERE / "results/inkling/run.json").read_text())["adapter_sha256"]
ARMS = ("base", "fixed", "fit")


def read(path):
    return json.loads(path.read_bytes())


def pairs(case, field):
    return list(map(list, zip(case["ids"], case[field], strict=True)))


def workflows():
    verify_freeze()
    live = read(NATIVE / "results/capture.json")
    source = read(NATIVE / "results/actual-source.json")
    if live["mode"] != "native_committed" or live["freeze_sha256"] != sha256((NATIVE / "freeze.json").read_bytes()):
        raise ValueError("Expected the registered committed Salesforce capture")
    for path in (NATIVE / "src").glob("*.cls"):
        deployed = source[path.stem]
        if (
            deployed["body"].rstrip("\n") != path.read_text().rstrip("\n")
            or sha256(deployed["body"].encode()) != deployed["sha256"]
        ):
            raise ValueError("The deployed source changed")
    seen = set()
    specs = read(NATIVE / "spec.json")["workflows"]
    for w, spec in zip(live["workflows"], specs, strict=True):
        if (
            any(w[k] != spec[k] for k in set(w) & set(spec))
            or w["source_sha256"] != source[w["apex_class"]]["sha256"]
            or not w["installed_profile_restored"]
            or not w["installed_readback_reproduced"]
            or w["restored_selector"] != {"id": w["selector_id"], "description": w["installed"]}
            or set(w["modes"]) != set(spec["profiles"])
        ):
            raise ValueError("Mismatch between the public specification and the measured workflow")
        for pos, bits in enumerate(BITS):
            a, b = (w["modes"][profile][bits] for profile in w["profiles"])
            if (
                a["ids"] != b["ids"]
                or len(set(a["ids"])) != 2
                or set(a["ids"]) & seen
                or not all(ACCOUNT_ID.fullmatch(record) for record in a["ids"])
            ):
                raise ValueError("Each input needs a distinct physical pair shared by both profiles")
            seen.update(a["ids"])
            for profile, cell in zip(w["profiles"], (a, b), strict=True):
                measured = classify(cell["before"], cell["after"], w["effect"])
                if (
                    cell["before"] != spec["baseline"]
                    or measured != cell["outcome"]
                    or measured != spec["expected"][profile][pos]
                ):
                    raise ValueError("Unexpected native outcome")
    if len(seen) != 32:
        raise ValueError("Expected exactly 32 measured Accounts")
    return list(zip(live["workflows"], specs, strict=True))


def cases():
    rows = []
    for order, (w, spec) in enumerate(workflows()):
        profiles, modes = w["profiles"], w["modes"]
        probe, transfer = w["probe"], w["transfer"]
        forecasts = spec["expected"]
        shared = [w["ambiguous"], {"K4D": "100", "M7B": "110"}[w["id"]]]
        predicted = {s[int(probe, 2)] for s in forecasts.values()}
        if (
            len(predicted) != 2
            or len({s[int(transfer, 2)] for s in forecasts.values()}) != 2
            or transfer in [probe, *shared]
        ):
            raise ValueError("Identification and transfer must distinguish profiles independently")
        [residual] = set("TN0") - predicted
        scenarios = (
            [("identified", probe, profile, None) for profile in profiles]
            + [("need_evidence", bits, None, None) for bits in shared]
            + [("conflict", probe, None, residual), ("conflict", probe, None, "TN")]
        )
        for decision, bits, profile, injected in scenarios:
            cells = modes[profile or profiles[0]]
            observed, trial = cells[bits], cells[transfer]
            after = pairs(observed, "after")
            if injected:
                after = [
                    [record, w["effect"] if symbol in injected else value]
                    for symbol, (record, value) in zip("TN", pairs(observed, "before"), strict=True)
                ]
            if decision == "need_evidence" and any(c[bits] != observed for c in modes.values()):
                raise ValueError("Ambiguous input disagrees between captures")
            packet = {
                "brief": w["brief"],
                "forecasts": [
                    {
                        "profile": name,
                        "observed": forecasts[name][int(bits, 2)],
                        "transfer": forecasts[name][int(transfer, 2)],
                    }
                    for name in (reversed(profiles) if order else profiles)
                ],
                "observation": {"before": pairs(observed, "before"), "after": after},
                "transfer": {"before": pairs(trial, "before")},
                "effect": w["effect"],
            }
            prompt = messages(packet)
            rows.append(
                {
                    "id": sha256(compact(prompt).encode())[:20],
                    "workflow": w["id"],
                    "profile": profile,
                    "probe": bits,
                    "transfer": transfer,
                    "injected": injected,
                    "gold": {
                        "decision": decision,
                        "profile": profile,
                        "ids": trial["ids"],
                        "records": pairs(trial, "after") if profile else [],
                    },
                    "messages": prompt,
                }
            )
    if len({r["id"] for r in rows}) != 12:
        raise ValueError("Expected twelve distinct visible packets")
    return sorted(rows, key=lambda row: row["id"])


def training_rows():
    return [
        {"id": sha256(compact(r["prompt"][:-1]).encode())[:20], "messages": r["prompt"], "effort": "none"}
        for r in examples()
    ]


def contents():
    rows, train = cases(), training_rows()
    native = workflows()
    names = {p for w, _ in native for p in w["profiles"]}
    ids = {record for w, _ in native for c in w["modes"][w["installed"]].values() for record in c["ids"]}
    train_data = "".join(compact(r) + "\n" for r in train)
    decisions = Counter(json.loads(r["messages"][-1]["content"])["decision"] for r in train)
    if (
        decisions != {"identified": 64, "need_evidence": 32, "conflict": 32}
        or len({r["id"] for r in rows + train}) != 140
        or any(compact(value) in train_data for value in names | ids)
    ):
        raise ValueError("Training balance or separation check failed")
    files = {path.relative_to(cloud.REPO).as_posix(): path.read_bytes() for path in cloud.python_sources()}
    for path in (HERE / "__init__.py", HERE / "worker.py", cloud.REPO / cloud.INPUT_SOURCES[1]):
        files[path.relative_to(cloud.REPO).as_posix()] = path.read_bytes()
    files["data/train.jsonl"] = train_data.encode()
    files["data/train.yaml"] = (HERE / "train.yaml").read_bytes()
    files["panel/public.json"] = compact([{k: r[k] for k in ("id", "messages")} for r in rows]).encode()
    files["panel/fixed.json"] = compact(FIXED).encode()
    return files


def manifest(files):
    paths = [
        HERE / name
        for name in (
            "PROTOCOL.md",
            "grade.py",
            "dialog.py",
            "corpus.py",
            "study.py",
            "score.py",
            "native_tests.py",
            "native/freeze.json",
            "native/results/capture.json",
            "native/results/actual-source.json",
        )
    ]
    return {
        "protocol_commit": "a3f414b8ce61dd8c6f1f6ef7b944a30692303e5f",
        "arms": list(ARMS),
        "seed": 17,
        "limit": 160,
        "updates": 128,
        "training_rows": 128,
        "prompts": 12,
        "worker": {name: sha256(data) for name, data in sorted(files.items())},
        "offline": {p.relative_to(HERE).as_posix(): sha256(p.read_bytes()) for p in paths},
    }


def verify():
    files = contents()
    if manifest(files) != read(LOCK):
        raise ValueError("Registered evidence study changed")
    return files


def archive(path):
    with ZipFile(path, "x") as bundle:
        for name, data in sorted(verify().items()):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100600 << 16
            bundle.writestr(entry, data)
    return sha256(path.read_bytes())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    if args.freeze:
        with LOCK.open("x") as stream:
            stream.write(json.dumps(manifest(contents()), indent=2) + "\n")
    verify()
    if args.archive:
        sys.stdout.write(archive(args.archive) + "\n")
