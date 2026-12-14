"""Package the registered evidence worker and run it in one private Modal sandbox."""

import argparse
import ast
import asyncio
import hashlib
import importlib.util
import json
import os
import re
import shlex
import uuid
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from .evaluate import replay

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
PREFIX = "competition.workflows.sales_cloud.evidence_pilot"
IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PANEL = ("presentations.jsonl", "adjudication.json", "registration.json")
ROOT_MODULES = (f"{PREFIX}.evaluate", f"{PREFIX}.training.generation", f"{PREFIX}.training.runner")
INPUT_SOURCES = (
    "competition/workflows/sales_cloud/evidence_pilot/training/train.yaml",
    "competition/workflows/sales_cloud/training_variants/variants.json",
)
MAX_MINUTES = 40
CAP = Decimal("50")
GPU = "H200"
CPU = (8.0, 8.0)
MEMORY = (96 * 1024, 96 * 1024)
REMOTE_SOURCE = "/tmp/evidence-pilot-source"
REMOTE_ZIP = "/tmp/evidence-pilot.zip"
REMOTE_VOLUME = "/pilot-storage"
MARGIN_MINUTES = 5


def python_sources():
    pending = list(ROOT_MODULES)
    checked = set()
    files = set()
    while pending:
        name = pending.pop()
        if not name.startswith("competition.") or name in checked:
            continue
        checked.add(name)
        parts = name.split(".")
        pending.extend(".".join(parts[:i]) for i in range(2, len(parts)))
        module = REPO.joinpath(*parts)
        initializer = module / "__init__.py"
        if initializer.is_file():
            file, package = initializer, name
        else:
            file, package = module.with_suffix(".py"), name.rpartition(".")[0]
        if not file.is_file():
            continue
        if file.resolve() != file or not file.is_relative_to(REPO / "competition"):
            raise ValueError(f"Unexpected Python source path: {file}")
        files.add(file)
        for node in ast.walk(ast.parse(file.read_bytes(), filename=str(file))):
            if isinstance(node, ast.Import):
                pending.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                source = node.module or ""
                if node.level:
                    source = importlib.util.resolve_name("." * node.level + source, package)
                pending.append(source)
                pending.extend(f"{source}.{alias.name}" for alias in node.names)
    initializer = REPO / "competition/__init__.py"
    if initializer.is_file():
        files.add(initializer)
    return sorted(files)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def package(panel, destination):
    panel = panel.resolve()
    inputs = {p.relative_to(REPO).as_posix(): p for p in python_sources()}
    inputs.update({name: REPO / name for name in INPUT_SOURCES})
    inputs.update({f"panel/{name}": panel / name for name in PANEL})
    manifest = {}
    with ZipFile(destination, "x") as archive:
        for name, path in sorted(inputs.items()):
            if not path.is_file() or path.is_symlink():
                raise ValueError(f"Expected regular input file: {path}")
            data = path.read_bytes()
            if len(data) > 16 * 1024 * 1024:
                raise ValueError(f"Input exceeds the size limit: {name}")
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            entry.external_attr = 0o100600 << 16
            archive.writestr(entry, data)
            manifest[name] = digest(data)
    return {"archive_sha256": digest(destination.read_bytes()), "files": manifest}


PRICE_URL = "https://modal.com/pricing"
H200_PER_SEC = Decimal("0.001386")
CPU_PER_SEC = Decimal("0.00003942")
GIB_PER_SEC = Decimal("0.00000667")
ANCILLARY_RESERVE_USD = Decimal("1")
APP_NAME = "rebase-evidence-pilot"
WORKSPACE = "mdegoll"
FIT_STEPS = 42
CHECKPOINT = f"fit/checkpoint-{FIT_STEPS}"
ARTIFACTS = (
    "run.json",
    "hardware.json",
    "base-readiness.json",
    "base-calibration.json",
    "calibration.json",
    "base.jsonl",
    "adapted.jsonl",
    "preflight.log",
    "base.log",
    "mask-audit.log",
    "halo-sft.log",
    "adapted.log",
    "held-out.log",
    "data/inputs.json",
    "data/mask-audit.json",
    "exam/base.jsonl",
    "exam/adapter.jsonl",
    "exam/report.json",
    f"{CHECKPOINT}/trainer_state.json",
)
RECEIPT_MAX = 25 * 1024 * 1024


def price(minutes, previous):
    if not MARGIN_MINUTES < minutes <= MAX_MINUTES:
        raise ValueError(f"Run duration must exceed {MARGIN_MINUTES} and stay at or below {MAX_MINUTES} minutes")
    if not previous.is_finite() or previous < 0:
        raise ValueError("Supply the gross total of all prior pilot attempts")
    rate = 60 * (H200_PER_SEC + Decimal(str(CPU[1])) * CPU_PER_SEC + Decimal(MEMORY[1] // 1024) * GIB_PER_SEC)
    compute_bound = rate * minutes
    total = compute_bound + ANCILLARY_RESERVE_USD + previous
    if total > CAP:
        raise ValueError(f"The worst-case aggregate ${total} exceeds the ${CAP} pilot cap")
    return {
        "pricing_source": PRICE_URL,
        "minutes": minutes,
        "gross_per_minute": str(rate),
        "prior_gross_usd": str(previous),
        "compute_bound_usd": str(compute_bound),
        "additional_storage_and_transfer_reserve_usd": str(ANCILLARY_RESERVE_USD),
        "aggregate_bound_usd": str(total),
        "pilot_cap_usd": str(CAP),
    }


def verify_archive(path, expected_sha256):
    hash_value = digest(path.read_bytes())
    if hash_value != expected_sha256:
        raise ValueError("Archive hash differs from the locally audited payload")
    sources = {p.relative_to(REPO).as_posix(): p for p in python_sources()}
    sources.update({name: REPO / name for name in INPUT_SOURCES})
    with ZipFile(path) as archive:
        names = archive.namelist()
        permitted = set(sources) | {f"panel/{name}" for name in PANEL}
        if len(names) != len(permitted) or set(names) != permitted:
            raise ValueError("Unexpected or duplicate paths in worker archive")
        for member in archive.infolist():
            if member.file_size > 16 * 1024 * 1024:
                raise ValueError(f"Archive entry exceeds the limit: {member.filename}")
        for name, file in sources.items():
            if archive.read(name) != file.read_bytes():
                raise ValueError(f"The archived implementation differs from the audited checkout: {name}")
    return hash_value


def verify_workspace():
    import modal  # noqa: PLC0415
    from modal.config import Config, _lookup_workspace  # noqa: PLC0415

    if modal.__version__ != "1.7.0":
        raise ValueError("Use Modal 1.7.0 with a credential for the mdegoll workspace")
    config = Config()
    workspace = asyncio.run(
        _lookup_workspace(
            config.get("server_url"),
            token_id=config.get("token_id"),
            token_secret=config.get("token_secret"),
            oauth_refresh_token=config.get("oauth_refresh_token"),
            oauth_client_id=config.get("oauth_client_id"),
            oauth_jwt_key=config.get("oauth_jwt_key"),
        )
    ).username
    if workspace != WORKSPACE:
        raise ValueError("The selected credential does not belong to the mdegoll workspace")
    return modal, modal.Client.from_env()


def write_record(path, data):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(data, indent=2) + "\n")
    pending.replace(path)


def archive_panel(archive_path, local_run):
    panel = local_run / "panel"
    panel.mkdir(parents=True, mode=0o700)
    hashes = {}
    with ZipFile(archive_path) as archive:
        for name in PANEL:
            data = archive.read(f"panel/{name}")
            (panel / name).write_bytes(data)
            hashes[name] = digest(data)
    return hashes


def verify_exam(local_run, phase, worker):
    panel = local_run / "panel"
    panel_hashes = phase.get("panel_sha256")
    if not panel_hashes:
        # Early launcher receipts stored the ZIP hash. The frozen manifest binds it to all three panel files.
        payload = json.loads((HERE / "results/payload.json").read_text())
        if phase.get("archive_sha256") != payload["archive_sha256"]:
            raise FileNotFoundError("The receipt has no matching archived panel identity")
        panel_hashes = {name: payload["files"][f"panel/{name}"] for name in PANEL}
        panel = HERE / "fixtures"
    if {name: digest((panel / name).read_bytes()) for name in PANEL} != panel_hashes:
        raise ValueError("The local panel differs from the launch archive")
    if worker.get("checkpoint") != CHECKPOINT or worker["stages"].get("halo-sft", {}).get("status") != "completed":
        raise ValueError("The worker did not record the registered fit")
    state = json.loads((local_run / CHECKPOINT / "trainer_state.json").read_text())
    if state["global_step"] != FIT_STEPS:
        raise ValueError("The saved checkpoint did not reach the registered update count")
    fit_identity = worker.get("adapter_sha256")
    if (
        not isinstance(fit_identity, dict)
        or set(fit_identity) != {"adapter_config.json", "adapter_model.safetensors"}
        or any(
            not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in fit_identity.values()
        )
    ):
        raise ValueError("The worker receipt has no valid fitted adapter identity")
    exam = local_run / "exam"
    recorded = json.loads((exam / "report.json").read_text())
    scored = replay(panel, exam)
    if (
        scored["mode"] != "native_committed"
        or scored["sessions"] != 32
        or json.dumps(scored, sort_keys=True) != json.dumps(recorded, sort_keys=True)
    ):
        raise ValueError("The report does not match a complete replay of the registered comparison")
    first_adapter_row = json.loads((exam / "adapter.jsonl").read_text().splitlines()[0])
    # Replay has already established a single adapter identity across every turn.
    if first_adapter_row["first"]["adapter"] != fit_identity:
        raise ValueError("The evaluated adapter differs from the worker's fitted adapter")


def resolve_status(phase, local_run):
    """Derive the paid outcome from the exit code and the evidence available locally."""
    exit_code = phase.get("exit_code")
    if exit_code is not None and exit_code != 0:
        return {"status": "failed", "status_reason": f"Worker exited with code {exit_code}"}
    try:
        worker = json.loads((local_run / "run.json").read_text())
    except FileNotFoundError:
        previous = phase.get("status")
        if exit_code is None and previous in {"reserved", "running", "failed"}:
            return {"status": previous, "status_reason": phase.get("error")}
        return {"status": "pending_evidence", "status_reason": "Worker run.json has not been collected"}
    except (ValueError, OSError) as error:
        return {"status": "invalid_evidence", "status_reason": f"Cannot read worker receipt ({type(error).__name__})"}
    if not isinstance(worker, dict):
        return {"status": "invalid_evidence", "status_reason": "Worker run.json is not an object"}
    status = worker.get("status")
    if status == "blocked":
        return {"status": "blocked", "status_reason": worker.get("reason") or "Worker readiness gate blocked the fit"}
    if status == "failed":
        return {"status": "failed", "status_reason": worker.get("message") or worker.get("error") or "Worker failed"}
    if status == "running":
        if exit_code is None and phase.get("status") in {"running", "failed"}:
            return {"status": phase["status"], "status_reason": phase.get("error")}
        return {"status": "pending_evidence", "status_reason": "Final worker run.json has not been collected"}
    if status != "completed":
        return {"status": "invalid_evidence", "status_reason": "Unknown worker receipt status"}
    try:
        if worker.get("stages", {}).get("held-out", {}).get("status") != "completed":
            return {"status": "pending_evidence", "status_reason": "Worker did not record a completed held-out stage"}
        verify_exam(local_run, phase, worker)
    except FileNotFoundError as error:
        item = error.filename or str(error)
        return {"status": "pending_evidence", "status_reason": f"Missing comparison evidence: {item}"}
    except (AttributeError, KeyError, IndexError, OSError, TypeError, ValueError) as error:
        return {"status": "invalid_evidence", "status_reason": str(error)}
    return {"status": "completed", "status_reason": None}


def collect(volume, remote_path, local_root):
    from modal.exception import NotFoundError  # noqa: PLC0415

    retrieved, unavailable = [], []
    local_root.mkdir(exist_ok=True)
    for name in ARTIFACTS:
        target = local_root / name
        temp = target.with_suffix(".part")
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            with temp.open("wb") as output:
                written = 0
                for chunk in volume.read_file(str(remote_path / name)):
                    written += len(chunk)
                    if written > RECEIPT_MAX:
                        raise ValueError(f"Receipt is larger than the retrieval limit: {name}")
                    output.write(chunk)
            temp.replace(target)
            retrieved.append(name)
        except (FileNotFoundError, NotFoundError):
            unavailable.append(name)
        finally:
            temp.unlink(missing_ok=True)
    return {"retrieved": retrieved, "unavailable": unavailable}


def report_billing(app, record):
    created = datetime.fromisoformat(record["started_utc"])
    since = created.replace(minute=0, second=0, microsecond=0)
    groups = list(app.sandboxes.stats(since=since, tags={"evidence_run": record["run_id"]}))
    return {
        "basis": "Modal Sandbox cost accounting, gross before credits",
        "provider_rows_available": bool(groups),
        "provider_gross_usd": str(sum((g.cost for g in groups), Decimal())) if groups else None,
        "groups": [{k: str(v) for k, v in group.cost_by_resource.items()} for group in groups],
    }


def worker_command(remote_path, payment, cache):
    output = PurePosixPath(REMOTE_VOLUME) / remote_path
    paths = [REMOTE_SOURCE, "/tmp/evidence-cache", "/tmp/evidence-datasets"]
    hf_home = "/tmp/evidence-cache"
    if cache:
        hf_home = "/model-cache"
    command = [
        "python",
        "-m",
        f"{PREFIX}.training.runner",
        "run",
        str(output),
        "--minutes",
        str(payment["minutes"] - MARGIN_MINUTES),
        "--rate",
        payment["gross_per_minute"],
        "--cap",
        str(CAP),
        "--sft-script",
        "/workspace/scripts/training/sft.py",
        "--after-gate",
        "python",
        "-m",
        f"{PREFIX}.evaluate",
        "compare",
        f"{REMOTE_SOURCE}/panel",
    ]
    line = "\n".join(
        (
            "set -eu",
            "umask 077",
            shlex.join(["mkdir", "-p", *paths, str(output.parent)]),
            shlex.join(["python", "-m", "zipfile", "-e", REMOTE_ZIP, REMOTE_SOURCE]),
            "exec " + shlex.join(command),
        )
    )
    env = {
        "PYTHONPATH": f"{REMOTE_SOURCE}:/workspace",
        "HF_HOME": hf_home,
        "HF_DATASETS_CACHE": "/tmp/evidence-datasets",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONUNBUFFERED": "1",
    }
    if cache:
        env["HF_HUB_OFFLINE"] = "1"
    return line, env


def launch(options):
    if not options.execute:
        raise ValueError("Add --execute only after auditing the ZIP and approving this paid launch")
    payment = price(options.minutes, options.prior_gross_usd)
    archive_sha = verify_archive(options.archive, options.sha256)
    modal, client = verify_workspace()
    app = modal.App.lookup(
        APP_NAME,
        client=client,
        environment_name=options.environment,
        create_if_missing=options.create_storage,
    )
    volume = modal.Volume.from_name(
        options.output_volume,
        client=client,
        environment_name=options.environment,
        create_if_missing=options.create_storage,
    ).hydrate()
    mounts = {REMOTE_VOLUME: volume}
    if options.cache_subpath and not options.cache_volume:
        raise ValueError("A cache subpath requires an existing cache volume")
    if options.cache_volume:
        cache = modal.Volume.from_name(
            options.cache_volume, client=client, environment_name=options.environment
        ).hydrate()
        mounts["/model-cache"] = cache.with_mount_options(read_only=True, sub_path=options.cache_subpath)
    run_id = f"evidence-{uuid.uuid4().hex[:16]}"
    local_root = options.local_root.resolve()
    local_root.mkdir(parents=True, exist_ok=True)
    lock = local_root / "active-launch"
    lock.mkdir()
    remote_path = PurePosixPath("runs") / run_id
    phase = {
        **payment,
        "started_utc": datetime.now(UTC).isoformat(),
        "archive_sha256": archive_sha,
        "workspace": WORKSPACE,
        "environment": options.environment,
        "app": APP_NAME,
        "output_volume": options.output_volume,
        "remote_path": str(remote_path),
        "run_id": run_id,
        "gpu": GPU,
        "cpu": CPU,
        "memory_mib": MEMORY,
        "image": IMAGE,
        "sandbox_id": None,
        "status": "reserved",
    }
    record = local_root / f"{run_id}.json"
    worker = None
    try:
        # A prior reservation stays billable at its bound until reconciled outside this ledger.
        earlier = [json.loads(p.read_text()) for p in local_root.glob("evidence-*.json")]
        reserved = sum((Decimal(p["compute_bound_usd"]) + ANCILLARY_RESERVE_USD for p in earlier), Decimal())
        if Decimal(payment["aggregate_bound_usd"]) + reserved > CAP:
            raise ValueError("Prior local reservations plus this launch exceed the pilot cap")
        phase["prior_local_reserved_usd"] = str(reserved)
        phase["aggregate_bound_usd"] = str(Decimal(payment["aggregate_bound_usd"]) + reserved)
        local_run = local_root / run_id
        phase["panel_sha256"] = archive_panel(options.archive, local_run)
        write_record(record, phase)
        script, env = worker_command(remote_path, payment, options.cache_volume)
        image = modal.Image.from_registry(IMAGE).add_local_file(options.archive, REMOTE_ZIP)
        worker = modal.Sandbox.create(
            "/bin/bash",
            "-c",
            script,
            app=app,
            name=run_id,
            tags={"evidence_run": run_id},
            image=image,
            env=env,
            gpu=GPU,
            cpu=CPU,
            memory=MEMORY,
            timeout=options.minutes * 60,
            workdir="/workspace",
            volumes=mounts,
            client=client,
        )
        phase["sandbox_id"] = worker.object_id
        phase["status"] = "running"
        write_record(record, phase)
        print(json.dumps({"run_id": run_id, "sandbox_id": worker.object_id, "receipt": str(record)}), flush=True)  # noqa: T201
        worker.wait(raise_on_termination=False)
        phase["exit_code"] = worker.returncode
        try:
            (local_run / "sandbox.stdout").write_text(worker.stdout.read())
            (local_run / "sandbox.stderr").write_text(worker.stderr.read())
        except Exception as error:  # Provider logs can take longer to become available than the volume.
            phase["sandbox_log_error"] = type(error).__name__
        try:
            phase["artifacts"] = collect(volume, remote_path, local_run)
        except Exception as error:
            phase["artifact_collection_error"] = type(error).__name__
        phase.update(resolve_status(phase, local_run))
        try:
            phase["billing"] = report_billing(app, phase)
        except Exception as error:
            phase["billing_query_error"] = type(error).__name__
    except BaseException as error:
        phase.update(status="failed", error=type(error).__name__)
        raise
    finally:
        try:
            if worker is not None:
                worker.terminate(wait=True)
        except Exception as error:
            phase["termination_error"] = type(error).__name__
            raise
        finally:
            if record.exists():
                write_record(record, phase)
            lock.rmdir()
    return phase


def reconcile(receipt, *, download=False):
    data = json.loads(receipt.read_text())
    run_id = data["run_id"]
    if not re.fullmatch(r"evidence-[a-f0-9]{16}", run_id):
        raise ValueError("Invalid evidence run ID")
    modal, client = verify_workspace()
    if download:
        volume = modal.Volume.from_name(
            data["output_volume"], client=client, environment_name=data["environment"]
        ).hydrate()
        local_run = receipt.parent / run_id
        try:
            data["artifacts"] = collect(volume, PurePosixPath("runs") / run_id, local_run)
        except Exception as error:
            data["artifact_collection_error"] = type(error).__name__
        else:
            data.pop("artifact_collection_error", None)
        data.update(resolve_status(data, local_run))
    else:
        app = modal.App.lookup(APP_NAME, client=client, environment_name=data["environment"])
        data["billing"] = report_billing(app, data)
    write_record(receipt, data)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="operation", required=True)
    build = commands.add_parser("package")
    build.add_argument("panel", type=Path)
    build.add_argument("archive", type=Path)
    plan = commands.add_parser("plan")
    start = commands.add_parser("launch")
    for action in (plan, start):
        action.add_argument("--minutes", type=int, default=40)
        action.add_argument("--prior-gross-usd", type=Decimal, required=True)
    start.add_argument("archive", type=Path)
    start.add_argument("--sha256", required=True)
    start.add_argument("--environment", required=True)
    start.add_argument("--output-volume", required=True)
    start.add_argument(
        "--create-storage", action="store_true", help="Authorize creating the private app/volume if absent"
    )
    start.add_argument("--cache-volume")
    start.add_argument("--cache-subpath")
    start.add_argument("--local-root", type=Path, required=True)
    start.add_argument("--execute", action="store_true")
    for command in ("billing", "collect"):
        commands.add_parser(command).add_argument("receipt", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.operation == "package":
        result = package(args.panel, args.archive)
    elif args.operation == "plan":
        result = price(args.minutes, args.prior_gross_usd)
    elif args.operation == "launch":
        result = launch(args)
    else:
        result = reconcile(args.receipt, download=(args.operation == "collect"))
    print(json.dumps(result, indent=2))  # noqa: T201
    if args.operation == "launch" and result["status"] != "completed":
        raise SystemExit(result.get("exit_code") or 1)


if __name__ == "__main__":
    main()
