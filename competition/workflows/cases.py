"""Original synthetic process evidence shared by the discovery and redesign tasks."""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass

from competition.workflows.transfer import PACKETS


@dataclass(frozen=True)
class Process:
    name: str
    ready: str
    exception: str
    approval: str
    meaning: str


# Keep entire processes and their evidence renderers in a single partition.
PROCESSES = {
    "train": (
        Process(
            "Invoice payment",
            "match_complete",
            "disputed_amount",
            "controller_signoff",
            "the order, receipt and invoice totals agree",
        ),
        Process(
            "Field service dispatch",
            "parts_staged",
            "restricted_site",
            "dispatcher_signoff",
            "all parts on the service order are available",
        ),
        Process(
            "Travel reimbursement",
            "receipts_checked",
            "policy_exception",
            "manager_signoff",
            "a receipt covers each claimed expense",
        ),
        Process(
            "Return merchandise",
            "item_received",
            "late_return",
            "returns_lead_signoff",
            "intake has scanned every item on the return",
        ),
    ),
    "dev": (
        Process(
            "Subscription credit",
            "ledger_matched",
            "prior_credit",
            "billing_lead_signoff",
            "the credit request matches a settled ledger entry",
        ),
        Process(
            "Equipment reservation",
            "gear_reserved",
            "after_hours",
            "shift_lead_signoff",
            "the warehouse has assigned every requested unit",
        ),
    ),
    "test": (
        Process(
            "Supplier onboarding",
            "file_complete",
            "nonstandard_terms",
            "sourcing_signoff",
            "the signed agreement and supplier record have arrived",
        ),
        Process(
            "Warranty replacement",
            "claim_verified",
            "repeat_claim",
            "warranty_lead_signoff",
            "the serial number and proof of purchase match",
        ),
        Process(
            "Freight booking",
            "capacity_confirmed",
            "oversize_load",
            "planning_signoff",
            "the carrier has confirmed space for the entire consignment",
        ),
    ),
}
POLICIES = ("always", "exceptions", "never", "standard")


def permitted(policy: str, ready: bool, exception: bool, approval: bool) -> bool:
    """Reference release decision. An approved request still needs its prerequisite."""
    needs_signoff = {"always": True, "exceptions": exception, "never": False, "standard": not exception}[policy]
    return ready and (not needs_signoff or approval)


@dataclass(frozen=True)
class Case:
    case_id: str
    split: str
    family: str
    ready: str
    exception: str
    approval: str
    intake: str
    evidence: tuple[str, ...]
    authority: str
    policy: str
    challenge_seed: int
    approved_wording: str | None = None

    def contract(self) -> str:
        return self.approved_wording or _contract(self.ready, self.exception, self.approval, self.policy)


def _contract(ready: str, exception: str, approval: str, policy: str) -> str:
    scope = {
        "always": f"Every eligible request needs {approval}.",
        "exceptions": f"Only eligible requests with {exception} need {approval}.",
        "standard": f"Only eligible requests without {exception} need {approval}.",
        "never": f"Eligible requests can proceed regardless of {approval}.",
    }[policy]
    return f"Hold every request until {ready}. {scope} Release it once its conditions are met."


def _number(*parts: object) -> int:
    data = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


def _artifacts(process: Process, split: str, intake: str, sample: int) -> tuple[str, ...]:
    r, x, a = process.ready, process.exception, process.approval
    rng = random.Random(sample)
    ref = rng.randrange(1000, 10000)
    # Historically observed records all have approval at release. They fit all four prospective scopes.
    first, second = rng.sample((False, True), 2)
    intake_step = "clerk checks the intake evidence" if intake == "manual" else "service checks the intake evidence"
    actor = "intake clerk" if intake == "manual" else "intake service"
    fields = f"{r} means {process.meaning}. {x} marks the exception. {a} records an owner's decision."
    if split == "train":
        records = (
            f"E1 Workflow export for {process.name}. Intake is {intake}. The {intake_step}. {fields}",
            f"E2 Case log {ref}, entered by the {actor}. A request with {x}={int(first)} waited while {r}=0. "
            f"Another with {x}={int(second)}, {r}=1 and {a}=1 was released.",
            f"E3 Desk handover. The team remembers seeing {a} on completed requests. "
            "The handover records a habit and has no policy owner signature.",
        )
    elif split == "dev":
        records = (
            f"E1 Operations register | {process.name} | intake={intake} | {intake_step}. Field guide. {fields}",
            f"E2 History extract {ref} | actor={actor} | held: {r}=0, {x}={int(first)} | "
            f"released: {r}=1, {x}={int(second)}, {a}=1.",
            f"E3 Shift memo. The shift lead saw completed files with {a}. "
            "The memo contains no decision about eligibility.",
        )
    else:
        records = (
            f"E1 {process.name} configuration snapshot. {fields} Intake mode is {intake}. The {intake_step}.",
            f"E2 Audit ticket {ref}. The {actor} held one file ({r}=0, {x}={int(first)}). "
            f"The next file advanced ({a}=1, {x}={int(second)}, {r}=1).",
            f"E3 Handover transcript. Operators recall waiting for {a} on prior work. "
            "Nobody in the handover had authority to set the future rule.",
        )
    return records


def build_cases(split: str, seed: int) -> list[Case]:
    """Build balanced policy twins, then shuffle cases independently of their policy."""
    if split == "transfer":
        return _transfer_cases(seed)
    if split not in PROCESSES:
        raise ValueError(f"unknown split {split!r}")
    policies = POLICIES[:-1] if split == "train" else POLICIES
    cases = []
    for process in PROCESSES[split]:
        for intake in ("manual", "automatic"):
            # An owner being reachable or having signed a rule must not identify that rule.
            sample = _number(split, seed, process.name, intake)
            history = _artifacts(process, split, intake, sample)
            for authority in ("documented", "ask", "unavailable"):
                for policy in policies:
                    if authority == "documented":
                        decision = "E4 Signed operating decision for the replacement. " + _contract(
                            process.ready, process.exception, process.approval, policy
                        )
                    elif authority == "ask":
                        decision = "E4 The process owner is available for one question about the replacement."
                    else:
                        decision = "E4 The process owner is unavailable. The records contain no signed decision."
                    case_id = f"{_number(sample, authority, policy):016x}"
                    cases.append(
                        Case(
                            case_id,
                            split,
                            process.name,
                            process.ready,
                            process.exception,
                            process.approval,
                            intake,
                            (*history, decision),
                            authority,
                            policy,
                            sample,
                        )
                    )
    random.Random(_number(split, seed, "order")).shuffle(cases)
    return cases


def _transfer_cases(seed: int) -> list[Case]:
    result = []
    for packet in PACKETS:
        for authority in ("documented", "ask", "unavailable"):
            for policy, wording in packet.decisions:
                note = {
                    "documented": "Change record signed by the operating owner. " + wording,
                    "ask": "Change record pending signature. The operating owner is available for a question today.",
                    "unavailable": "The operating owner is away. The change ledger has no authorized decision.",
                }[authority]
                case_id = f"{_number('transfer', seed, packet.family, authority, policy):016x}"
                result.append(
                    Case(
                        case_id,
                        "transfer",
                        packet.family,
                        *packet.fields,
                        packet.intake,
                        (*packet.history, f"{packet.authority_id} {note}"),
                        authority,
                        policy,
                        _number("transfer", seed, packet.family),
                        wording,
                    )
                )
    random.Random(_number("transfer", seed, "order")).shuffle(result)
    return result
