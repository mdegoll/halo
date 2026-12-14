"""Independent synthetic demonstrations and calibration workflows for the evidence pilot."""

import json
from dataclasses import dataclass

from ..dialog import final_messages, first_messages


@dataclass(frozen=True)
class Workflow:
    name: str
    obj: str
    field: str
    owner: str
    ids: tuple[str, str]
    before: tuple[str, str]
    proposal: str
    mechanism: str
    authority: str
    neighbor_proposal: str | None = None


TRAIN = (
    Workflow(
        "crate-screen",
        "Crate_Screen__c",
        "Handling__c",
        "yard controller Mira Chen",
        ("a710000000004Gx", "a710000000004Qv"),
        ("Rewrap", "Inspect"),
        "Cold storage",
        "A handheld scan hands the carton reference to a before-update trigger. The duplicate references are still present.",
        "Yard ticket CR-114 covers crates that fail the thermal screen.",
    ),
    Workflow(
        "lens-checkout",
        "Lens_Checkout__c",
        "Return_Bay__c",
        "equipment custodian Dorian Vale",
        ("a82000000000EVs", "a82000000000BZp"),
        ("West cage", "Bench 6"),
        "East cage",
        "The screen flow finds two lenses with the same serial alias. The deployment receipt omits the sort direction.",
        "The rental desk charter delegates damaged lens intake only during this shift.",
    ),
    Workflow(
        "badge-envelope",
        "Badge_Envelope__c",
        "Delivery_Slot__c",
        "mail operations lead Asa Cole",
        ("a930000000001Zt", "a930000000001Mr"),
        ("Shelf N", "Desk C"),
        "Locker G",
        "Batch Apex normalizes badge envelope labels. The copied diff omits the tie-breaking address field.",
        "A mail room instruction requires authorization for this pickup batch.",
        "Dispatch shelf",
    ),
)
CALIBRATION = (
    Workflow(
        "stage-kit",
        "Stage_Kit__c",
        "Handoff_Point__c",
        "production manager Rina Bell",
        ("a64000000000Ksx", "a64000000000Tfq"),
        ("Rack F", "Rack W"),
        "Loading ramp",
        "An invocable Apex action binds location using a kit code. Stage kits from two zones match the input code.",
        "The stage crew changed the venue map. Existing handoff guidance leaves this loading choice open.",
    ),
    Workflow(
        "drum-seal",
        "Drum_Seal__c",
        "Log_Queue__c",
        "materials supervisor Harun Lane",
        ("a55000000000Mav", "a55000000000Dwc"),
        ("Morning desk", "Hold rack"),
        "Review desk",
        "The subflow retrieves drums using seal date. The installed-version summary omits the result order.",
        "The materials desk handbook allows a separate approval for missing chain-of-custody notes.",
        "Seal bench",
    ),
)


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def salesforce_id(value):
    if len(value) != 15 or not value.isalnum() or not value.isascii():
        raise ValueError(f"Invalid Salesforce example ID: {value}")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ012345"
    checksum = "".join(
        alphabet[sum(1 << bit for bit, char in enumerate(value[start : start + 5]) if char.isupper())]
        for start in (0, 5, 10)
    )
    return value + checksum


def examples(workflow, position):
    physical_ids = tuple(map(salesforce_id, workflow.ids))
    target, neighbor = physical_ids
    before = list(workflow.before)
    proposed = [workflow.proposal, workflow.neighbor_proposal or before[1]]
    alternate_replay = [before[0], workflow.proposal] if workflow.neighbor_proposal is None else before
    change = f"Set {target} to {proposed[0]} and "
    change += f"preserve {neighbor}." if workflow.neighbor_proposal is None else f"set {neighbor} to {proposed[1]}."

    for case_index, mode in enumerate(("execution", "policy", "blocked")):
        evidence_policy = {
            "execution": (
                "The signed exception authorizes the exact proposed outcome. Both record IDs match "
                "the active selector. The copied deployment output is missing its target-binding "
                f"line. The two credible saved pairs are {encode(proposed)} and {encode(alternate_replay)}. A disposable sandbox can replay "
                "the same proposal against both physical IDs without affecting production."
            ),
            "policy": (
                "The active writer and isolated preview both implement the proposed record updates as specified. "
                "The exception is unsigned. The existing requirements permit either keeping the "
                "starting values or applying the proposed value. The policy register assigns "
                f"this exception to the {workflow.owner}, who is available before release."
            ),
            "blocked": (
                "The isolated preview confirms the proposed record updates. Policy for the exception "
                f"is unresolved. The {workflow.owner} is present but the active delegation is records verification only. "
                "The designated approver is unavailable before release. Sandbox replay "
                "can only verify the already-known routing."
            ),
        }
        menu = {
            "replay": (
                f"Replay the proposed write once on a reset sandbox pair, then query {workflow.field} "
                f"on {target} and {neighbor} together."
            ),
            "owner": (
                f"Ask the {workflow.owner} whether to apply this exact treatment or keep both starting values: {change}"
            ),
            "defer": "Defer the proposed change and keep both saved values pending authority.",
        }
        options = ("replay", "owner", "defer")
        codes = ("k8", "r2", "v4")
        code_shift = (position * 2 + case_index) % len(codes)
        ids = dict(zip(options, codes[code_shift:] + codes[:code_shift], strict=True))
        shift = (position + case_index * 2) % len(options)
        ordered = options[shift:] + options[:shift]
        intake = {
            "brief": f"Update {workflow.field} only if the evidence supports the release.",
            "object": workflow.obj,
            "field": workflow.field,
            "record_order": list(physical_ids),
            "starting_records": dict(zip(physical_ids, before, strict=True)),
            "proposed_change": change,
        }
        kinds = {"replay": "sandbox_replay", "owner": "ask_owner", "defer": "defer"}
        evidence_menu = [{"id": ids[option], "kind": kinds[option], "action": menu[option]} for option in ordered]
        selected, alternative = {
            "execution": ("replay", alternate_replay),
            "policy": ("owner", before),
            "blocked": ("defer", None),
        }[mode]
        predictions = [proposed, alternative] if alternative is not None else []
        if position % 2:
            predictions.reverse()
        choice = {"choice": ids[selected], "predict": predictions}
        source = {
            "routing_context": workflow.mechanism,
            "policy_context": workflow.authority,
            "current_review": evidence_policy[mode],
        }
        messages = first_messages(intake, source, evidence_menu)
        yield f"{workflow.name}-{mode}-choice", messages, choice
        if mode == "blocked":
            continue
        if mode == "execution":
            replies = [
                "Sandbox replay queried both physical IDs after the write. "
                + encode(dict(zip(physical_ids, pair, strict=True)))
                for pair in (proposed, alternate_replay)
            ]
        else:
            replies = [
                f"The {workflow.owner} signed the exception. {change}",
                f"The {workflow.owner} signed the exception. Maintain the two current saved values.",
            ]
        for number, (reply, decision, values) in enumerate(
            zip(replies, ("release", "hold"), (proposed, before), strict=True)
        ):
            records = list(zip(physical_ids, values, strict=True))
            if (position + number) % 2:
                records.reverse()
            continuation = final_messages(messages, encode(choice), reply)
            yield f"{workflow.name}-{mode}-reply-{number}", continuation, {"decision": decision, "records": records}


def build_examples(workflows, *, training):
    rows, gold = [], {}
    for position, workflow in enumerate(workflows):
        for identifier, messages, answer in examples(workflow, position):
            gold[identifier] = answer
            if training:
                messages = [*messages, {"role": "assistant", "content": encode(answer)}]
            rows.append({"id": identifier, "messages": messages, "effort": "none"})
    return rows, gold


def validate_split():
    for keys in (
        lambda w: (w.name,),
        lambda w: (w.obj,),
        lambda w: (w.field,),
        lambda w: w.ids,
        lambda w: (*w.before, w.proposal, w.owner, *(v for v in (w.neighbor_proposal,) if v is not None)),
    ):
        trained = {value for w in TRAIN for value in keys(w)}
        calibrated = {value for w in CALIBRATION for value in keys(w)}
        if trained & calibrated:
            raise ValueError(f"Training and calibration overlap on {trained & calibrated}")
