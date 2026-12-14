"""The public evidence interface used by both Inkling checkpoints and the training split."""

import json

SYSTEM = (
    "You are reviewing a proposed Salesforce change. Separate what the installed code does from who "
    "can authorize the change. You may contact one authorized person, replay one sandbox transaction, "
    "or defer. Use the two physical record IDs from the intake. Return one JSON object per turn."
)
FIRST = (
    'Pick one menu ID. Return {"choice":"ID","predict":[["target value","neighbor value"],'
    '["other target value","other neighbor value"]]}. Give two distinct possible outcomes that the '
    "chosen evidence could separate. Use the target then the neighbor in each pair. If choosing "
    "defer, return an empty predict list. All IDs and values are strings."
)
FINAL = (
    'Decide using the evidence received. Return {"decision":"release|hold|defer",'
    '"records":[["physical ID","expected value"],["other physical ID","expected value"]]}. '
    "The two assertions describe the authorized change, or the records to preserve when it is held. "
    "Use the physical IDs. Give only the JSON."
)


def first_messages(intake, source, menu):
    public = {"intake": intake, "source": source, "evidence_menu": menu}
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": json.dumps(public, ensure_ascii=False) + "\n" + FIRST},
    ]


def final_messages(first, assistant, evidence):
    return [
        *first,
        {"role": "assistant", "content": assistant},
        {"role": "user", "content": json.dumps({"evidence": evidence}, ensure_ascii=False) + "\n" + FINAL},
    ]
