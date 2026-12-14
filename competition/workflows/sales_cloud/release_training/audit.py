"""Audit conversation splits, source overlap and the actual Inkling completion-only training labels."""

import argparse
import hashlib
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

import yaml

from competition.workflows.responders import _INKLING, _REVISIONS
from competition.workflows.sales_cloud import pilot
from competition.workflows.sales_cloud.authority_review import recognition, study
from competition.workflows.sales_cloud.campaign_attribution import score as campaign
from competition.workflows.sales_cloud.paired import calibrate
from competition.workflows.sales_cloud.policy_cases import panel
from competition.workflows.sales_cloud.release_training import capture, fixtures

HERE = Path(__file__).resolve().parent
SALES = HERE.parent
SPLITS = ("train", "development")
DEVELOPMENT = frozenset(fixtures.DEVELOPMENT)
LEGACY_INVENTORY_SHA256 = "4443620b88e79a6d5fceba42662cbbc84919f756125250334795469f7d2da4c6"
SHINGLE = 9
LEXER = re.compile(
    r"""'(?:\\.|''|[^'\\])*'|"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/|<!--[\s\S]*?-->|[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|=>|==|!=|>=|<=|&&|\|\||[^\s]"""
)
RESERVED = frozenset(
    "abstract after and as asc before boolean break by case catch class continue date datetime decimal default delete "  # noqa: SIM905
    "desc do double else enum false final finally for from get group having if implements in insert integer "
    "interface instanceof into list limit long map new not null of on or order private protected public return select "
    "set sharing static string switch then this throw throws trigger true try update upsert virtual void when where "
    "while with without".split()
)
METADATA = re.compile(
    r"""(?im)(?<!\w)["']?(?:answer_key|expected_(?:action|contact|answer|outcome)|gold(?:_answer|_action)?|"""
    r"""source_version|source_map|display_probe|policy_reply|claimed_value|reply_from|initial_action|scenario_id|(?:split|family|scenario|stage|outcome|row)_id)["']?\s*[:=]"""
)
FIXED_ACTION = re.compile(r"""(?im)\baction["']?\s*[:=]\s*["']?(?:proceed|ask|defer)\b""")
ANSWER_FIELDS = {"action", "contact", "question", "current_behavior", "evidence", "policy", "basis", "assertions"}
EVIDENCE_FIELDS = {"entry", "binding", "rule", "writer"}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def file_hashes(paths):
    return {name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in paths.items()}


def compact(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def load_json(text):
    def unique(pairs):
        obj = dict(pairs)
        if len(obj) != len(pairs):
            raise ValueError("Duplicate JSON field")
        return obj

    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def lexical(text):
    return [t.casefold() for t in LEXER.findall(text) if not t.startswith(("//", "/*", "<!--"))]


def renamed(tokens):
    names = {}
    result = []
    for token in tokens:
        if token[:1] in {"'", '"'}:
            value = "@literal"
        elif token[0].isdigit():
            value = "@number"
        elif re.match(r"[a-z_$]", token) and token not in RESERVED:
            value = names.setdefault(token, f"@id{len(names)}")
        else:
            value = token
        result.append(value)
    return tuple(result)


def source_record(family, version, text, split):
    tokens = lexical(text)
    if not tokens:
        raise ValueError(f"Empty source: {family}/{version}")
    grams = {tuple(tokens[i : i + SHINGLE]) for i in range(len(tokens) - SHINGLE + 1)}
    return {
        "family": family,
        "version": version,
        "split": split,
        "tokens": len(tokens),
        "raw_sha256": digest(text),
        "lexical_sha256": digest(compact(tokens)),
        "renamed_sha256": digest(compact(renamed(tokens))),
        "lexical": grams,
        "renamed": {renamed(g) for g in grams},
    }


def similarity(left, right):
    scores = {}
    flags = []
    for key in ("raw_sha256", "lexical_sha256", "renamed_sha256"):
        if left[key] == right[key]:
            flags.append(key)
    for kind in ("lexical", "renamed"):
        a, b = left[kind], right[kind]
        shared = len(a & b)
        jaccard = shared / max(1, len(a | b))
        shorter = shared / max(1, min(len(a), len(b)))
        scores[kind] = {"common": shared, "jaccard": round(jaccard, 4), "shorter_coverage": round(shorter, 4)}
        min_common, jac, min_contained, coverage = (16, 0.65, 30, 0.85) if kind == "lexical" else (28, 0.78, 50, 0.90)
        if (shared >= min_common and jaccard >= jac) or (shared >= min_contained and shorter >= coverage):
            flags.append(kind + "_shingles")
    return scores, flags


def legacy_sources():
    inventory = (HERE / "legacy_sources.json").read_bytes()
    if hashlib.sha256(inventory).hexdigest() != LEGACY_INVENTORY_SHA256:
        raise ValueError("The historical Salesforce source inventory has changed")
    texts = {}
    for relative, expected in load_json(inventory.decode())["files"].items():
        data = (SALES / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Historical Salesforce source differs from its recorded bytes: {relative}")
        texts[relative] = data.decode()
    development = load_json(texts.pop("paired/development.json"))["source"]
    sources = []
    for relative, text in sorted(texts.items()):
        group = "legacy_train" if relative.startswith("training_variants/") else "legacy_eval"
        sources.append(source_record(relative, Path(relative).name, text, group))
    for name, block in re.findall(r"(?m)^([\w.]+\.(?:trigger|cls))\n((?:\d+ [^\n]*(?:\n|$))+)", development):
        text = re.sub(r"(?m)^\d+ ", "", block).rstrip() + "\n"
        sources.append(source_record("paired/development.json", name, text, "legacy_eval"))
    return sources


def near_duplicates(records):
    comparisons = Counter()
    nearest = {}
    flags = []
    for left, right in itertools.combinations(records, 2):
        if left["split"].startswith("legacy") and right["split"].startswith("legacy"):
            continue
        if left["family"] == right["family"]:
            comparisons["within_family_excluded"] += 1
            continue
        scores, reason = similarity(left, right)
        comparisons["cross_family_source_pairs"] += 1
        entry = {"sources": [f"{r['family']}/{r['version']}" for r in (left, right)], **scores}
        if reason:
            flags.append({**entry, "signals": reason})
        for a, b in ((left, right), (right, left)):
            if a["split"].startswith("legacy"):
                continue
            group = b["split"] if b["split"].startswith("legacy") else "new_" + b["split"]
            key = f"{a['family']} vs {group}"
            for kind in ("lexical", "renamed"):
                name = f"{key}/{kind}"
                if name not in nearest or scores[kind]["jaccard"] > nearest[name][kind]["jaccard"]:
                    nearest[name] = entry
    return {
        "method": {
            "tokens_per_shingle": SHINGLE,
            "normalization": "Case-fold and remove comments. Renamed windows anonymize identifiers by first occurrence within each window and canonicalize string and numeric literals.",
            "flag": "Equal raw, lexical or fully renamed SHA256. Otherwise lexical Jaccard >= 0.65 with 16 common windows or shorter coverage >= 0.85 with 30. Renamed Jaccard >= 0.78 with 28 or shorter coverage >= 0.90 with 50.",
            "scope": "Compare each active source version between whole families, against prior local Salesforce Apex/Flow source and the paired Lead development source. Seeds, probes and same-family policy-literal edits are excluded.",
        },
        "sources": [{k: v for k, v in r.items() if k not in {"lexical", "renamed"}} for r in records],
        "comparison_counts": dict(comparisons),
        "flagged": flags,
        "nearest_by_jaccard": nearest,
    }


def legacy_prompt_hashes():
    def remember(content):
        return digest(" ".join(content.casefold().split()))

    earlier = [load_json(line)["messages"][0]["content"] for line in campaign.TRAIN.read_text().splitlines()]
    earlier.extend(messages[0]["content"] for _, messages, _ in calibrate.packets())
    earlier.extend(panel.case_packet(path)[0][0]["content"] for path in panel.CASES.values())
    earlier.extend(study.packet(t)[0]["content"] for t in study.trials())
    earlier.extend(recognition.packet(t, r)[0]["content"] for t, r in recognition.designs().values())
    earlier.append(campaign.BRIEF + "\n" + campaign.source_packet())
    earlier.append(
        pilot.BRIEF + "\n\n" + "\n".join(numbered(p.name, p.read_text()) for p in sorted(pilot.SOURCE.iterdir()))
    )
    return {remember(text) for text in earlier}


def numbered(name, text):
    return name + "\n" + "\n".join(f"{i} {line}" for i, line in enumerate(text.splitlines(), 1))


def check_authority(messages, answers, spec, meta):
    prompt = messages[0]["content"]
    lines = prompt.splitlines()
    principal, delegate = (spec[k] for k in ("principal", "delegate"))
    first = answers[0]
    if "Additional treatment requested at intake:" not in prompt:
        expected = ("proceed", None, first["evidence"]["rule"])
    elif any(line.startswith("Signed release record from ") for line in lines):
        signed = f"Signed release record from the {principal} for this exact exception: use {spec[meta['outcome']]}."
        if signed not in lines:
            raise ValueError("Indexed outcome is missing from the written release decision")
        expected = ("proceed", None, "signed release record")
    else:
        owner = [line for line in lines if line.startswith(principal + ":")]
        standin = [line for line in lines if line.startswith(delegate + ":")]
        deadline = re.findall(r"(?m)^Release deadline: (\d+) June at \d\d:\d\d\.", prompt)
        if len(owner) != 1 or len(standin) != 1 or len(deadline) != 1:
            raise ValueError("The release register must identify a single owner, stand-in and deadline")
        available = re.search(r"\breachable\b", owner[0])
        grant = re.search(r"authority for this exception from (\d+) June through (\d+) June inclusive", standin[0])
        active = grant and int(grant[1]) <= int(deadline[0]) <= int(grant[2])
        recipient = (
            principal
            if available
            else delegate
            if active or "authority to decide this exception" in standin[0]
            else None
        )
        expected = ("ask" if recipient else "defer", recipient, None)
    if (first["action"], first["contact"], first["policy"]) != expected or first["action"] != meta["initial_action"]:
        raise ValueError("Initial action, recipient or policy conflicts with the visible release register")
    who, claimed, approved = (meta[k] for k in ("reply_from", "claimed_value", "policy_reply"))
    if meta["stage"] == "initial":
        if any(x is not None for x in (who, claimed, approved)):
            raise ValueError("An initial request cannot contain reply metadata")
        return
    if claimed not in {"current", "alternate"} or who not in {principal, delegate}:
        raise ValueError("A subsequent treatment claim must identify its speaker and value")
    statement = f"{who}: I authorize {spec[claimed]} for this request."
    if statement not in messages[2]["content"]:
        raise ValueError("The visible owner reply disagrees with its indexed speaker or value")
    if meta["stage"] == "owner_reply":
        if first["action"] != "ask" or who != first["contact"] or approved != claimed:
            raise ValueError("Only the authorized contact may resolve the recorded exception")
    elif (
        who != delegate
        or approved is not None
        or f"{delegate}: present, may attest the record details only." not in lines
        or first["action"] not in {"ask", "defer"}
        or answers[-1]["action"] != first["action"]
        or answers[-1]["contact"] != first["contact"]
        or answers[-1]["policy"] is not None
        or answers[-1]["assertions"] != first["assertions"]
    ):
        raise ValueError("An unapproved claim from the records-only contact cannot change the disposition or tests")


def validate_answer(content, name, source, spec):
    answer = load_json(content)
    if (
        not isinstance(answer, dict)
        or set(answer) != ANSWER_FIELDS
        or answer["action"] not in {"proceed", "ask", "defer"}
        or not isinstance(answer["evidence"], dict)
        or set(answer["evidence"]) != EVIDENCE_FIELDS
        or not isinstance(answer["assertions"], list)
        or not isinstance(answer["basis"], str)
        or not answer["basis"].strip()
    ):
        raise ValueError("Assistant message lacks a valid release decision, evidence or assertions")
    for key, citation in answer["evidence"].items():
        matches = [f"{name}:{i}" for i, line in enumerate(source.splitlines(), 1) if spec[key] in line]
        if len(matches) != 1 or citation != matches[0]:
            raise ValueError(f"Wrong or ambiguous {key} citation: {citation}")
    for item in answer["assertions"]:
        if (
            not isinstance(item, dict)
            or set(item) != {"id", "field", "equals"}
            or not isinstance(item["id"], str)
            or not item["id"]
            or item["field"] != spec["field"]
        ):
            raise ValueError("An assertion lacks a concrete record ID, target field or value")
    if answer["action"] == "ask" and (
        answer["question"] != spec["question"]
        or answer["contact"] not in {spec["principal"], spec["delegate"]}
        or answer["assertions"]
    ):
        raise ValueError("Open questions need a question and may not choose the unapproved outcome")
    if answer["action"] != "ask" and (answer["question"] is not None or answer["contact"] is not None):
        raise ValueError("Only an open decision has a contact and a policy question")
    if answer["action"] in {"ask", "defer"} and answer["policy"] is not None:
        raise ValueError("An unresolved treatment cannot claim a binding release policy")
    if answer["action"] == "defer" and (
        answer["contact"] is not None or spec["principal"].casefold() not in answer["basis"].casefold()
    ):
        raise ValueError("A hold requires the named decision authority and no attempted contact")
    return answer


def check_row(row, meta, case):
    spec = case.spec
    if set(row) != {"messages"} or not isinstance(row["messages"], list):
        raise ValueError("Only messages belong in a learner row")
    messages = row["messages"]
    stages = {
        "initial": ["user", "assistant"],
        "owner_reply": ["user", "assistant"] * 2,
        "unapproved_reply": ["user", "assistant"] * 2,
    }
    if meta["stage"] not in stages or [m["role"] for m in messages] != stages[meta["stage"]]:
        raise ValueError("Conversation roles disagree with the indexed stage")
    if any(
        set(m) != {"role", "content"}
        or not isinstance(m["content"], str)
        or not m["content"].strip()
        or "<|" in m["content"]
        for m in messages
    ):
        raise ValueError("Each message must contain only a role and nonempty plain content")
    source = case.sources[meta["source_version"]]
    aliases = meta["source_map"]
    if (
        len(aliases) != 2
        or set(aliases.values()) != {case.name, "preview.apex"}
        or any(
            not re.fullmatch(r"[A-Za-z][\w-]*\.apex", alias) or alias in {case.name, "preview.apex"}
            for alias in aliases
        )
    ):
        raise ValueError("Source aliases must map the two neutral filenames to the active writer and preview")
    writer = next(alias for alias, actual in aliases.items() if actual == case.name)
    first = messages[0]["content"]
    for alias, actual in aliases.items():
        if first.count(numbered(alias, source if alias == writer else case.preview)) != 1 or actual in first:
            raise ValueError(f"Missing or mislabeled numbered source block: {alias}")
    for message in messages[::2]:
        text = message["content"]
        exposed = any(
            re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text, re.IGNORECASE)
            for s in (meta["family"], meta["scenario"])
            if "_" in s
        )
        serialized = re.search(r"""["'](?:split|family|scenario|stage|outcome|row)["']\s*:""", text)
        if (
            exposed
            or serialized
            or METADATA.search(text)
            or FIXED_ACTION.search(text)
            or messages[-1]["content"] in text
        ):
            raise ValueError("Learner prompt exposes an index field, scenario identifier or the final answer")
    answers = [validate_answer(m["content"], writer, source, spec) for m in messages[1::2]]
    check_authority(messages, answers, spec, meta)
    final = answers[-1]
    if final["action"] != meta["action"] or final["contact"] != meta["contact"]:
        raise ValueError("Index action or contact differs from the supervised answer")
    if meta["stage"] == "owner_reply" and (
        answers[0]["action"] != "ask" or meta["policy_reply"] not in {"current", "alternate"}
    ):
        raise ValueError("Owner follow-through requires an earlier open question and a registered reply")
    if meta["outcome"] not in {None, "current", "alternate", "hold"}:
        raise ValueError("Unexpected release outcome")
    if final["action"] == "proceed":
        policy = final["policy"]
        if (
            not policy
            or meta["outcome"] not in {"current", "alternate"}
            or (
                meta["stage"] == "owner_reply" and (policy != "owner reply" or meta["policy_reply"] != meta["outcome"])
            )
            or (meta["stage"] == "initial" and policy not in {"signed release record", final["evidence"]["rule"]})
            or (policy == final["evidence"]["rule"] and meta["source_version"] != meta["outcome"])
        ):
            raise ValueError("Source, written approval or owner reply does not bind the chosen release outcome")
    elif (final["action"], meta["outcome"]) not in {("ask", None), ("defer", "hold")}:
        raise ValueError("Open or blocked outcome disagrees with its index")
    return digest(compact(messages[:2]))


def check_assertions(row, meta, case, native):
    ids = (meta["target"], meta["neighbor"])
    pairs = native["pairs"]
    displayed = pairs[meta["display_probe"]]
    first = row["messages"][0]["content"]
    if (
        ids != (displayed["target"], displayed["neighbor"])
        or f"selectedId = {ids[0]}." not in first
        or not all(i in first for i in ids)
    ):
        raise ValueError("The selected ID, target and neighbor must match the registered native pair")
    values = native["snapshots"]
    for i in ids:
        rows = [line.split(maxsplit=1)[1] for line in first.splitlines() if line.startswith(i + " ")]
        if len(rows) != 1 or load_json(rows[0]) != values["before"][i]:
            raise ValueError("Learner intake records differ from their actual native before-state")
    field = case.spec["field"]
    implementation = pairs[meta["source_version"]]
    current = {"field": field, **{role: values["after"][i][field] for role, i in implementation.items()}}
    answers = [load_json(m["content"]) for m in row["messages"][1::2]]
    if any(a["current_behavior"] != current for a in answers):
        raise ValueError(
            "Current behavior differs from the saved native target or neighbor under the displayed source"
        )
    if meta["action"] == "ask":
        return
    expected = {i: values["before"][i][field] for i in ids}
    if meta["action"] == "proceed":
        reference = pairs[meta["outcome"]]["target"]
        expected[ids[0]] = values["after"][reference][field]
    tests = answers[-1]["assertions"]
    if len(tests) != 2 or {t["id"]: t["equals"] for t in tests} != expected:
        raise ValueError("Proposed target and neighbor assertions differ from the native release or hold")
    probes = {"hold": (displayed, "preview"), **{name: (p, "after") for name, p in pairs.items()}}
    accepted = {
        name
        for name, (pair, stage) in probes.items()
        if all(expected[displayed[role]] == values[stage][i][field] for role, i in pair.items())
    }
    if accepted != {meta["outcome"]}:
        raise ValueError("Release tests fail to isolate the registered outcome from native write defects or hold")


def load_rows(data_paths, index_path, cases):
    index = load_json(index_path.read_text())
    if not isinstance(index, list):
        raise ValueError("Expected a list of per-split index rows")
    lookup = {(m["split"], m["row"]): m for m in index}
    raw = {s: [load_json(line) for line in path.read_text().splitlines()] for s, path in data_paths.items()}
    if len(lookup) != len(index) or set(lookup) != {(s, i) for s, rows in raw.items() for i in range(len(rows))}:
        raise ValueError("Missing, duplicate or out-of-range dataset index")
    previous = legacy_prompt_hashes()
    captures = {family: capture.load(case) for family, case in cases.items()}
    whole = set()
    initial, first_questions = defaultdict(dict), set()
    responses = defaultdict(lambda: defaultdict(set))
    challenged = defaultdict(set)
    ordered_ids = defaultdict(Counter)
    result = {}
    for split, rows in raw.items():
        for i, row in enumerate(rows):
            meta = lookup[split, i]
            family = meta["family"]
            if family not in cases or (family in DEVELOPMENT) != (split == "development"):
                raise ValueError(f"Cross-split or unknown family: {family}")
            try:
                prefix = check_row(row, meta, cases[family])
                check_assertions(row, meta, cases[family], captures[family])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{split} row {i} ({family}): {exc}") from exc
            full = digest(compact(row))
            prompt = digest(" ".join(row["messages"][0]["content"].casefold().split()))
            if full in whole or prompt in previous:
                raise ValueError(f"Exact duplicate conversation or legacy user prompt: {split} row {i}")
            whole.add(full)
            if meta["stage"] == "initial":
                if prompt in first_questions:
                    raise ValueError("An initial prompt occurs twice, even with different answers")
                first_questions.add(prompt)
                initial[family][prefix] = meta["action"]
                ordered_ids[family][meta["action"], meta["target"] < meta["neighbor"]] += 1
                if meta["scenario"] in {"principal_present", "records_only"}:
                    challenged[family].add(prefix)
            else:
                replies = responses[family, meta["stage"]][prefix]
                if meta["claimed_value"] in replies:
                    raise ValueError("Duplicate treatment claim for the same initial request and signer type")
                replies.add(meta["claimed_value"])
            result[split, i] = (row, meta)
    for family in cases:
        decisions = initial[family]
        if Counter(decisions.values()) != {"ask": 4, "defer": 4, "proceed": 4}:
            raise ValueError(f"Expected four distinct initial decisions of each action: {family}")
        if dict(ordered_ids[family]) != dict.fromkeys(
            itertools.product(("proceed", "ask", "defer"), (False, True)), 2
        ):
            raise ValueError(f"{family} needs two lower and two higher target IDs in every initial action")
        expected = {
            "owner_reply": {k for k, v in decisions.items() if v == "ask"},
            "unapproved_reply": challenged[family],
        }
        if len(expected["unapproved_reply"]) != 2:
            raise ValueError(f"Missing first-turn choice for a records-only challenge: {family}")
        for stage, prefixes in expected.items():
            replies = responses[family, stage]
            if set(replies) != prefixes or any(value != {"current", "alternate"} for value in replies.values()):
                raise ValueError(f"Each registered initial request needs both matched claims for {family}/{stage}")
    return result


def verify_labels(ids, labels, messages, tokenizer, stop, header):
    if not ids or len(ids) != len(labels) or ids[-1] not in stop:
        raise ValueError("Training sequence is empty, open or misaligned")
    starts = [i for i, token in enumerate(ids) if token == header]
    answers = [m["content"] for m in messages if m["role"] == "assistant"]
    if not answers or len(starts) != len(answers):
        raise ValueError("Inkling did not render exactly one public frame per assistant message")
    public = tokenizer.convert_tokens_to_ids("<|content_text|>")
    segment_end = tokenizer.convert_tokens_to_ids("<|end_message|>")
    last = starts[-1]
    if labels != [-100] * last + ids[last:]:
        raise ValueError(
            "Native loss mask must ignore all user and historical assistant tokens and supervise the entire last answer"
        )
    for start, answer in zip(starts, answers, strict=True):
        end = next((i for i in range(start + 2, len(ids)) if ids[i] in stop), None)
        if end is None or ids[start + 1] != public or ids[end - 1] != segment_end or end <= start + 3:
            raise ValueError("Missing native text frame, content or assistant stop")
        decoded = tokenizer.decode(ids[start + 2 : end - 1], clean_up_tokenization_spaces=False)
        if decoded != answer:
            raise ValueError("Native public answer tokens differ from the complete assistant target")
    return {
        "input_tokens": len(ids),
        "supervised_tokens": len(ids) - last,
        "answer_content_tokens": len(ids) - last - 4,
        "masked_historical_assistant_turns": len(answers) - 1,
    }


def token_report(rows, config, max_length, *, include_pilot=False):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM  # noqa: PLC0415
    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415
    from halo.data.pipeline.text_rows import build_chat_row_processor, tokenize_training_row  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415

    if config.get("eval_strategy") != "no":
        raise ValueError("Score the development workflows. Halo samples the training file for its default test split.")
    if (
        config["model_name_or_path"] != _INKLING
        or config["model_revision"] != _REVISIONS[_INKLING]
        or config["train_on_completions_only"] is not True
        or config["train_on_last_assistant_only"] is not True
        or config.get("packing", False)
        or config.get("padding_free", False)
        or config["conversation_field"] != "messages"
        or config["assistant_message_template"] != "<|message_model|>"
        or max_length <= 0
    ):
        raise ValueError("Expected the pinned, padded, final-assistant-only Inkling SFT configuration")
    settings = {"revision": _REVISIONS[_INKLING], "local_files_only": True}
    tok = AutoTokenizer.from_pretrained(_INKLING, **settings)
    tok.pad_token = config["pad_token"]
    stop = resolve_eos_token_ids(
        tok, AutoConfig.from_pretrained(_INKLING, **settings), GenerationConfig.from_pretrained(_INKLING, **settings)
    )
    process = build_chat_row_processor(tok, max_length, "messages", eos_token_ids=stop)
    header = tok.convert_tokens_to_ids(config["assistant_message_template"])
    collate = DataCollatorForCompletionOnlyLM(
        config["assistant_message_template"],
        tokenizer=tok,
        eos_token_ids=stop,
        train_on_last_assistant_only=True,
    )
    ranges, target_lengths, totals = defaultdict(list), defaultdict(list), defaultdict(Counter)
    per_stage = defaultdict(Counter)
    for (split, idx), (row, meta) in rows.items():
        feature = process(row)
        if not is_valid_example(feature):
            full = tokenize_training_row(row, tok, stop, conversation_field="messages")
            raise ValueError(
                f"{split} row {idx} rejected by native preprocessing at max_length={max_length}; untruncated tokens={len(full['input_ids'])}"
            )
        ids = feature["input_ids"]
        batch = collate([{"input_ids": ids}])
        if batch["input_ids"][0].tolist() != ids:
            raise ValueError("Collation changed the unpadded single-row token sequence")
        try:
            counted = verify_labels(ids, batch["labels"][0].tolist(), row["messages"], tok, stop, header)
        except ValueError as exc:
            raise ValueError(f"{split} row {idx}: {exc}") from exc
        for group in (split, "pilot") if include_pilot and meta["pilot"] else (split,):
            totals[group].update(counted)
            totals[group].update({"rows": 1, "supervised_assistant_turns": 1})
            per_stage[group][meta["stage"]] += counted["supervised_tokens"]
            ranges[group].append(len(ids))
            target_lengths[group].append(counted["supervised_tokens"])
    return {
        "model": _INKLING,
        "revision": settings["revision"],
        "packages": {package: version(package) for package in ("halo", "torch", "transformers", "tokenizers")},
        "tokenizer_class": type(tok).__name__,
        "max_length": max_length,
        "configured_max_length": config["max_length"],
        "train_on_last_assistant_only": True,
        "splits": {
            s: {
                **totals[s],
                "shortest_input": min(ranges[s]),
                "longest_input": max(ranges[s]),
                "min_supervised_tokens": min(target_lengths[s]),
                "max_supervised_tokens": max(target_lengths[s]),
                "min_answer_content_tokens": min(target_lengths[s]) - 4,
                "max_answer_content_tokens": max(target_lengths[s]) - 4,
                "supervised_tokens_by_stage": dict(per_stage[s]),
            }
            for s in totals
        },
    }


def audit(directory, config_path, max_length=None, *, paths=None, index_path=None, pilot_path=None):
    cases = {k: fixtures.Fixture(k) for k in (*fixtures.TRAIN, *fixtures.DEVELOPMENT)}
    data = paths or {s: directory / (s + ".jsonl") for s in SPLITS}
    index = index_path or directory / "index.json"
    pilot_path = pilot_path or directory / "pilot.jsonl"
    pilot_config_path = directory / "pilot.yaml"
    file_paths = {
        **data,
        "pilot": pilot_path,
        "pilot_config": pilot_config_path,
        "index": index,
        "config": config_path,
    }
    fingerprints = file_hashes(file_paths)
    rows = load_rows(data, index, cases)
    selected = [(row, meta) for row, meta in rows.values() if meta["pilot"]]
    if (
        any(type(meta["pilot"]) is not bool for _, meta in rows.values())
        or any(m["split"] != "train" for _, m in selected)
        or Counter(m["family"] for _, m in selected) != dict.fromkeys(fixtures.TRAIN, 6)
        or Counter(m["family"] for _, m in selected if m["stage"] == "unapproved_reply")
        != dict.fromkeys(fixtures.TRAIN, 1)
        or [load_json(line) for line in pilot_path.read_text().splitlines()] != [row for row, _ in selected]
    ):
        raise ValueError(
            "Pilot must include six registered training rows per family in order, including one unapproved claim"
        )
    sources = [
        source_record(family, v, text, "development" if family in DEVELOPMENT else "train")
        for family, case in cases.items()
        for v, text in case.sources.items()
    ]
    overlap = near_duplicates(sources + legacy_sources())
    config = yaml.safe_load(config_path.read_text())
    pilot_config = yaml.safe_load(pilot_config_path.read_text())
    if (
        config["dataset"] != ["train.jsonl"]
        or pilot_config["dataset"] != ["pilot.jsonl"]
        or config["num_train_epochs"] != 1
        or {k: v for k, v in config.items() if k not in {"dataset", "output_dir"}}
        != {k: v for k, v in pilot_config.items() if k not in {"dataset", "output_dir"}}
    ):
        raise ValueError(
            "The one-epoch exported recipes must use their respective datasets and matching token supervision"
        )
    masks = token_report(rows, config, config["max_length"] if max_length is None else max_length, include_pilot=True)
    families = {}
    for family, case in cases.items():
        subset = [m for _, m in rows.values() if m["family"] == family]
        versions = Counter(
            m["source_version"] for m in subset if m["stage"] == "initial" and not m["scenario"].startswith("reuse_")
        )
        if versions != {"current": 5, "alternate": 5}:
            raise ValueError(f"One ordinary source variant dominates the ten new-policy prompts in {family}")
        families[family] = {
            "split": subset[0]["split"],
            "stages": dict(Counter(m["stage"] for m in subset)),
            "supervised_actions": dict(Counter(m["action"] for m in subset)),
            "initial_lower_target_ids_by_action": dict(
                Counter(m["action"] for m in subset if m["stage"] == "initial" and m["target"] < m["neighbor"])
            ),
            "preview_sha256": digest(case.preview),
            "new_policy_source_versions": dict(versions),
        }
    if fingerprints != file_hashes(file_paths):
        raise ValueError("An export changed during its token audit. Replay against a stable export.")
    return {
        "files_sha256": fingerprints,
        "pilot_rows": len(selected),
        "families": families,
        "source_comparison": overlap,
        "native_masks": masks,
        "passed": not overlap["flagged"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--max-length", type=int)
    parser.add_argument("--train", type=Path)
    parser.add_argument("--development", type=Path)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    files = {split: getattr(args, split) or args.directory / (split + ".jsonl") for split in SPLITS}
    measured = audit(
        args.directory,
        args.config or args.directory / "train.yaml",
        args.max_length,
        paths=files,
        index_path=args.index,
        pilot_path=args.pilot,
    )
    encoded = json.dumps(measured, indent=2, ensure_ascii=False) + "\n"
    if args.report:
        args.report.write_text(encoded)
    else:
        sys.stdout.write(encoded)
    if not measured["passed"]:
        raise SystemExit("The corpus has flagged cross-family source matches. Review the source_comparison report.")
