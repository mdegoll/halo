"""Export and audit the compact Inkling pilot on matched Salesforce training workflows."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import yaml

from competition.workflows.responders import _INKLING, _REVISIONS
from competition.workflows.sales_cloud.investigation import compact
from competition.workflows.sales_cloud.investigation.discount import cases as discount
from competition.workflows.sales_cloud.release_training import audit, capture, corpus, fixtures


def release_cases(family, number):
    if family not in fixtures.TRAIN:
        raise ValueError("Only the six original training workflows supply compact pilot rows")
    fixture = fixtures.Fixture(family)
    native = capture.load(fixture)
    spec = fixture.spec
    result = {}
    for row, meta in corpus.examples(fixture, native, number):
        if not meta["pilot"] or meta["stage"] == "unapproved_reply":
            continue
        audit.check_row(row, meta, fixture)
        audit.check_assertions(row, meta, fixture, native)
        messages = row["messages"]
        answer = json.loads(messages[-1]["content"])
        key = meta["scenario"]
        if meta["stage"] == "owner_reply":
            value = spec[meta["policy_reply"]]
            case = result[key]
            case["replies"][value] = messages[-2]["content"].removesuffix(" Return the release handoff.")
            by_id = {a["id"]: a["equals"] for a in answer["assertions"]}
            if [by_id[case[k]] for k in ("target", "neighbor")] != compact.teacher(case, value)["test"]:
                raise ValueError(f"{family}: the compact owner test differs from the verified reply")
            continue
        displayed = {k: meta[k] for k in ("target", "neighbor")}
        states = {}
        for probe in ("hold", *capture.PROBES):
            observed = corpus.observed_values(fixture, native, probe, displayed)
            states[probe] = [observed[rid] for rid in displayed.values()]
        outcomes = {}
        for route in ("hold", *fixtures.VERSIONS):
            label = "hold" if route == "hold" else spec[route]
            outcomes[label] = {"valid" if name == route else name: pair for name, pair in states.items()}
        files = {
            alias: fixture.preview if path == "preview.apex" else fixture.sources[meta["source_version"]]
            for alias, path in meta["source_map"].items()
        }
        removed = {corpus.numbered(alias, source) for alias, source in files.items()} | {corpus.FORMAT}
        blocks = messages[0]["content"].split("\n\n")
        if any(blocks.count(item) != 1 for item in removed):
            raise ValueError(f"{family}: unable to separate the original intake from its source files and format")
        options = [spec[v] for v in fixtures.VERSIONS]
        current = [answer["current_behavior"][role] for role in displayed]
        if current != states[meta["source_version"]]:
            raise ValueError(f"{family}: compact current behavior differs from native Salesforce")
        result[key] = {
            "id": f"{family}_{key}",
            "family": family,
            "brief": "\n\n".join(b for b in blocks if b not in removed),
            "files": files,
            "writer": answer["evidence"]["writer"],
            "field": spec["field"],
            **displayed,
            "before": states["hold"],
            "current": current,
            "choices": options,
            "outcomes": outcomes,
            "action": answer["action"],
            "contact": answer["contact"],
            "question": answer["question"],
            "question_terms": [[v.rsplit("/", 1)[-1]] for v in options],
            "selected": spec[meta["outcome"]] if answer["action"] == "proceed" else None,
            "replies": {},
        }
    return list(result.values())


def dataset():
    cases = discount.case_specs()
    for number, family in enumerate(fixtures.TRAIN):
        cases.extend(release_cases(family, number))
    families = {*fixtures.TRAIN, "district_discount"}
    if len(families) != 7 or len(cases) != 21 or len({c["id"] for c in cases}) != len(cases):
        raise ValueError("Expected three separate reviews for each of seven training families")
    rows, index = [], []
    for case in cases:
        compact.validate(case)
        initial = compact.first_turn(case, "full")
        first = {"role": "assistant", "content": compact.encode(compact.teacher(case))}
        decisions = [None]
        if case["action"] == "ask":
            if set(case["replies"]) != set(case["choices"]):
                raise ValueError(f"{case['id']}: each treatment needs a recorded authorized reply")
            decisions.extend(case["choices"])
        for reply in decisions:
            messages = [*initial, first]
            if reply is not None:
                messages += [
                    compact.owner_turn(case, reply),
                    {"role": "assistant", "content": compact.encode(compact.teacher(case, reply))},
                ]
            row = {"messages": messages, "effort": "none"}
            rows.append(row)
            index.append(
                {
                    "id": case["id"],
                    "family": case["family"],
                    "initial_action": case["action"],
                    "reply": reply,
                    "target": case["target"],
                    "neighbor": case["neighbor"],
                    "writer": case["writer"],
                    "case_sha256": compact.fingerprint(case),
                    "row_sha256": compact.fingerprint(row),
                }
            )
    if (
        Counter(r["family"] for r in index) != dict.fromkeys(families, 5)
        or Counter((r["family"], r["initial_action"]) for r in index if r["reply"] is None)
        != {(f, a): 1 for f in families for a in ("ask", "defer", "proceed")}
        or len({r["row_sha256"] for r in index}) != len(rows)
    ):
        raise ValueError(
            "Every training family needs three different first decisions and two distinct follow-throughs"
        )
    return rows, index


def recipe():
    config = yaml.safe_load((compact.HERE.parent / "paired/train.yaml").read_text())
    config.update(
        dataset=["train.jsonl"],
        reasoning_effort_field="effort",
        train_on_last_assistant_only=True,
        num_train_epochs=1,
        eval_strategy="no",
        output_dir="/tmp/inkling-compact-investigation",
    )
    return config


def native_masks(rows, index, config):
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig  # noqa: PLC0415

    from competition.workflows.sales_cloud.investigation.generation import public_prefix  # noqa: PLC0415
    from halo.data.chat_render import tokenize_rendered  # noqa: PLC0415
    from halo.data.collators.padded import DataCollatorForCompletionOnlyLM  # noqa: PLC0415
    from halo.data.pipeline.rejected_rows import is_valid_example  # noqa: PLC0415
    from halo.data.pipeline.text_rows import build_chat_row_processor  # noqa: PLC0415
    from halo.data.turn_markers import resolve_eos_token_ids  # noqa: PLC0415
    from halo.model_loading.tokenizer_setup import reject_unrendered_reasoning_effort  # noqa: PLC0415

    if (
        config["model_name_or_path"] != _INKLING
        or config["model_revision"] != _REVISIONS[_INKLING]
        or config["reasoning_effort_field"] != "effort"
        or config["train_on_last_assistant_only"] is not True
        or config["train_on_completions_only"] is not True
        or config["dataset"] != ["train.jsonl"]
        or config["eval_strategy"] != "no"
    ):
        raise ValueError("Expected the pinned Inkling compact single-split, final-assistant recipe")
    kwargs = {"local_files_only": True, "revision": config["model_revision"]}
    tokenizer = AutoTokenizer.from_pretrained(_INKLING, **kwargs)
    tokenizer.pad_token = config["pad_token"]
    reject_unrendered_reasoning_effort(tokenizer, config["reasoning_effort_field"])
    stops = resolve_eos_token_ids(
        tokenizer, AutoConfig.from_pretrained(_INKLING, **kwargs), GenerationConfig.from_pretrained(_INKLING, **kwargs)
    )
    processor = build_chat_row_processor(
        tokenizer,
        config["max_length"],
        config["conversation_field"],
        reasoning_effort_field=config["reasoning_effort_field"],
        eos_token_ids=stops,
    )
    marker = config["assistant_message_template"]
    header = tokenizer.convert_tokens_to_ids(marker)
    collator = DataCollatorForCompletionOnlyLM(
        marker, tokenizer=tokenizer, eos_token_ids=stops, train_on_last_assistant_only=True
    )
    records = []
    for row, meta in zip(rows, index, strict=True):
        if row["effort"] != "none":
            raise ValueError("All training and generation prompts must have reasoning effort none")
        feature = processor(row)
        if not is_valid_example(feature):
            raise ValueError(f"{meta['id']}: default training preprocessing dropped this conversation")
        ids = feature["input_ids"]
        batch = collator([{"input_ids": ids}])
        labels = batch["labels"][0].tolist()
        counts = audit.verify_labels(ids, labels, row["messages"], tokenizer, stops, header)
        prefix, _ = public_prefix(tokenizer, row["messages"][:-1])
        generation_ids = tokenize_rendered(tokenizer, prefix, for_generation=True, return_token_type_ids=False)[
            "input_ids"
        ]
        start = next(i for i, label in enumerate(labels) if label != -100)
        if ids[: start + 2] != generation_ids or ids != batch["input_ids"][0].tolist():
            raise ValueError(f"{meta['id']}: training tokens differ from the public generation prefix")
        records.append({**meta, **counts, "generation_prefix_sha256": hashlib.sha256(prefix.encode()).hexdigest()})
    return {
        "rows": records,
        "input_tokens": sum(r["input_tokens"] for r in records),
        "supervised_tokens": sum(r["supervised_tokens"] for r in records),
        "answer_content_tokens": sum(r["answer_content_tokens"] for r in records),
        "masked_historical_assistant_turns": sum(r["masked_historical_assistant_turns"] for r in records),
        "longest_input": max(r["input_tokens"] for r in records),
        "min_supervised_tokens": min(r["supervised_tokens"] for r in records),
        "max_supervised_tokens": max(r["supervised_tokens"] for r in records),
        "packages": {name: version(name) for name in ("halo", "torch", "transformers", "tokenizers")},
    }


def export(output):
    rows, index = dataset()
    config = recipe()
    files = {
        "train.jsonl": "".join(compact.encode(row) + "\n" for row in rows),
        "train.yaml": yaml.safe_dump(config, sort_keys=False),
    }
    report = {
        "model": config["model_name_or_path"],
        "revision": config["model_revision"],
        "effort": "none",
        "families": dict(Counter(r["family"] for r in index)),
        "training_conversations": len(rows),
        "file_sha256": {name: hashlib.sha256(s.encode()).hexdigest() for name, s in files.items()},
        **native_masks(rows, index, config),
    }
    files["audit.json"] = json.dumps(report, indent=2) + "\n"
    corpus.write_files(output, files)
    return {
        "training_conversations": len(rows),
        "supervised_tokens": report["supervised_tokens"],
        **report["file_sha256"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    sys.stdout.write(json.dumps(export(parser.parse_args().output), indent=2) + "\n")
