"""Replay the three untimed checks against the recorded ordered rows and Arrow types."""

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import hf_hub_download

from scripts.benchmarks.reference import preparation
from scripts.benchmarks.reference.launching import resolve_model_dir
from scripts.benchmarks.reference.rows import load_rows

COMPETITION = Path(__file__).resolve().parents[1]
WIKI_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"


def _boundary_rows(model: Path) -> list[str | None]:
    source = model / "tokenizer.json"
    tokens = json.loads(source.read_text()) if source.exists() else {}
    special = sorted(item["content"] for item in tokens.get("added_tokens", []) if item.get("special"))
    examples = [
        "",
        None,
        " ",
        "\t\r\n",
        "café cafe\u0301 中文 👩‍💻",
        "def f(x):\n    return x[::-1]",
        "a\u200bb",
        "\x00word\x00",
        "x " * 512,
    ]
    examples.extend("left" + token + "right" for token in special[:4] + special[-4:])
    texts = [examples[i % len(examples)] for i in range(2307)]
    texts[999:1003] = [None, "", "long document " * 6000, " boundary "]
    return texts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", type=Path, help="Offline snapshot of the row’s pinned tokenizer")
    options = parser.parse_args()
    submission = yaml.safe_load((COMPETITION / "submission.yaml").read_text())
    row = load_rows()[submission["extra"]["reference_row"]]
    model = options.tokenizer_dir or Path(resolve_model_dir(row))
    folder = COMPETITION.parent / submission["artifacts"][0]
    name = "heldout-overlap.json" if (folder / "heldout-overlap.json").exists() else "heldout-head.json"
    cases = json.loads((folder / name).read_text())["cases"]
    wiki = Path(
        hf_hub_download(
            "Salesforce/wikitext",
            "wikitext-2-raw-v1/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=WIKI_REVISION,
        )
    )
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        edges = root / "edges.parquet"
        pq.write_table(pa.table({"text": _boundary_rows(model)}), edges, row_group_size=117)
        for label, source, eos, length in (
            ("boundary-eos", edges, True, 128),
            ("boundary-no-eos", edges, False, 128),
            ("wikitext-2-raw-test", wiki, True, 4096),
        ):
            expected = cases[label]
            if hashlib.sha256(source.read_bytes()).hexdigest() != expected["source_sha256"]:
                raise ValueError(f"{label} input bytes changed")
            config = preparation.PreprocessingConfig(
                model_name_or_path=str(model),
                mode="text",
                text_field="text",
                append_eos=eos,
                pack_sequences=True,
                packing_strategy="bfd",
                max_length=length,
                tokenizer_backend="hf",
                num_proc=2,
            )
            output = str(root / label)
            args = preparation.PrepareDatasetArguments(input=str(source), output=output)
            preparation.run_dataset_preparation(args, config)
            train = preparation.read_artifact(output, config)
            digest = preparation.digest_rows(train, ["input_ids", "seq_lengths"])
            if digest != expected["output"] or train.features.to_dict() != expected["features"]:
                raise ValueError(f"{label} packed rows, ordered digests or Arrow schema changed")
            sys.stdout.write(f"{label} {digest['rows']} {digest['tokens']} {digest['content_sha256']}\n")


if __name__ == "__main__":
    main()
