"""Check ordered outputs against the four existing mask controls. This is a correctness test."""

import hashlib
import json
import runpy
import sys
import tarfile
import tempfile
from pathlib import Path

import halo
from scripts.benchmarks.reference import preparation as kit


def main():
    kit.configure_cli_logging(verbose=False)
    tree = Path.cwd().resolve()
    if not Path(halo.__file__).resolve().is_relative_to(tree):
        raise ValueError("Wrong Halo checkout")
    model, wiki, output = map(Path, sys.argv[1:])
    parent = tree / "competition/artifacts/inkling-packed-text/heldout"
    design = json.loads((parent / "design.json").read_text())
    reference = json.loads((parent / "results.json").read_text())["runs"]
    for file in ["config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"]:
        if kit.file_sha256(model / file) != design["tokenizer_files"][file]:
            raise ValueError(file)
    checks = {}
    with tempfile.TemporaryDirectory() as tmp:
        scratch = Path(tmp)
        with tarfile.open(parent / "driver.tar.gz") as bundle:
            code = bundle.extractfile("generalize_control.py").read()
        if hashlib.sha256(code).hexdigest() != design["script_sha256"]:
            raise ValueError("Unexpected generator revision")
        script = scratch / "generalize_control.py"
        script.write_bytes(code)
        cases = runpy.run_path(str(script))["corpus_files"](scratch / "inputs", wiki)
        config = kit.PreprocessingConfig(
            model_name_or_path=str(model),
            mode="text",
            text_field="text",
            append_eos=True,
            pack_sequences=True,
            packing_strategy="bfd",
            max_length=4096,
            tokenizer_backend="hf",
            num_proc=2,
        )
        for name, source in cases.items():
            digest = source["ordered_text_sha256"]
            if digest != design["corpora"][name]["ordered_text_sha256"]:
                raise ValueError("Input changed for " + name)
            args = kit.PrepareDatasetArguments(input=source["path"], output=str(scratch / name))
            kit.run_dataset_preparation(args, config)
            train = kit.read_artifact(args.output, config)
            result = kit.digest_rows(train, ["input_ids", "seq_lengths"])
            previous = [r for r in reference if r["case"] == name]
            if len(previous) != 8 or any(
                r["content_sha256"] != result["content_sha256"] or r["batch_digests"] != result["batch_digests"]
                for r in previous
            ):
                raise ValueError("Output changed for " + name)
            stamp = json.loads((scratch / name / "metadata.json").read_text())
            del stamp["created_at"]
            checks[name] = dict(
                result,
                input_rows=source["rows"],
                ordered_text_sha256=digest,
                schema={field.name: str(field.type) for field in train.data.schema},
                metadata=stamp,
            )
    output.write_text(json.dumps(checks, indent=2) + "\n")


if __name__ == "__main__":
    main()
