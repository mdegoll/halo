"""Compare scalar and batched compatibility checks on the same released tokenizers."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

from transformers import AutoTokenizer
from halo.model_loading import tokenizer_backend as backend


def expected_ids(tokenizer, probes, batched):
    options = dict(add_special_tokens=False, truncation=False, return_attention_mask=False)
    if not batched:
        return [tokenizer(text, **options)["input_ids"] for text in probes]
    return [
        ids
        for start in range(0, len(probes), 128)
        for ids in tokenizer(probes[start : start + 128], padding=False, **options)["input_ids"]
    ]


def study(model, directory):
    tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True)
    probes = backend._equivalence_probes(tokenizer)
    probes.extend(f"a{token}b" for token in tokenizer.get_added_vocab())
    encoder = backend.gigatoken.Tokenizer(tokenizer)
    actual = encoder.encode_batch(probes, parallel=False).to_list()
    observations = []
    for index in range(5):
        for batched in ([True, False] if index % 2 == 0 else [False, True]):
            start = time.perf_counter()
            result = expected_ids(tokenizer, probes, batched)
            elapsed = time.perf_counter() - start
            assert result == actual, f"{model}: tokenizer probe mismatch"
            observations.append(dict(pair=index, batched=batched, seconds=elapsed))
    medians = [
        statistics.median(r["seconds"] for r in observations if r["pair"] and r["batched"] == value)
        for value in (False, True)
    ]
    print(model, "probes", len(probes), "guard milliseconds", *[round(v*1000, 2) for v in medians], flush=True)
    return dict(model=model, probes=len(probes), probe_sha256=hashlib.sha256(json.dumps(actual).encode()).hexdigest(),
                observations=observations, scalar_seconds=medians[0], batched_seconds=medians[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("models", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = {}
    for model in ("gemma", "mistral", "meta", "nemotron"):
        out[model] = study(model, args.models / model)
        args.out.write_text(json.dumps(out, indent=2) + "\n")
