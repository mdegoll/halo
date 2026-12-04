# Packed text preparation for Gemma 4

Team lead: @mdegoll

This entry tests whether our Inkling data-processing change transfers to the tokenizer for `google/gemma-4-26B-A4B-it`. The designated public fork branch for `opt-gemma` is `feat/opt-gemma`. [Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52)

## Method

Halo's packer needs the token IDs of each unpadded document. The base writes an attention mask of ones alongside those IDs and scans the tokenized rows for empty sequences. Our change keeps each nonempty sequence as the tokenizer produces it and passes the IDs to the same packer. The Gemma benchmark hashes both token IDs and document lengths in row order.

## Measurement

The official Gemma comparison is pending. In the local pilot, median preparation time fell from 24.72 to 20.75 seconds over 4,096 FineWeb-Edu documents. Median time from launch to exit rose from 44.56 to 47.07 seconds. Both versions produced identical token IDs and document boundaries on the FineWeb-Edu sample and the WikiText-2 test split. [All local runs](artifacts/gemma-packed-text/local-pilot.json) · [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

The native CPU trial determines whether to allocate an eligible GPU host. It requires higher median throughput outside the benchmark's noise margin and a shorter median whole launch. [Trial protocol](artifacts/gemma-packed-text/native-protocol.json)

From the root of a clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

## Platforms used

Docker Desktop on Apple Silicon ran the local pilot in the public Halo Hopper image with two emulated x86 CPUs. The shared code also passed its packing regression tests on a Hugging Face Jobs CPU worker. The broader CPU suite had one GPT-OSS failure that also occurred on the base. [Regression results](artifacts/gemma-packed-text/shared-code-validation.txt)

## Reuse and scope

Tinygrad's scalar expansion for uniform tensors inspired omitting the mask. Karpathy's autoresearch informed the choice to fix the evaluator and code revision before measuring. This benchmark covers offline preparation of packed raw text. Training-step time and GPU memory use remain unmeasured. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
