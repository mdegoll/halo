# Packed text preparation for Gemma 4

Team lead: @mdegoll

Our Inkling data-processing change raised throughput by 19.42% in a native CPU trial using `google/gemma-4-26B-A4B-it`. The official eligible-host comparison is pending. The designated public fork branch for `opt-gemma` is `feat/opt-gemma`. [Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [CPU comparison](artifacts/gemma-packed-text/native-cpu/report.txt)

## Method

Halo's packer needs the token IDs of each unpadded document. The base writes an attention mask of ones alongside those IDs and scans the tokenized rows for empty sequences. Our change keeps each nonempty sequence as the tokenizer produces it and passes the IDs to the same packer. The Gemma benchmark hashes both token IDs and document lengths in row order.

## Measurement

The native CPU trial compared three runs per side over 100,000 FineWeb-Edu documents with 16 pinned workers. Median preparation time fell from 28.254 to 23.659 seconds and the whole launch fell from 43.5 to 39.0 seconds. Each launch produced the same 90,458,604 token IDs and document boundaries. The gain passed the condition we set for trying an eligible GPU host. [Trial protocol](artifacts/gemma-packed-text/native-protocol.json) · [Native results](artifacts/gemma-packed-text/native-cpu/result.json) · [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

On two emulated x86 CPUs, median preparation time fell from 24.72 to 20.75 seconds over 4,096 documents, but median time from launch to exit rose from 44.56 to 47.07 seconds. Token IDs and document boundaries matched on both this sample and WikiText-2. [All local runs](artifacts/gemma-packed-text/local-pilot.json) · [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

From the root of a clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

## Platforms used

Modal ran the native CPU trial in one x86 VM for 389.699401 seconds at $0.26741259 before credits. Docker Desktop ran the emulated pilot. The shared code passed its packing regression tests on Hugging Face Jobs. The broader CPU suite reproduced a GPT-OSS failure on both revisions. [Modal usage](artifacts/gemma-packed-text/native-cpu/usage.json) · [Regression results](artifacts/gemma-packed-text/shared-code-validation.txt)

## Reuse and scope

Tinygrad's scalar expansion for uniform tensors inspired omitting the mask. Karpathy's autoresearch informed the choice to fix the evaluator and code revision before measuring. This benchmark covers offline preparation of packed raw text. Training-step time and GPU memory use remain unmeasured. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
