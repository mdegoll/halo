# Packed text preparation for Gemma 4

Team lead: @mdegoll

Halo prepared 100,000 FineWeb-Edu documents with the tokenizer for `google/gemma-4-26B-A4B-it` at 5,423.6 rows per second, up from 4,349.0 (+24.71%). The designated public fork branch for `opt-gemma` is `feat/opt-gemma`. [Benchmark report](artifacts/gemma-packed-text/rtx/report.txt) · [Gemma tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) · [FineWeb-Edu sample](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

## Method

Halo's base implementation writes a one in the attention mask for every token in an unpadded document. The packer takes only token IDs. Our Inkling and Gemma entries use the same change. Halo maps batches of documents, tokenizes each document separately and retains nonempty sequences during encoding. This skips writing the intermediate masks and scanning the tokenized dataset a second time. [Tokenization code](../halo/data/preprocessed/tokenization.py) · [Regression tests](../tests/cpu/data/test_full_sequence_bake.py)

## Measurements

The full sample ran on 16 pinned CPU workers on both the Modal RTX PRO 6000 host and the CPU VM, with one discarded warm-up and three interleaved timed runs per revision. All eight launches on each host produced 22,159 packed rows and 90,458,604 token IDs with identical document boundaries. The emulated pilot used 4,096 documents and four timed runs per side. The organizers specify an empty `run.hardware` for CPU-only rows. [Organizer CPU-row FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe979081bd94ede0a4e0aa3533) · [RTX-host runs](artifacts/gemma-packed-text/rtx/result.json) · [CPU screening runs](artifacts/gemma-packed-text/native-cpu/result.json) · [Emulated pilot](artifacts/gemma-packed-text/local-pilot.json) · [Trial protocol](artifacts/gemma-packed-text/native-protocol.json) · [Halo benchmark config](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

| Host | Median preparation, base / change | Median launch to exit, base / change |
| --- | ---: | ---: |
| RTX PRO 6000 host, 100,000 documents | 22.994 / 18.438 s | 37.2 / 33.3 s |
| CPU VM, 100,000 documents | 28.254 / 23.659 s | 43.5 / 39.0 s |
| Two emulated x86 CPUs, 4,096 documents | 24.72 / 20.75 s | 44.56 / 47.07 s |

The whole launch took longer in the emulated pilot. That pilot also compared the complete packed output on the [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet). On one emulated CPU, all four timed pairs produced identical packed rows. [One-core pilot](artifacts/gemma-packed-text/one-core/paired-audit.json)

A local check with the Gemma tokenizer reproduced all token IDs, document boundaries and Arrow types under all three packing strategies with the end-of-sequence token on and off. [Edge cases](artifacts/gemma-packed-text/edge-cases/verification.json) · [Edge inputs and outputs](artifacts/gemma-packed-text/edge-cases/raw.tar.gz)

## Reproduce

From a clean checkout in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, run

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
```

With empty caches the command took 100 seconds on `db5cca3f2f52` and 92 seconds on `55e03222f39a`. The packed-batch digests matched. [Base replay](artifacts/gemma-packed-text/rtx/repro-base.log) · [Changed replay](artifacts/gemma-packed-text/rtx/repro-head.log) · [All launch logs](artifacts/gemma-packed-text/rtx/launches.tar.gz)

## Platforms used

Modal ran the CPU trial in 389.7 seconds and the RTX comparison with both clean reproductions in 582.0 seconds. The two jobs cost $0.94558087 before credits. Docker Desktop ran the emulated check. The shared code passed its packing tests on Hugging Face Jobs. A GPT-OSS test in the wider suite failed on both revisions. [Modal launcher excerpt](artifacts/gemma-packed-text/modal-launch.md) · [CPU usage](artifacts/gemma-packed-text/native-cpu/usage.json) · [RTX usage](artifacts/gemma-packed-text/rtx/usage.json) · [Regression results](artifacts/gemma-packed-text/shared-code-validation.txt)

## Reuse and scope

Tinygrad's scalar expansion inspired omitting uniform masks. Karpathy's autoresearch informed our choice to fix the evaluator and code revision before measuring. The benchmark times these preparation changes together. Training-step time and GPU memory use remain unmeasured. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
