# Packed text preparation for Meta Muse Glimmer

Team lead: @mdegoll

The `opt-meta` data-processing candidate uses `meta-models/Muse-Glimmer-30B`. Its designated public fork branch is `feat/opt-meta`. The eligible-hardware result is pending. [Pinned model release](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)

## Method

Halo’s packed-text map encodes unpadded documents. It can pass nonempty token IDs to the existing packer without constructing an all-ones attention mask for each document or filtering the tokenized rows in a second pass. This is the same implementation we tested on Inkling. [Halo benchmark config](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

## Measurement

On eight native CPU workers, the mask reduced preparation time in all four timed pairs on the 100,000-document FineWeb-Edu sample. The median within-pair reduction was 26.52%. Median prep times by revision were 91.325 and 66.788 seconds. From process start to exit, they were 111.444 and 87.338 seconds. All ten runs, including warm-ups, produced the same 21,713 packed rows, 88,599,483 ordered token IDs and document lengths. Local controls also checked the full WikiText-2 raw test split and packing boundaries with EOS enabled and disabled. [Timed measurements](artifacts/glimmer-packed-text/native-cpu/audit.json) · [Local checks](artifacts/glimmer-packed-text/local/meta-gpt-results.json) · [FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

The organizer’s 16-worker row can be run from a clean checkout in the public Halo image with

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

## Platforms used

The native CPU comparison used Hugging Face Jobs and the public Halo Blackwell image, at a compute cost of at most $0.01. The local output checks used Docker on Apple Silicon. This measures offline data preparation. Training-step time and GPU memory use remain unmeasured. [CPU job receipt](artifacts/glimmer-packed-text/native-cpu/job.json) · [Source and recordings](artifacts/glimmer-packed-text/native-cpu/replay.tar.gz)

## Reuse

Tinygrad’s treatment of uniform tensors inspired omitting the mask. Karpathy’s autoresearch informed our use of a fixed workload and evaluator. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
