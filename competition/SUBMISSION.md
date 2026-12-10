# Packed text preparation for Meta Muse Glimmer

Team lead: @mdegoll

The `opt-meta` data-processing candidate uses `meta-models/Muse-Glimmer-30B`. Its designated public fork branch is `feat/opt-meta`. [Pinned model release](https://huggingface.co/meta-models/Muse-Glimmer-30B/tree/1297fd7dfeac4598948a5d15886968435c81c2b7)

## Method

Halo encodes unpadded documents one at a time. The batched map omits each document's all-ones attention mask and drops empty token lists as it goes. The packer receives the same IDs in the same order. [Halo benchmark config](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

## Measurement

On one RTX PRO 6000 Blackwell host, the unmodified reference row prepared 100,000 FineWeb-Edu documents with 16 pinned CPU workers. Median prep time fell from **25.425 to 20.093 seconds** across three cold measurements per side. The mask cut prep time by 20.97% and raised input rows per second by 26.5%. Median time from process start to exit went from 41.1 to 36.0 seconds. The organizers specify an empty `run.hardware` for CPU-only rows. [Organizer CPU-row FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe979081bd94ede0a4e0aa3533) · [Official report](artifacts/glimmer-packed-text/rtx/report.txt) · [All measurements](artifacts/glimmer-packed-text/rtx/result.json)

All eight reference launches and both clean reproductions agreed on 21,713 packed rows, 88,599,483 ordered token IDs and every document length. Clean runs took 74 seconds on the base and 68 on the mask. A separate eight-CPU test reduced median paired prep time by 26.52% across four pairs. The code also matched on WikiText-2 and at packing boundaries with EOS on and off. [Digest and replay checks](artifacts/glimmer-packed-text/rtx/stage-crosscheck.json) · [CPU measurements](artifacts/glimmer-packed-text/native-cpu/audit.json) · [Held-out checks](artifacts/glimmer-packed-text/local/meta-gpt-results.json) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

Use the public Halo Blackwell 1.3.0 image on clean checkouts of base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and mask `972c1d054310ca56e91c6976ac21d061ab8294b2`.

```bash
python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

## Platforms used

Hugging Face Jobs billed $0.010000 for the CPU pilot and $0.412497 for the RTX comparison and clean reproductions. The preparation ran on the host CPUs. Docker on Apple Silicon ran the local output checks. Training-step time and peak GPU memory remain unmeasured. [RTX receipt](artifacts/glimmer-packed-text/rtx/job.json) · [CPU receipt](artifacts/glimmer-packed-text/native-cpu/billing.json)

## Reuse

Tinygrad's treatment of uniform tensors inspired omitting the mask. Karpathy's autoresearch informed our use of a fixed workload and evaluator. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
