# Packed text preparation for NVIDIA Nemotron 3.5 Lightning

Team lead: @mdegoll

The `opt-nemotron` data-processing entry uses `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. The designated public fork branch is `feat/opt-nemotron`. [Pinned model release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)

## Method

Halo maps batches of unpadded documents and encodes each one separately. It omits temporary attention masks, drops rows with no IDs during the map, and passes the remaining IDs to the existing packer. The reference row measures batched mapping, mask omission and inline filtering together. [Packed-text map](../halo/data/preprocessed/tokenization.py)

## Measurement

One RTX PRO 6000 Blackwell server used 16 pinned host CPUs to prepare 100,000 FineWeb-Edu documents. Across three timed repeats per side, median prep was **23.332 s on the base and 17.503 s on the mask**. Median process time was 38.1 and 32.3 s. Median prep took 24.98% less time. Throughput rose from 4,286.0 to 5,713.3 input rows/s, a 33.30% increase. [Organizer report](artifacts/nemotron-packed-text/rtx/report.txt) · [Every launch](artifacts/nemotron-packed-text/rtx/timings.json) · [Output checks](artifacts/nemotron-packed-text/rtx/audit.json)

We left `run.hardware` empty because the organizers rerun CPU rows on the closest available hardware, usually the CPUs of a default B200 node. [Organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669)

| Launch | Prep base / mask (s) | Process base / mask (s) |
|---|---:|---:|
| Warm-up | 23.240 / 17.528 | 38.0 / 32.4 |
| 1 | 22.809 / 17.503 | 37.9 / 32.3 |
| 2 | 23.332 / 17.528 | 38.1 / 32.4 |
| 3 | 23.377 / 17.104 | 38.1 / 32.0 |
| Fresh checkout | 22.918 / 17.347 | 37.8 / 32.3 |

The full clean command, including downloads, took 71.738 s for the base and 63.729 s for the mask. All ten outputs matched across 22,345 packed rows, 91,192,683 ordered IDs and all document lengths. A separate eight-CPU pilot saved 26.33% in median paired prep time. In its third pair the mask process took 2.186 s longer. Local checks matched on WikiText-2, EOS boundaries and 10,240 generated documents. [CPU measurements](artifacts/nemotron-packed-text/native-cpu/README.md) · [Local output checks](artifacts/nemotron-packed-text/local/nemotron-results.json) · [WikiText-2 release](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) · [Generated holdouts](artifacts/nemotron-packed-text/local/generated-holdouts.json)

Run on each clean checkout in Halo's public Blackwell 1.3.0 image.

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## Platforms used

Hugging Face Jobs billed $0.412497 for the RTX job and $0.008500 for the eight-CPU pilot. The held-out checks ran in local Docker on Apple Silicon. Training-step time and GPU memory remain unmeasured. The wider CPU suite's GPT-OSS pinned-routing gradient check failed on both the mask and the unmodified base. [RTX receipt](artifacts/nemotron-packed-text/rtx/billing.json) · [CPU receipt](artifacts/nemotron-packed-text/native-cpu/billing.json) · [Shared-mask validation](artifacts/nemotron-packed-text/local/shared-mask-validation.txt)

## Reuse

Tinygrad's treatment of uniform tensors inspired omitting the mask. Karpathy's autoresearch informed the use of a fixed workload and evaluator. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
