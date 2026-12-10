# Packed text preparation for Mistral Small 4

Team lead: @mdegoll

Our `opt-mistral` data-processing entry tests the change we first measured on Inkling. It uses the released tokenizer for `mistralai/Mistral-Small-4-119B-2603`. The designated public fork branch is `feat/opt-mistral`. [Mistral tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)

## Method

Halo encodes each raw document without padding. Its packer consumes token IDs, so the dataset map can omit the all-ones attention masks and drop empty sequences while encoding a batch. The packer still receives the IDs in document order. The pilot also compares this implementation with one that passes groups of documents into the native tokenizer. [Pilot protocol](artifacts/mistral-packed-text/design.json) · [Halo benchmark config](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml)

## Measurement

On one RTX PRO 6000 Blackwell host with 16 pinned CPU workers, the median preparation time fell from **23.107 to 17.886 seconds** on 100,000 FineWeb-Edu documents. That is 22.59% less preparation time and 29.19% more input rows per second. Median time from launch to exit fell from 38.6 to 34.0 seconds. All eight launches, including both warm-ups, matched on 22,345 packed rows, 91,192,682 ordered IDs and every document length. Independent clean runs took 74 and 69 seconds. [Official report](artifacts/mistral-packed-text/rtx/report.txt) · [Launch recordings](artifacts/mistral-packed-text/rtx/launches.tar.gz) · [Reproduction audit](artifacts/mistral-packed-text/rtx/audit.json)

We left `run.hardware` empty because the organizers rerun CPU rows on the closest available hardware, usually the CPUs of a default B200 node. [Organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669)

On eight native CPUs the mask reduced median paired prep by 13.27%. Adding tokenizer batching beat the mask in four of six pairs. On the small emulated sample whole-launch timings changed direction with run order. All three implementations matched on the full corpus, WikiText-2 and packing boundaries. [Native timings](artifacts/mistral-packed-text/native-cpu/README.md) · [Local controls](artifacts/mistral-packed-text/local/README.md) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [WikiText-2](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

From a clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## Platforms used

Hugging Face Jobs ran the native CPU and RTX tests in the public Halo Blackwell image. The local pilot used Docker on Apple Silicon. The shared mask code passed its packing tests. One GPT-OSS gradient assertion failed on both the mask and unmodified base. [RTX job receipt](artifacts/mistral-packed-text/rtx/job.json) · [Shared regression checks](artifacts/mistral-packed-text/shared-code-validation.txt)

## Reuse and scope

Tinygrad's scalar expansion for uniform tensors inspired omitting the masks. Karpathy's autoresearch informed the use of fixed revisions and a fixed evaluator. The workload covers offline packing of raw text. Training-step time and GPU memory use remain unmeasured. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
