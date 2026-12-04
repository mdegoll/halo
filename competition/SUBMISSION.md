# Packed text preparation for Mistral Small 4

Team lead: @mdegoll

Our `opt-mistral` data-processing entry tests the change we first measured on Inkling. It uses the released tokenizer for `mistralai/Mistral-Small-4-119B-2603`. The designated public fork branch is `feat/opt-mistral`. [Mistral tokenizer](https://huggingface.co/mistralai/Mistral-Small-4-119B-2603/tree/a11f36bebf709121056b1dbcc943d1c6afbe494d)

## Method

Halo encodes each raw document without padding. Its packer consumes token IDs, so the dataset map can omit the all-ones attention masks and drop empty sequences while encoding a batch. The packer still receives the IDs in document order. The pilot also compares this implementation with one that passes groups of documents into the native tokenizer. [Pilot protocol](artifacts/mistral-packed-text/design.json)

## Measurement

The mask reduced median paired preparation time by 13.27% on eight native CPU workers and 100,000 FineWeb-Edu documents. It won five of six timed pairs. The batching layer won four of six against the mask. All three implementations produced identical ordered IDs, document lengths and Arrow types on the full sample and on the local WikiText and boundary controls. Whole-process results on the small emulated FineWeb sample varied with execution order. An eligible-hardware result is pending. [Native timings](artifacts/mistral-packed-text/native-cpu/README.md) · [Local controls](artifacts/mistral-packed-text/local/README.md) · [FineWeb-Edu source](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

From a clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## Platforms used

Hugging Face Jobs ran the native CPU comparison in the public Halo Blackwell image. The local pilot used Docker Desktop on Apple Silicon with an emulated x86 CPU in the public Halo Hopper image.

## Reuse and scope

Tinygrad's scalar expansion for uniform tensors inspired omitting the masks. Karpathy's autoresearch informed the use of fixed revisions and a fixed evaluator. The workload covers offline packing of raw text. Training-step time and GPU memory use remain unmeasured. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
