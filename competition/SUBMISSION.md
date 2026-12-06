# Packed text preparation for NVIDIA Nemotron 3.5 Lightning

Team lead: @mdegoll

The `opt-nemotron` data-processing entry uses `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. The designated public fork branch is `feat/opt-nemotron`. The official 16-worker comparison on eligible hardware is pending. [Pinned model release](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9)

## Method

Halo encodes each unpadded document separately. The map drops rows with no token IDs as it goes and sends the remaining IDs to the existing packer. This removes the temporary attention masks and a second pass through the data. [Packed-text map](../halo/data/preprocessed/tokenization.py)

## Measurement

The mask cut preparation time in all four paired runs on 100,000 FineWeb-Edu documents. The median paired reduction was 26.33% on one eight-CPU host. Three whole launches finished sooner. In pair three, the mask took 2.186 s longer. All ten outputs, including warm-ups, matched across 22,345 packed rows and 91,192,683 token IDs. [All CPU measurements](artifacts/nemotron-packed-text/native-cpu/README.md)

Local CPU checks matched all ordered token IDs, document lengths and saved field types across 98 FineWeb-Edu documents, the full 4,358-row WikiText-2 raw test split and boundary cases with EOS on and off. [Local outputs](artifacts/nemotron-packed-text/local/nemotron-results.json) · [Replay](artifacts/nemotron-packed-text/local/nemotron-replay.tar.gz) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

Both local runs also matched the ordered IDs, document lengths and Arrow types on 10,240 generated documents. [Holdout results](artifacts/nemotron-packed-text/local/generated-holdouts.json) · [Holdout replay](artifacts/nemotron-packed-text/local/generated-holdout-replay.tar.gz)

From each clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
```

## Platforms used

Hugging Face Jobs billed $0.008500 for the eight-CPU pilot. The untimed output checks ran locally in Docker on Apple Silicon. Training-step time and GPU memory use remain unmeasured. [Itemized charge](artifacts/nemotron-packed-text/native-cpu/billing.json)

## Reuse

Tinygrad's treatment of uniform tensors inspired omitting the mask. Karpathy's autoresearch informed the use of a fixed workload and evaluator. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
