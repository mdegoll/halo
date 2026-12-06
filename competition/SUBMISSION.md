# Packed text preparation for OpenAI gpt-oss-20b

Team lead: @mdegoll

The `opt-gpt-oss` data-processing entry uses `openai/gpt-oss-20b`. The designated public fork branch is `feat/opt-gpt-oss`. The official 16-worker comparison on eligible hardware is pending. [Pinned model release](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)

## Method

Halo encodes each unpadded document separately. The map drops rows with no token IDs as it goes and sends the remaining IDs to the existing packer. This removes the temporary attention masks and a second pass through the data. [Packed-text map](../halo/data/preprocessed/tokenization.py)

## Measurement

Local CPU checks matched all ordered token IDs, document lengths and saved field types across 96 FineWeb-Edu documents, the full 4,358-row WikiText-2 raw test split and boundary cases with EOS on and off. [Local outputs](artifacts/gpt-oss-packed-text/local/meta-gpt-results.json) · [Replay](artifacts/gpt-oss-packed-text/local/meta-gpt-replay.tar.gz) · [WikiText](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

From each clean checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

## Platforms used

The local output checks ran in Docker on Apple Silicon. The workload measures offline data preparation. Training-step time and GPU memory use remain unmeasured.

## Reuse

Tinygrad's treatment of uniform tensors inspired omitting the mask. Karpathy's autoresearch informed the use of a fixed workload and evaluator. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) · [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) · [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
