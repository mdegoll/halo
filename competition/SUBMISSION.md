# Packed raw-text preparation for Inkling 2

Team lead: @mdegoll

On the `opt-inkling` data-processing row, median preparation time fell from 25.471 to 18.394 seconds (27.78%). Every run produced the same 23,469 packed rows and 95,781,865 token IDs, with identical document boundaries. The intended public fork branch is `feat/opt-inkling`.

## Method

Halo encodes raw documents without padding. During a packed bake, it keeps each nonempty token sequence and passes the IDs to the packer. It can decide which documents to keep before writing an attention mask or reading the tokenized rows a second time. End-of-sequence handling and the packing algorithm are shared with the ordinary preprocessing path.

## Measurement

The unmodified `inkling2-small-data-processing-cpu16` row timed 100,000 FineWeb-Edu documents with the released Inkling tokenizer, 16 pinned CPUs and three interleaved runs per commit after warm-up. Median throughput rose from 3,926.0 to 5,436.6 input rows per second. The input, packed-output, cold-cache and whole-launch checks passed. The timing covers the combined change to packed raw-text preparation. [Reference results](artifacts/inkling-packed-text/result.json) · [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

From a clean checkout inside the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

With separate empty caches, this command took 71 seconds on the base and 64 seconds on the change. Both returned the same packed-batch digest.

## Platforms used

Hugging Face Jobs ran the comparison and both clean reproductions on one NVIDIA RTX PRO 6000 Blackwell Server Edition for 484.617 seconds. The preparation row uses the host's CPUs. Separate CPU workers ran the regression tests in the same public `blackwell-1.3.0` image. [Test results](artifacts/inkling-packed-text/validation.txt)

## Reuse and scope

Tinygrad's optional scalar expansion for uniform tensors illustrates how a consumer can use a constant without writing a full buffer. Halo applies this idea to the intermediate mask using its existing tokenizer, Arrow datasets and TRL packer. Standalone tokenization and chat preparation retain their output schemas. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86)

Karpathy's autoresearch informed the experiment design. We fixed the evaluator, tied the hypothesis to a commit and recorded the outcome against a baseline. [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
