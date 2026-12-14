# Streaming Gemma 4 with one packer

Team lead: @mdegoll

[Writeup](https://huggingface.co/spaces/mdegoll/halo-opt-gemma) · [Code](https://github.com/mdegoll/halo/tree/feat/opt-gemma)

Track `opt-gemma` · Data processing · Public fork branch `feat/opt-gemma` in `mdegoll/halo`

The google/gemma-4-26B-A4B-it tokenizer produced 22,159 packed rows from 100,000 FineWeb-Edu documents. Median preparation fell from 29.4745 to 5.4805 seconds. Throughput rose from 3,393.0 to 18,246.9 input rows per second (5.377×). The reference kit timed four alternating pairs after a warm-up on each side. It used 16 pinned CPUs on one RTX PRO 6000 host. All 90,458,604 token IDs matched in order. Every document length matched too. We measured preparation through readback. We did not time training.

We stream the Parquet text column through Gigatoken, count documents after filtering and write one Arrow file. A single worker packs the batches in sequence. With `HALO_STREAM_PACKED_TEXT=1` the encoder is Gigatoken even when the configuration records `tokenizer_backend: hf`. The stream requires one local raw-text train split. A probe mismatch stops preparation.

The mask control skipped temporary attention masks but still built a tokenized dataset. Streaming raised throughput by a factor of 4.493 against that control. Two packing workers fell inside the noise margin on both CPU screens. On four CPUs the median rose from 4.776 to 4.7935 seconds. We kept serial packing.

[Original comparison](artifacts/stream-transfer/report.txt) · [Control](artifacts/stream-transfer/rtx-mask-report.txt) · [Raw logs](artifacts/stream-transfer/rtx-launches.tar.gz) · [Checks](artifacts/stream-transfer/rtx-verification.json) · [Article](writeup/index.html)

## Reproduce

Run this in separate clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the submission with the Blackwell 1.3.0 image. Use a fresh `REF_ROOT` and `HF_HOME` outside the checkout on each side. Compare `batch_digests_sha256` in the two results.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-data-processing-cpu16
~~~

[Row and configuration](submission.yaml) · [Additional checks](reproduction/README.md)

## Prior work

[James Begin](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described streaming Parquet, parallel encoding and ordered Arrow output. We kept Halo's TRL packer and its batch boundaries after filtering. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) informed the earlier mask change. [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) informed the fixed comparisons. The six model entries share the streaming code.

## Platforms used

Hugging Face Jobs ran the reference comparison. Local Docker ran CPU checks. GitHub hosts the code and Hugging Face hosts the model files and data. Codex assisted with implementation and review. Modal ran the earlier mask comparison for 389.699401 seconds on CPU and 582.000208 seconds on the RTX host, including clean replays. Those jobs cost $0.94558087 before credits. [Launcher](artifacts/gemma-packed-text/modal-launch.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
