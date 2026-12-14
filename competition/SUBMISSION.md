# Packing Inkling 2 Small in parallel

Team lead: @mdegoll

[Writeup](https://huggingface.co/spaces/mdegoll/halo-opt-inkling) · [Code](https://github.com/mdegoll/halo/tree/feat/opt-inkling)

Track `opt-inkling` · Data processing · Public fork branch `feat/opt-inkling` in `mdegoll/halo`

The thinkingmachines/Inkling-2-Small tokenizer produced 23,469 packed rows from 100,000 FineWeb-Edu documents. Median preparation fell from 25.676 to 3.1695 seconds. Throughput rose from 3,895.3 to 31,551.2 input rows per second (8.099×). The reference kit timed four alternating pairs after a warm-up on each side. It used 16 pinned CPUs on one RTX PRO 6000 host. All 95,781,865 token IDs matched in order. Every document length matched too. We measured preparation through readback. We did not time training.

We stream the Parquet text column through Gigatoken, count documents after filtering and write one Arrow file. Two workers call the existing TRL packer on independent batches. One writer drains them in source order. With `HALO_STREAM_PACKED_TEXT=1` the encoder is Gigatoken even when the configuration records `tokenizer_backend: hf`. The stream requires one local raw-text train split. A probe mismatch stops preparation.

On the same host and input stream, two packing workers delivered 1.361× the throughput of one and won all four pairs.

[Original comparison](artifacts/packing-workers/official-report.txt) · [Control](artifacts/packing-workers/serial-report.txt) · [Raw logs](artifacts/packing-workers/rtx-launches.tar.gz) · [Checks](artifacts/packing-workers/rtx-verification.json) · [Article](writeup/index.html)

## Reproduce

Run this in separate clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the submission with the Blackwell 1.3.0 image. Use a fresh `REF_ROOT` and `HF_HOME` outside the checkout on each side. Compare `batch_digests_sha256` in the two results.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
~~~

[Row and configuration](submission.yaml) · [Additional checks](reproduction/README.md)

## Prior work

[James Begin](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described streaming Parquet, parallel encoding and ordered Arrow output. We kept Halo's TRL packer and its batch boundaries after filtering. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) informed the earlier mask change. [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) informed the fixed comparisons. The six model entries share the streaming code.

## Platforms used

Hugging Face Jobs ran the reference comparison. Local Docker ran CPU checks. GitHub hosts the code and Hugging Face hosts the model files and data. Codex assisted with implementation and review. Modal ran the first CPU and RTX streaming tests for $0.75649971, including a failed startup, and the 1,048.001145-second serial comparison for $1.24469091 before credits. [Launcher](reproduction/modal.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
