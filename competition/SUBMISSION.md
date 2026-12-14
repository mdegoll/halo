# Measuring two packing workers on Mistral Small 4

Team lead: @mdegoll

[Writeup](https://huggingface.co/spaces/mdegoll/halo-opt-mistral) · [Code](https://github.com/mdegoll/halo/tree/feat/opt-mistral)

Track `opt-mistral` · Data processing · Public fork branch `feat/opt-mistral` in `mdegoll/halo`

The mistralai/Mistral-Small-4-119B-2603 tokenizer produced 22,345 packed rows from 100,000 FineWeb-Edu documents. Median preparation fell from 22.571 to 2.947 seconds. Throughput rose from 4,430.5 to 33,934.2 input rows per second (7.659×). The reference kit timed four alternating pairs after a warm-up on each side. It used 16 pinned CPUs on one RTX PRO 6000 host. All 91,192,682 token IDs matched in order. Every document length matched too. We measured preparation through readback. We did not time training.

We stream the Parquet text column through Gigatoken, count documents after filtering and write one Arrow file. Two workers call the existing TRL packer on independent batches. One writer drains them in source order. With `HALO_STREAM_PACKED_TEXT=1` the encoder is Gigatoken even when the configuration records `tokenizer_backend: hf`. The stream requires one local raw-text train split. A probe mismatch stops preparation.

On the same host and input stream, two packing workers delivered 1.458× the throughput of one and won three of four pairs. Pair three took 4.182 seconds with serial packing and 4.252 with two workers.

[Original comparison](artifacts/packing-workers/official-report.txt) · [Control](artifacts/packing-workers/serial-report.txt) · [Raw logs](artifacts/packing-workers/rtx-launches.tar.gz) · [Checks](artifacts/packing-workers/rtx-verification.json) · [Article](writeup/index.html)

## Reproduce

Run this in separate clean checkouts of `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and the submission with the Blackwell 1.3.0 image. Use a fresh `REF_ROOT` and `HF_HOME` outside the checkout on each side. Compare `batch_digests_sha256` in the two results.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
~~~

[Row and configuration](submission.yaml) · [Additional checks](reproduction/README.md)

## Prior work

[James Begin](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described streaming Parquet, parallel encoding and ordered Arrow output. We kept Halo's TRL packer and its batch boundaries after filtering. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) informed the earlier mask change. [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) informed the fixed comparisons. The six model entries share the streaming code.

## Platforms used

Hugging Face Jobs ran the reference comparison. Local Docker ran CPU checks. GitHub hosts the code and Hugging Face hosts the model files and data. Codex assisted with implementation and review.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
