# Read the next Parquet batch while packing Nemotron documents

Team lead: @mdegoll

[Writeup](https://huggingface.co/spaces/mdegoll/halo-opt-nemotron) · [Code](https://github.com/mdegoll/halo/tree/feat/opt-nemotron-astra-sprint)

`opt-nemotron` · Data processing · Public fork branch `feat/opt-nemotron-astra-sprint`

Halo prepared 100,000 FineWeb-Edu documents in 2.0455 seconds, down from 22.7385 seconds on stock Halo. The [reference benchmark](artifacts/nemotron-sprint/official-report.txt) measured **11.116× the throughput** on 16 pinned CPUs. Median process time went from 37.45 to 17.35 seconds. All 22 launches produced the same ordered tokens and document boundaries. This measures data preparation only.

## Method

The opt-in path uses Gigatoken 0.9.0 even when the configuration says `tokenizer_backend: hf`. It checks sample token IDs against the [nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) tokenizer and stops on any mismatch. After filtering, the packer works on the same batches as Halo. It tracks how much space remains in each open bin, preserving source order for equal lengths and queue order for equal space. It copies each retained token into its final position and adds the end token when space remains. One reader decodes the next Parquet batch while two workers pack. The writer drains completed batches in order. The reader stops before the file closes, including on errors. Split and wrapped packing still use TRL.

In a [second comparison](artifacts/nemotron-sprint/README.md) on the same host, the previous two-worker stream took 2.6295 seconds and the new version took 2.006 seconds. The difference was outside the kit's noise band. [CPU tests](reproduction/nemotron-tests.json) found one GPT-OSS gradient assertion that also fails on stock Halo.

## Reproduce

Run the following command in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with fresh scratch space at `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and on this branch. The [reproduction notes](reproduction/README.md) link the pinned inputs and both comparisons.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
~~~

## Prior work

We studied the public streaming and packing approaches of [James Begin](https://github.com/James-Begin/halo/blob/769d5bddb991584923c17a6575df0773af824ec8/competition/submission.yaml), [DevMortimer](https://github.com/DevMortimer/halo/blob/eaa39ccb022c04d4ccadc05562f5cba1f38be35a/competition/submission.yaml), [zhangys2](https://github.com/zhangys2/halo/blob/488effc90fa9e34ff884cdebca11df631b409b00/competition/submission.yaml). We tested a Python queue and a NumPy gather against TRL. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) informed the earlier mask change. [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) informed the experiment loop.

## Platforms used

Codex helped implement and test the changes. Local Docker ran the CPU checks. One Hugging Face Jobs run used an RTX PRO 6000 host for 11 billed minutes.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
