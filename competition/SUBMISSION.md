# Read the next Parquet batch while packing Nemotron documents

Team lead: @mdegoll

Experimental branch `feat/opt-nemotron-astra-sprint` for `opt-nemotron`, data processing. The private draft has no official score. The release candidate and its writeup remain at `909fefd1d6ce0038ca9473764b9e9965b6b234b9`.

## Method

We stream a local Parquet file through Gigatoken and verify sample token IDs against nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16. After filtering, the packer works on the same batches as Halo. It tracks how much space remains in each open bin, preserving source order for equal lengths and queue order for equal space. It copies each retained token into its final position and adds the end token when space remains. One reader decodes the next Parquet batch while two workers pack. The writer drains completed batches in order. The reader stops before the file closes, including on errors. Split and wrapped packing still use TRL.

The [CPU pilot](artifacts/packed-bfd/README.md) compared packing and read-ahead separately. This draft combines both changes and adds explicit cleanup on failure. The pilot covers data preparation and readback. The logs and writeup for earlier experiments describe their original commits.

## Reproduce

Use the pinned Halo image, a clean checkout and fresh scratch space. Run this command at `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and on the experimental branch. The [manifest](submission.yaml) names the reference row, model revision and FineWeb-Edu input.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
~~~

## Prior work

We studied the public streaming and packing approaches of [James Begin](https://github.com/James-Begin/halo/blob/769d5bddb991584923c17a6575df0773af824ec8/competition/submission.yaml), [DevMortimer](https://github.com/DevMortimer/halo/blob/eaa39ccb022c04d4ccadc05562f5cba1f38be35a/competition/submission.yaml), [zhangys2](https://github.com/zhangys2/halo/blob/488effc90fa9e34ff884cdebca11df631b409b00/competition/submission.yaml). We tested a Python queue and a NumPy gather against TRL. [tinygrad](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86) informed the earlier mask change. [autoresearch](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md) informed the experiment loop.

## Platforms used

Codex helped implement the changes. Local Docker ran the CPU checks. The earlier Hugging Face Jobs results belong to the release candidate.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
