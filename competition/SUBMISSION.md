# Pack streamed text on two workers for Nemotron Lightning

Team lead: @mdegoll

Private opt-nemotron experiment on nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16. The mask on feat/opt-nemotron remains the candidate.

Two threads pack independent batches of retained documents. The writer takes each result in input order. Only two batches can be in flight.

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.417× original Halo throughput (22.7775 → 2.706 s). Against serial streaming on that same host, two workers took 2.7635 s versus 3.94 s and won 4 of 4 pairs. The direct comparison scored 1.425×.

Eight pinned CPUs measured 1.028× serial throughput (9.205 → 8.954 s). The difference fell inside the noise margin. Four local CPUs measured 1.349× serial throughput (3.4975 → 2.591 s).

All 91,192,683 token IDs and the document lengths of 22,345 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled.

## Reproduce

Run this on clean checkouts of original Halo and the two-worker revision in the public Blackwell 1.3.0 image.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16
~~~

[All pairs, source revisions and output checks](artifacts/packing-workers/README.md)

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. [Receipts](artifacts/packing-workers/receipts.json)

## Prior work

James Begin described the streaming Parquet and native encoder method. We reused the two-worker change first tested on Muse Glimmer. [Sources, model and dataset versions](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
