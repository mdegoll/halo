# Pack streamed text on two workers for Inkling 2 Small

Team lead: @mdegoll

Private opt-inkling experiment on thinkingmachines/Inkling-2-Small. The mask on feat/opt-inkling remains the candidate.

Two threads pack independent batches of retained documents. The writer takes each result in input order. Only two batches can be in flight.

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.099× original Halo throughput (25.676 → 3.1695 s). Against serial streaming on that same host, two workers took 3.078 s versus 4.1915 s and won 4 of 4 pairs. The direct comparison scored 1.361×.

Eight pinned CPUs measured 1.027× serial throughput (11.247 → 10.949 s). The difference fell inside the noise margin. Four local CPUs measured 1.229× serial throughput (3.678 → 2.993 s).

All 95,781,865 token IDs and the document lengths of 23,469 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled.

## Reproduce

Run this on clean checkouts of original Halo and the two-worker revision in the public Blackwell 1.3.0 image.

~~~bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
~~~

[All pairs, source revisions and output checks](artifacts/packing-workers/README.md)

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. [Receipts](artifacts/packing-workers/receipts.json)

## Prior work

James Begin described the streaming Parquet and native encoder method. We reused the two-worker change first tested on Muse Glimmer. [Sources, model and dataset versions](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
