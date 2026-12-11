# Two packing workers for Muse Glimmer

Team lead: @mdegoll

Private `opt-meta` experiment on `meta-models/Muse-Glimmer-30B`. The mask on `feat/opt-meta` remains the candidate.

On 16 pinned CPUs of one RTX PRO 6000 host, the stock kit measured 6.01× the preparation throughput of original Halo. Median preparation time went from 25.564 to 4.2495 s. Whole launches took 41.20 and 20.30 s. The comparison ran four timed pairs in alternating order after one warm-up per side. Clean checkouts of original Halo and the experiment also produced matching results from the one-command reproduction. Against serial streaming on the same allocation, the kit credited 1.29× (5.0945 to 3.9375 s). Two workers were faster in all four pairs. [Stock report](artifacts/pack-workers/rtx-report.txt)

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, serial packing took a median 5.349 s to prepare 100,000 FineWeb-Edu records. Two packing workers took 4.403 s. The throughput ratio was 1.21×. Whole-process medians were 23.36 and 22.59 s.

Two workers won all four pairs. The throughput difference was outside the reference noise margin. All ten bakes agreed on 88,599,483 tokens and every document boundary. The mask, the serial stream and the two-worker stream also matched on WikiText-2 and both EOS boundary fixtures.

Two worker threads run Halo’s packer on independent document batches. The writer takes completed batches in source order. At most two batches wait for the writer. [Complete local measurements and replay](artifacts/pack-workers/README.md)

## Reproduce

Run this from original Halo and the streaming revision in the public Blackwell 1.3.0 image.

```bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16
```

## Platforms used

Local Docker supplied four CPUs. Hugging Face Jobs supplied the RTX host for the reference comparison.

## Prior work

The streaming method credits James Begin’s published Parquet/Gigatoken approach. The mask credits tinygrad. The manifest pins the upstream releases and experiment sources. [Pinned sources](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
