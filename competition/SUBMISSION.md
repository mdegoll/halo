# GPT-OSS 20B streaming

Team lead: @mdegoll

Private `opt-gpt-oss` experiment on `openai/gpt-oss-20b`. The mask on `feat/opt-gpt-oss` remains the candidate.

On 16 pinned CPUs of one RTX PRO 6000 host, the stock kit measured 5.70× the preparation throughput of original Halo. Median preparation time went from 24.422 to 4.282 s. Whole launches took 39.15 and 19.50 s. The comparison ran four timed pairs in alternating order after one warm-up per side. Clean checkouts of original Halo and the experiment also produced matching results from the one-command reproduction. [Stock report](artifacts/gpt-oss-stream/rtx-report.txt)

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, mask took a median 59.383 s to prepare 100,000 FineWeb-Edu records. Streaming took 4.779 s. The throughput ratio was 12.42×. Whole-process medians were 77.63 and 22.36 s.

Streaming won all four pairs, two in each order. Both versions wrote the same 21,652 packed rows and 88,351,955 token IDs. They also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled.

Streaming reads one Parquet text column, encodes bounded windows with Gigatoken and sends the retained documents to Halo’s packer in order. [Complete local measurements and replay](artifacts/gpt-oss-stream/README.md)

Across four local pairs, the mask used 1.245–1.599 GB of scratch space at its sampled peak. Streaming used 0.354 GB at its highest sampled peak. These figures include the published training data. [Scratch sizes](artifacts/gpt-oss-stream/scratch-space.json)

## Reproduce

Run this from original Halo and the streaming revision in the public Blackwell 1.3.0 image.

```bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure gpt-oss-20b-data-processing-cpu16
```

## Platforms used

Local Docker supplied four CPUs. Hugging Face Jobs supplied the RTX host for the reference comparison.

## Prior work

The streaming method credits James Begin’s published Parquet/Gigatoken approach. The mask credits tinygrad. The manifest pins the upstream releases and experiment sources. [Pinned sources](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
