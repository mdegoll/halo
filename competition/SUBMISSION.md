# Streaming packed text for Mistral Small 4

Team lead: @mdegoll

Private `opt-mistral` experiment on `mistralai/Mistral-Small-4-119B-2603`. The mask on `feat/opt-mistral` remains the candidate. No public branch has been selected.

The stock reference kit measured 5.26× the original Halo preparation throughput on 16 host CPUs. The same RTX PRO 6000 host measured 4.15× the mask's throughput in a separate comparison. The CPU-only screen measured 17.86× against the mask. Each comparison alternated four timed pairs after one warm-up per side.

All 91,192,682 token IDs and the document boundaries of all 22,345 packed rows matched on 100,000 FineWeb-Edu records. We also checked the round trip through the judges' one-command reproduction on separate clean checkouts.

The stream checks Gigatoken against the model tokenizer at startup, reads batches from Parquet and sends retained documents to Halo’s packer in order. The mask omits temporary per-token attention masks and still builds an intermediate tokenized dataset. This path handles one local Parquet train split. All three held-out comparisons matched. [All timings and checks](artifacts/stream-transfer/README.md)

## Reproduce

Run the following command from clean checkouts of `db5cca3f2f52` and `c86e866973e0` in the public Halo Blackwell 1.3.0 image.

```bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

## Prior work

[James Begin](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) published the Parquet and native encoder approach. The mask drew on tinygrad. The fixed experiments follow Karpathy's autoresearch. [Sources and revisions](submission.yaml)

## Platforms used

Hugging Face Jobs hosted the comparisons. GPU kernels and training steps were outside the measurement. [Host and cost](artifacts/stream-transfer/jobs.json)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
