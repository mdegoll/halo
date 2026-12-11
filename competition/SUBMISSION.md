# Streaming packed text for Inkling 2 Small

Team lead: @mdegoll

Private `opt-inkling` data-processing comparison on `feat/opt-inkling-stream`. The mask on `feat/opt-inkling` remains the candidate. No public branch has been selected.

## Result

Halo prepared 100,000 FineWeb-Edu documents for `thinkingmachines/Inkling-2-Small` at 22,571.1 rows/s, up from 4,014.1 on the original baseline. Median preparation time fell from 24.946 to 4.4305 seconds. The reference kit alternated the order across four pairs after one warm-up per side. The clock includes writing and reopening the dataset.

On the same host, the mask reached 1.29× its own baseline. Streaming reached 5.62×. Both comparisons and two clean reproductions matched all 95,781,865 token IDs and the document boundaries of all 23,469 packed rows. [Every measurement](artifacts/inkling-reference/README.md)

## Method and limits

The mask change skips temporary attention masks filled with ones for unpadded text. Streaming also removes the intermediate dataset of tokenized documents. At startup it checks Gigatoken against the model tokenizer on a set of probes. It then sends Parquet text buffers to Gigatoken and feeds the token IDs to Halo's packer in source order. Counting retained documents keeps empty rows from shifting later packing batches.

This path handles one local Parquet train split with packed raw text. The [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) asks for a blank `run.hardware` on CPU rows. Preparation used 16 host CPUs. We measured no training steps.

## Reproduce

Run from separate clean checkouts of `db5cca3f2f52` and `ba5b21ec6eea` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, each with fresh scratch and Hub caches.

```bash
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

## Prior work

[James Begin](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described the Parquet stream, parallel Gigatoken encoding and ordered Arrow writes. Our version keeps Halo's packers and publication checks. The mask drew on tinygrad. Karpathy's autoresearch informed the fixed comparisons. [Sources and revisions](submission.yaml)

## Platforms used

Modal supplied one RTX PRO 6000 host for the two comparisons and both reproductions at $1.24469091 before credits. Hugging Face served the pinned tokenizer and data.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
