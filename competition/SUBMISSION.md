# Streaming packed text for Inkling 2 Small

Team lead: @mdegoll

Private `opt-inkling` data-processing pilot on `thinkingmachines/Inkling-2-Small`. The mask on `feat/opt-inkling` remains the candidate.

## Full FineWeb-Edu preparation

The mask writes every tokenized document to an intermediate dataset. Streaming sends Parquet text buffers through Gigatoken and feeds the resulting IDs to Halo's packer in source order. It writes each packed batch once. The second version shares the native thread pool across two windows.

| Host and version | Mask (s) | Stream (s) | Prep ratio | Whole launch ratio |
| --- | ---: | ---: | ---: | ---: |
| CPU, first stream | 18.1725 | 5.0685 | 3.58 | 1.72 |
| CPU, native pool | 16.497 | 3.238 | 5.09 | 1.81 |
| RTX PRO 6000 host, native pool | 16.4305 | 3.6515 | 4.49 | 1.64 |

Each row compares medians from four pairs, twice in each order. The native pool reached 5× in three CPU-only pairs. All four RTX pairs fell short of 5×. Both used 16 pinned CPUs. Prep includes writing and reopening the dataset. Whole launches also include startup and hashing. Ratios truncate to two decimals.

Both methods turned 100,000 inputs into the same 23,469 packed rows. All 95,781,865 token IDs and their document boundaries matched in order. Short text, multilingual text and code, long outliers and WikiText also matched. This path accepts one local Parquet train split with packed raw text.

## Platforms used

Modal ran the comparisons for $0.75649971 before credits, including the initial packaging failure. Hugging Face supplied the pinned model and data. [Commands and every pair](artifacts/inkling-stream/README.md) · [Versions](submission.yaml)

## Prior work

James Begin described streaming Parquet through Gigatoken and writing packed Arrow once. This implementation uses Halo's own packers for all three strategies. The mask started from tinygrad's handling of uniform tensors. The fixed comparison follows Karpathy's autoresearch protocol. [Public study](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
