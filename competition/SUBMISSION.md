# Streaming packed text for Inkling 2 Small

Team lead: @mdegoll

Private `opt-inkling` data-processing pilot on `thinkingmachines/Inkling-2-Small`. The mask on `feat/opt-inkling` remains the candidate.

## Method

The mask still writes an intermediate dataset of tokenized documents. The stream reads a single Parquet text column and assigns bounded windows to encoding threads. It drains them in source order, counts only retained documents toward each packing batch and calls Halo's existing TRL packer. The packed rows go straight to the staged Arrow file.

## Prior work

James Begin described streaming Parquet through Gigatoken and writing packed Arrow once. This implementation uses Halo's own packers for all three strategies. The mask started from tinygrad's handling of uniform tensors. The fixed comparison follows Karpathy's autoresearch protocol. [Public study](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) · [Sources and revisions](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
