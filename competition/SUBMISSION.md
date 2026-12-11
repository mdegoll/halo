# Packed text streaming for Nemotron Lightning

Team lead: @mdegoll

Private `opt-nemotron` experiment for `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. The mask on `feat/opt-nemotron` remains the candidate. The same streaming implementation is under test on all four models. It checks the native encoder against the loaded tokenizer and packs retained documents in source order.

The CPU comparison uses the pinned FineWeb-Edu sample and four pairs in alternating order. An RTX run requires identical packed output and a repeatable full-preparation gain. No public branch or writeup has been selected.

[James Begin's published work](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described Parquet streaming, parallel Gigatoken encoding and ordered writes. This implementation uses Halo's packer and dataset publication checks.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
