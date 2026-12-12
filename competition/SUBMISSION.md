# Pack streamed text on two workers for Nemotron Lightning

Team lead: @mdegoll

Private `opt-nemotron` experiment on `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`. The mask on `feat/opt-nemotron` remains the candidate.

Two threads pack independent batches of retained documents. The writer takes each result in input order. Only two batches can be in flight. The CPU screen compares the complete FineWeb-Edu bake with serial streaming, reversing the order between pairs. It checks the ordered token IDs, document lengths, schema and training metadata.

## Prior work

James Begin described the streaming Parquet and Gigatoken approach. The manifest pins the model, data, libraries and [prior work](submission.yaml).

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
