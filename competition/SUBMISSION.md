# Pack streamed text on two workers for Mistral Small 4

Team lead: @mdegoll

Private `opt-mistral` experiment on `mistralai/Mistral-Small-4-119B-2603`. The mask on `feat/opt-mistral` remains the candidate.

Two threads pack independent batches of retained documents. The writer takes each result in input order. Only two batches can be in flight. The CPU screen compares the complete FineWeb-Edu bake with serial streaming, reversing the order between pairs. It checks the ordered token IDs, document lengths, schema and training metadata.

## Prior work

James Begin described the streaming Parquet and Gigatoken approach. The manifest pins the model, data, libraries and [prior work](submission.yaml).

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
