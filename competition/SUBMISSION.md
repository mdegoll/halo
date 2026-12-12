# Pack streamed text on two workers for GPT-OSS 20B

Team lead: @mdegoll

Private `opt-gpt-oss` experiment on `openai/gpt-oss-20b`. The mask on `feat/opt-gpt-oss` remains the candidate.

Two threads pack independent batches of retained documents. The writer takes each result in input order. Only two batches can be in flight. The CPU screen compares the complete FineWeb-Edu bake with serial streaming, reversing the order between pairs. It checks the ordered token IDs, document lengths, schema and training metadata.

## Prior work

James Begin described the streaming Parquet and Gigatoken approach. The manifest pins the model, data, libraries and [prior work](submission.yaml).

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
