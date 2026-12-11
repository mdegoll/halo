# GPT-OSS 20B packed-text preparation

Team lead: @mdegoll

Private experiment in `opt-gpt-oss` for `openai/gpt-oss-20b`. The current candidate is the mask on `feat/opt-gpt-oss`. This branch streams a Parquet text column through the native encoder into Halo’s packer. The CPU comparison alternates four whole FineWeb preparation pairs and checks the token IDs and document lengths of every saved row.

James Begin published the Parquet and native encoder approach. [Sources and revisions](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
