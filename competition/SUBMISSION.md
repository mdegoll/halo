# GPT-OSS 20B streaming

Team lead: @mdegoll

Private `opt-gpt-oss` experiment on `openai/gpt-oss-20b`. The mask on `feat/opt-gpt-oss` remains the candidate.

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, mask took a median 59.383 s to prepare 100,000 FineWeb-Edu records. Streaming took 4.779 s. The throughput ratio was 12.42×. Whole-process medians were 77.63 and 22.36 s.

Streaming won all four pairs, two in each order. Both versions wrote the same 21,652 packed rows and 88,351,955 token IDs. They also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled.

Streaming reads one Parquet text column, encodes bounded windows with Gigatoken and sends the retained documents to Halo’s packer in order. [Complete local measurements and replay](artifacts/gpt-oss-stream/README.md)

## Platforms used

Local Docker ran the public Halo image on four CPUs.

## Prior work

The streaming method credits James Begin’s published Parquet/Gigatoken approach. The mask credits tinygrad. The manifest pins the upstream releases and experiment sources. [Pinned sources](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
