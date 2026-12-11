# Two packing workers for Muse Glimmer

Team lead: @mdegoll

Private `opt-meta` experiment on `meta-models/Muse-Glimmer-30B`. The mask on `feat/opt-meta` remains the candidate.

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, serial packing took a median 5.349 s to prepare 100,000 FineWeb-Edu records. Two packing workers took 4.403 s. The throughput ratio was 1.21×. Whole-process medians were 23.36 and 22.59 s.

Two workers won 4 of four pairs. The throughput difference was outside the reference noise margin. All ten bakes agreed on 88,599,483 tokens and every document boundary. The mask, the serial stream and the two-worker stream also matched on WikiText-2 and both EOS boundary fixtures.

Two worker threads run Halo’s packer on independent document batches. The writer takes completed batches in source order. At most two batches wait for the writer. [Complete local measurements and replay](artifacts/pack-workers/README.md)

## Platforms used

Local Docker ran the public Halo image on four CPUs.

## Prior work

The streaming method credits James Begin’s published Parquet/Gigatoken approach. The mask credits tinygrad. The manifest pins the upstream releases and experiment sources. [Pinned sources](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
