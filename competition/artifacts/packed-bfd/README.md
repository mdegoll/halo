# Copy tokens when their final position is known

These local CPU tests compare changes to the [two-worker implementation](../packing-workers/README.md) at `909fefd1d6ce0038ca9473764b9e9965b6b234b9`. They use the Nemotron 3.5 Lightning tokenizer and 100,000 FineWeb-Edu documents. The release branch has a separate result against stock Halo. The [later benchmark](../nemotron-sprint/README.md) tested the combined changes on the competition host.

## Packing

The encoder inserted an end token into a temporary buffer for every document. It did this even when TRL would truncate the end of the document. The new packer first truncates lengths including the optional end token. It assigns the longest documents first, keeping source order among ties. A sorted list holds the available capacities. Each capacity has a queue of bins in the order they last reached that capacity. The writer receives one array assembled from slices of the original token buffers and any end tokens that fit.

## First comparison

One warm-up per version preceded six timed blocks. Each block used a different order of all three versions. Every launch started a new Python process with a fresh input copy and empty cache. The reference timer ends after publication and readback. The child duration also covers interpreter startup, imports, digest verification and teardown.

| Version | Median prep | Median child duration | Throughput relative to control | Faster than control |
| --- | ---: | ---: | ---: | ---: |
| Two TRL workers | 2.666 s | 16.433 s | 1.000× | — |
| Deferred EOS and stable packing | 1.8445 s | 15.585 s | 1.445× | 6 of 6 |
| Same packer, direct Arrow buffers and memory mapping | 1.912 s | 15.604 s | 1.394× | 6 of 6 |

Packing alone reduced median prep time by 30.8%. The extra buffer and mapping changes lost time compared with that version. Commit `ae45ec8c045501c34adac3556945838159267e21` uses the packer alone. [Every timed value and order](first.json)

## Separate read-ahead test

A single background reader requested the next batch before packing finished. Four measured pairs alternated order after one warm-up each. Median prep went from 11.6845 seconds to 10.321 seconds. Read-ahead won 4 pairs. The gap exceeded the reference noise band on this local run. The same packer ran much slower in this second session. Other local checks ran on separate pinned CPU sets during part of this test. Compare only within pairs. The subsequent experiment combines both changes and closes pending workers before the source file closes. [Every timed value and order](read-ahead.json)

## Output and limits

We checked all 31 launches across both comparisons, including warm-ups. Each launch matched the stock output for ordered token IDs, sequence lengths, 22,345 packed rows, 91,192,683 tokens, tokenizer and all 88 digest blocks. Each comparison checked Arrow types and training metadata across arms, excluding the creation timestamp. A separate check processed the full FineWeb input with all six tokenizers. Each matched its own stock recording. Three additional cases per tokenizer covered WikiText and edge cases with and without end tokens. [Output checks](outputs.json) · [Raw recordings and logs](local-cpu.tar.gz)

These timings use the Halo Hopper 1.3.0 image for emulated x86-64 Linux on an Apple silicon Mac. Docker pinned four CPUs and limited memory to 5 GB. Model and sample downloads occurred before the runs. The host differs from the competition host. The experiment covers the opt-in local text stream with truncating best-fit decreasing packing. It does not measure model training.

## Repeat the local comparison

Use the two-worker release for `control` and this branch for `changed`. Use the [model snapshot](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) for `tokenizer`. Supply the official sample and its sidecar from the reference kit under `sample`. Set `scratch` to a fresh directory outside both checkouts. Inside the image on four pinned CPUs, the existing helper below compares the two implementations in four alternating pairs. Its option names refer to the roles in the earlier experiment. To replay all orders, use [the complete pilot](pilot/README.md).

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row nemotron-3.5-lightning-data-processing-cpu16 --serial "$control" --two "$changed" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 4 --output-sha256 5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486
~~~

The original records and local [checksums](SHA256SUMS) include both slower and faster alternatives. The [submission description](../../SUBMISSION.md) credits the published work that informed these experiments.
