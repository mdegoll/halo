# Measuring the Nemotron packer and Parquet reader

The [Halo reference row](../../../scripts/benchmarks/reference/rows.yaml) prepared the same 100,000 FineWeb-Edu documents in every launch. The job used Hugging Face Jobs, one RTX PRO 6000 host, 16 pinned CPUs and `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The benchmark runs on the CPU. No model weights, training step or GPU kernel contributed to the measured speedup.

The measured source was `1e5a121f5faef02fe0bddd366527183085c49d28`. The two comparisons ran in one job. Each discarded one warm-up per side, alternated the first side in each timed pair and used a fresh process, private input copy and new output directory for every launch. All times below are seconds. The kit scores the ratio of median row rates. Process time runs from launch to exit and includes work outside the prep timer.

## Original Halo against this branch

The control was `db5cca3f2f529557a50dc9c76d116469dfbbdb32`. The kit reported 11.116× after its noise test. Median prep took 91.0% less time. Median launch to exit took 53.6% less time.

| Pair | First | Control prep | New prep | Control process | New process |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Halo | 23.134 | 2.062 | 37.7 | 17.1 |
| 2 | New | 22.648 | 2.031 | 37.3 | 17.2 |
| 3 | Halo | 22.829 | 2.055 | 37.6 | 17.5 |
| 4 | New | 22.598 | 2.036 | 37.2 | 17.5 |
| Median | | 22.7385 | 2.0455 | 37.45 | 17.35 |

[Kit report](official-report.txt) · [Per-launch values](official-result.json)

## Previous two-worker stream against this branch

The control was `909fefd1d6ce0038ca9473764b9e9965b6b234b9`. Both versions used the same tokenizer and streaming option. This test isolates the combined effect of changing packing and reading one batch ahead. This branch won all four prep pairs. The kit reported 1.310×. The result was outside the noise band.

| Pair | First | Control prep | New prep | Control process | New process |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | Previous | 2.617 | 2.023 | 17.5 | 16.9 |
| 2 | New | 2.631 | 2.01 | 17.6 | 16.8 |
| 3 | Previous | 2.631 | 1.991 | 17.6 | 17.0 |
| 4 | New | 2.628 | 2.002 | 17.6 | 16.9 |
| Median | | 2.6295 | 2.006 | 17.6 | 16.9 |

[Control report](current-report.txt) · [Per-launch values](current-result.json)

## Matching output

The additional [base](repro-base.json) and [branch](repro-sprint.json) launches ran the single command in the [manifest](../../submission.yaml) in 63.737 and 44.623 seconds respectively. Only the paired `run` comparisons used the staged input and checksum. Each `measure` command ran with a fresh scratch directory and an empty Hugging Face cache, including the time to download and prepare the input.

All 22 launches matched the stock recording on the tokenizer, ordered input IDs, sequence lengths, 88 digest blocks, 22,345 packed rows and 91,192,683 tokens. The Arrow field types and training metadata matched after accounting for creation time and the local directory of the same tokenizer snapshot. The ordered content SHA-256 was `5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486`.

[Verification](verification.json) · [All records and logs](launches.tar.gz) · [Billing](billing.json) · [Reproduction](../../reproduction/README.md) · [Checksums](SHA256SUMS)

## Local comparison before the job

Four pinned CPUs in Docker ran one warm-up each and four timed pairs. The previous stream ran first in pairs one and three. The new code ran first in pairs two and four. All ten recordings matched the same stock output. Local CPU load varied across sessions. Compare versions within a session only.

| Version | Prep times, seconds | Median prep | Median process |
| --- | --- | ---: | ---: |
| Previous | 18.018, 15.814, 16.895, 16.494 | 16.6945 | 115.100 |
| New | 11.638, 11.061, 12.087, 10.658 | 11.3495 | 109.008 |

[Comparison data](cpu-pairs.json) · [Local recordings](cpu-launches.tar.gz) · [Local medians](cpu-stats.json) · [Earlier tests of each change](../packed-bfd/README.md)

On the combined code, six tokenizers each matched their own reference on the full FineWeb input, WikiText and two boundary cases. The [reference digests](../packed-bfd/outputs.json) also cover the earlier packer. Only Nemotron ran the new timing comparison on the RTX host. The earlier [two-worker results](../packing-workers/README.md) describe a different commit.
