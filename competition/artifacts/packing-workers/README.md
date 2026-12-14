# Pack streamed text on two workers for Gemma 4

Eight pinned CPUs measured 1.012× serial throughput (22.439 → 22.149 s). The difference fell inside the noise margin. Four local CPUs measured 0.996× serial throughput (4.776 → 4.7935 s). The difference fell inside the noise margin. The CPU comparisons fell short of the threshold for an RTX run.

The control was serial streaming at bc644253d4478284682a6c16c3ca6c93dfd6b4ac. The two-worker checkout was b92a0e2534b8d901389bc6bcafee8e8a52811ab7. Each launch read one local Parquet text column, encoded bounded windows with Gigatoken and used Halo's TRL packer with the same batch boundaries. Both arms enabled HALO_STREAM_PACKED_TEXT. A single writer consumed batches in input order.

| Host | Comparator | Prep in seconds, control → two workers | Observed throughput ratio | Inside noise | Pairs won | Launch in seconds, control → two workers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 22.439 → 22.149 | 1.012× | yes | 3/4 | 59.4632 → 58.7292 |
| 4 CPUs | serial | 4.776 → 4.7935 | 0.996× | yes | 1/4 | 18.6183 → 18.6439 |

Throughput ratios divide median input rows per second, truncated to three decimal places. The reference kit credits 1.000× inside its noise margin. Prep covers tokenizer and input loading, encoding, packing, writing and reopening the result. Launch time includes startup, output hashing and exit. Each comparison used one discarded warm-up per side and four alternating pairs.

| Host | Comparator | Pair | First version | Control prep (s) | Two workers prep (s) | Control launch (s) | Two workers launch (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 1 | serial | 22.177 | 23.896 | 59.38 | 60.89 |
| 8 CPUs | serial | 2 | two workers | 21.765 | 21.506 | 58.74 | 58.07 |
| 8 CPUs | serial | 3 | serial | 23.244 | 22.23 | 59.55 | 57.77 |
| 8 CPUs | serial | 4 | two workers | 22.701 | 22.068 | 59.92 | 59.39 |
| 4 CPUs | serial | 1 | serial | 4.766 | 4.745 | 18.61 | 18.60 |
| 4 CPUs | serial | 2 | two workers | 4.81 | 4.824 | 18.63 | 18.79 |
| 4 CPUs | serial | 3 | serial | 4.749 | 4.789 | 18.61 | 18.59 |
| 4 CPUs | serial | 4 | two workers | 4.786 | 4.798 | 18.66 | 18.69 |

## CPU screen

The first comparison used eight pinned CPUs on a Hugging Face CPU host in Halo Blackwell 1.3.0. Four local CPUs repeated the same four pairs once because the eight-CPU result fell inside the noise margin. The local checks used the x86-64 Halo Hopper 1.3.0 image on Apple Silicon. A pass required identical training output, a throughput gain beyond Halo’s noise margin and faster median paired prep in both orders. A noisy comparison qualified only if the four-CPU repeat met those same criteria.

All 90,458,604 token IDs and the document lengths of 22,159 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled. Every launch matched the original Halo content hash b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1. Verification covered 87 ordered digest blocks, Arrow field types and training metadata. Local tokenizer paths resolve to one revision. Creation times differ. [Held-out results](heldout-audit.json) · [cpu8 launches](cpu8-launches.tar.gz) · [cpu8 verification](cpu8-verification.json) · [cpu4 launches](cpu4-launches.tar.gz) · [cpu4 verification](cpu4-verification.json)

[Six packing tests](packing-tests.log.gz) passed, including forced completion of the second batch first. The [conventions suite](conventions.log.gz) recorded one GPT-OSS routing-gradient failure that also occurred on [serial streaming](serial-gradient.log.gz).

To repeat the CPU screen, run the helper from this evidence checkout. Set serial and two to the two clean checkouts above, tokenizer to the model snapshot in [the manifest](../../submission.yaml), and sample to the official FineWeb-Edu Parquet file with its original sidecar. Use eight workers for the native screen and four for a local repeat.

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row gemma4-26b-a4b-data-processing-cpu16 --serial "$serial" --two "$two" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 8 --output-sha256 b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1
~~~

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen. Local Docker ran the regression and held-out checks and the four-CPU comparison. Hugging Face billed $0.006 before credits. [Receipts](receipts.json)
