# Pack streamed text on two workers for Inkling 2 Small

Eight pinned CPUs measured 1.027× serial throughput (11.247 → 10.949 s). The difference fell inside the noise margin. Four local CPUs measured 1.229× serial throughput (3.678 → 2.993 s). On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.099× original Halo throughput (25.676 → 3.1695 s). Against serial streaming on that same host, two workers took 3.078 s versus 4.1915 s and won 4 of 4 pairs. The direct comparison scored 1.361×.

The control was serial streaming at 3d1185fbfd1e09cfb42a536aaedfcdf5119e8c5f. The two-worker checkout was dbb39c3678a1b9eee306a732d396038754e35b1c. Each launch read one local Parquet text column, encoded bounded windows with Gigatoken and used Halo's TRL packer with the same batch boundaries. Both arms enabled HALO_STREAM_PACKED_TEXT. A single writer consumed batches in input order.

| Host | Comparator | Prep in seconds, control → two workers | Observed throughput ratio | Inside noise | Pairs won | Launch in seconds, control → two workers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 11.247 → 10.949 | 1.027× | yes | 4/4 | 45.8332 → 44.1965 |
| 4 CPUs | serial | 3.678 → 2.993 | 1.229× | no | 4/4 | 17.0394 → 16.5415 |
| RTX host | Halo | 25.676 → 3.1695 | 8.099× | no | 4/4 | 40.8 → 18.8 |
| RTX host | serial | 4.1915 → 3.078 | 1.361× | no | 4/4 | 19.45 → 18.35 |

Throughput ratios divide median input rows per second, truncated to three decimal places. The reference kit credits 1.000× inside its noise margin. Prep covers tokenizer and input loading, encoding, packing, writing and reopening the result. Launch time includes startup, output hashing and exit. Each comparison used one discarded warm-up per side and four alternating pairs.

| Host | Comparator | Pair | First version | Control prep (s) | Two workers prep (s) | Control launch (s) | Two workers launch (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 1 | serial | 11.858 | 10.984 | 46.16 | 44.74 |
| 8 CPUs | serial | 2 | two workers | 11.104 | 10.914 | 45.56 | 43.65 |
| 8 CPUs | serial | 3 | serial | 11.39 | 11.212 | 46.11 | 45.42 |
| 8 CPUs | serial | 4 | two workers | 11.041 | 10.705 | 44.77 | 43.02 |
| 4 CPUs | serial | 1 | serial | 3.719 | 2.918 | 17.31 | 16.39 |
| 4 CPUs | serial | 2 | two workers | 3.664 | 3.068 | 17.16 | 17.32 |
| 4 CPUs | serial | 3 | serial | 3.597 | 2.891 | 16.89 | 16.13 |
| 4 CPUs | serial | 4 | two workers | 3.692 | 3.316 | 16.92 | 16.70 |
| RTX host | Halo | 1 | Halo | 25.053 | 3.193 | 40.20 | 19.00 |
| RTX host | Halo | 2 | two workers | 25.998 | 3.182 | 41.20 | 18.80 |
| RTX host | Halo | 3 | Halo | 26.516 | 3.129 | 41.80 | 18.80 |
| RTX host | Halo | 4 | two workers | 25.354 | 3.157 | 40.40 | 18.80 |
| RTX host | serial | 1 | serial | 4.176 | 3.073 | 19.40 | 18.30 |
| RTX host | serial | 2 | two workers | 4.28 | 3.114 | 19.50 | 18.40 |
| RTX host | serial | 3 | serial | 4.17 | 3.062 | 19.30 | 18.30 |
| RTX host | serial | 4 | two workers | 4.207 | 3.083 | 19.50 | 18.40 |

## CPU screen

The first comparison used eight pinned CPUs on a Hugging Face CPU host in Halo Blackwell 1.3.0. Four local CPUs repeated the same four pairs once because the eight-CPU result fell inside the noise margin. The local checks used the x86-64 Halo Hopper 1.3.0 image on Apple Silicon. A pass required identical training output, a throughput gain beyond Halo’s noise margin and faster median paired prep in both orders. A noisy comparison qualified only if the four-CPU repeat met those same criteria.

All 95,781,865 token IDs and the document lengths of 23,469 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled. Every launch matched the original Halo content hash c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed. Verification covered 92 ordered digest blocks, Arrow field types and training metadata. Local tokenizer paths resolve to one revision. Creation times differ. [Held-out results](heldout-audit.json) · [cpu8 launches](cpu8-launches.tar.gz) · [cpu8 verification](cpu8-verification.json) · [cpu4 launches](cpu4-launches.tar.gz) · [cpu4 verification](cpu4-verification.json)

[Six packing tests](packing-tests.log.gz) passed, including forced completion of the second batch first. The [conventions suite](conventions.log.gz) recorded one GPT-OSS routing-gradient failure that also occurred on [serial streaming](serial-gradient.log.gz).

To repeat the CPU screen, run the helper from this evidence checkout. Set serial and two to the two clean checkouts above, tokenizer to the model snapshot in [the manifest](../../submission.yaml), and sample to the official FineWeb-Edu Parquet file with its original sidecar. Use eight workers for the native screen and four for a local repeat.

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row inkling2-small-data-processing-cpu16 --serial "$serial" --two "$two" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 8 --output-sha256 c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed
~~~

## RTX PRO 6000 host

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.099× original Halo throughput (25.676 → 3.1695 s). Against serial streaming on that same host, two workers took 3.078 s versus 4.1915 s and won 4 of 4 pairs. The direct comparison scored 1.361×. The row measures CPU data processing. The stock result includes the warm-up, CPU accounting and every required check. Both one-command reproductions used clean checkouts and fresh Hub caches.

[Original Halo report](official-report.txt) · [Serial streaming report](serial-report.txt) · [RTX launches](rtx-launches.tar.gz) · [Verification](rtx-verification.json)

Run each command from the two-worker checkout with a new scratch root. The data files pre-staged for the paired runs were the stock public input Parquet and its sidecar. Each launch got a distinct copy and empty output directory.

~~~bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base 3d1185fbfd1e09cfb42a536aaedfcdf5119e8c5f --repeats 4 --root "$(mktemp -d)"
~~~

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. Hugging Face billed $0.554496 before credits. [Receipts](receipts.json)
