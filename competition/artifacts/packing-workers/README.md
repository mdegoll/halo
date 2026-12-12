# Pack streamed text on two workers for Nemotron Lightning

Eight pinned CPUs measured 1.028× serial throughput (9.205 → 8.954 s). The difference fell inside the noise margin. Four local CPUs measured 1.349× serial throughput (3.4975 → 2.591 s). On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.417× original Halo throughput (22.7775 → 2.706 s). Against serial streaming on that same host, two workers took 2.7635 s versus 3.94 s and won 4 of 4 pairs. The direct comparison scored 1.425×.

The control was serial streaming at fd4a4fa20bc23dc2bdf8ac4f2335fdfc616b93cd. The two-worker checkout was 2af342899b0f32df77afebc5036f577251fce8b0. Each launch read one local Parquet text column, encoded bounded windows with Gigatoken and used Halo's TRL packer with the same batch boundaries. Both arms enabled HALO_STREAM_PACKED_TEXT. A single writer consumed batches in input order.

| Host | Comparator | Prep in seconds, control → two workers | Observed throughput ratio | Inside noise | Pairs won | Launch in seconds, control → two workers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 9.205 → 8.954 | 1.028× | yes | 3/4 | 41.7813 → 41.7477 |
| 4 CPUs | serial | 3.4975 → 2.591 | 1.349× | no | 4/4 | 17.1408 → 15.8082 |
| RTX host | Halo | 22.7775 → 2.706 | 8.417× | no | 4/4 | 37.5 → 17.95 |
| RTX host | serial | 3.94 → 2.7635 | 1.425× | no | 4/4 | 19.8 → 18.5 |

Throughput ratios divide median input rows per second, truncated to three decimal places. The reference kit credits 1.000× inside its noise margin. Prep covers tokenizer and input loading, encoding, packing, writing and reopening the result. Launch time includes startup, output hashing and exit. Each comparison used one discarded warm-up per side and four alternating pairs.

| Host | Comparator | Pair | First version | Control prep (s) | Two workers prep (s) | Control launch (s) | Two workers launch (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 1 | serial | 10.26 | 9.108 | 42.25 | 42.56 |
| 8 CPUs | serial | 2 | two workers | 9.179 | 8.554 | 41.95 | 40.70 |
| 8 CPUs | serial | 3 | serial | 9.231 | 9.445 | 41.61 | 41.89 |
| 8 CPUs | serial | 4 | two workers | 8.886 | 8.8 | 41.17 | 41.60 |
| 4 CPUs | serial | 1 | serial | 3.498 | 2.537 | 18.02 | 15.97 |
| 4 CPUs | serial | 2 | two workers | 3.626 | 2.596 | 17.62 | 15.90 |
| 4 CPUs | serial | 3 | serial | 3.393 | 2.604 | 16.66 | 15.68 |
| 4 CPUs | serial | 4 | two workers | 3.497 | 2.586 | 16.57 | 15.71 |
| RTX host | Halo | 1 | Halo | 22.869 | 2.671 | 37.50 | 18.00 |
| RTX host | Halo | 2 | two workers | 22.699 | 2.76 | 37.30 | 17.90 |
| RTX host | Halo | 3 | Halo | 22.764 | 2.704 | 37.70 | 17.90 |
| RTX host | Halo | 4 | two workers | 22.791 | 2.708 | 37.50 | 18.00 |
| RTX host | serial | 1 | serial | 4.019 | 2.784 | 20.30 | 18.50 |
| RTX host | serial | 2 | two workers | 3.852 | 2.739 | 19.60 | 18.40 |
| RTX host | serial | 3 | serial | 3.941 | 2.76 | 19.80 | 18.60 |
| RTX host | serial | 4 | two workers | 3.939 | 2.767 | 19.80 | 18.50 |

## CPU screen

The first comparison used eight pinned CPUs on a Hugging Face CPU host in Halo Blackwell 1.3.0. Four local CPUs repeated the same four pairs once because the eight-CPU result fell inside the noise margin. The local checks used the x86-64 Halo Hopper 1.3.0 image on Apple Silicon. A pass required identical training output, a throughput gain beyond Halo’s noise margin and faster median paired prep in both orders. A noisy comparison qualified only if the four-CPU repeat met those same criteria.

All 91,192,683 token IDs and the document lengths of 22,345 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled. Every launch matched the original Halo content hash 5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486. Verification covered 88 ordered digest blocks, Arrow field types and training metadata. Local tokenizer paths resolve to one revision. Creation times differ. [Held-out results](heldout-audit.json) · [cpu8 launches](cpu8-launches.tar.gz) · [cpu8 verification](cpu8-verification.json) · [cpu4 launches](cpu4-launches.tar.gz) · [cpu4 verification](cpu4-verification.json)

[Six packing tests](packing-tests.log.gz) passed, including forced completion of the second batch first. The [conventions suite](conventions.log.gz) recorded one GPT-OSS routing-gradient failure that also occurred on [serial streaming](serial-gradient.log.gz).

To repeat the CPU screen, run the helper from this evidence checkout. Set serial and two to the two clean checkouts above, tokenizer to the model snapshot in [the manifest](../../submission.yaml), and sample to the official FineWeb-Edu Parquet file with its original sidecar. Use eight workers for the native screen and four for a local repeat.

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row nemotron-3.5-lightning-data-processing-cpu16 --serial "$serial" --two "$two" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 8 --output-sha256 5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486
~~~

## RTX PRO 6000 host

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 8.417× original Halo throughput (22.7775 → 2.706 s). Against serial streaming on that same host, two workers took 2.7635 s versus 3.94 s and won 4 of 4 pairs. The direct comparison scored 1.425×. The row measures CPU data processing. The stock result includes the warm-up, CPU accounting and every required check. Both one-command reproductions used clean checkouts and fresh Hub caches.

[Original Halo report](official-report.txt) · [Serial streaming report](serial-report.txt) · [RTX launches](rtx-launches.tar.gz) · [Verification](rtx-verification.json)

Run each command from the two-worker checkout with a new scratch root. The data files pre-staged for the paired runs were the stock public input Parquet and its sidecar. Each launch got a distinct copy and empty output directory.

~~~bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base fd4a4fa20bc23dc2bdf8ac4f2335fdfc616b93cd --repeats 4 --root "$(mktemp -d)"
~~~

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. Hugging Face billed $0.508663 before credits. [Receipts](receipts.json)
