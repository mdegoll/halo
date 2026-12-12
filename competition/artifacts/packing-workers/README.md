# Pack streamed text on two workers for GPT-OSS 20B

Eight pinned CPUs measured 1.069× serial throughput (11.021 → 10.3115 s). The difference fell inside the noise margin. Four local CPUs measured 1.263× serial throughput (3.823 → 3.027 s). On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 7.659× original Halo throughput (24.803 → 3.238 s). Against serial streaming on that same host, two workers took 3.1875 s versus 4.262 s and won 4 of 4 pairs. The direct comparison scored 1.337×.

The control was serial streaming at 1ffc70b5a859c98599602ae7248649766ed7e47f. The two-worker checkout was 232a82c678a71cfc95c3645a7340cbc4a913507f. Each launch read one local Parquet text column, encoded bounded windows with Gigatoken and used Halo's TRL packer with the same batch boundaries. Both arms enabled HALO_STREAM_PACKED_TEXT. A single writer consumed batches in input order.

| Host | Comparator | Prep in seconds, control → two workers | Observed throughput ratio | Inside noise | Pairs won | Launch in seconds, control → two workers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 11.021 → 10.3115 | 1.069× | yes | 4/4 | 43.1388 → 42.8856 |
| 4 CPUs | serial | 3.823 → 3.027 | 1.263× | no | 4/4 | 17.1038 → 16.5067 |
| RTX host | Halo | 24.803 → 3.238 | 7.659× | no | 4/4 | 40.05 → 19.1 |
| RTX host | serial | 4.262 → 3.1875 | 1.337× | no | 4/4 | 19.75 → 18.7 |

Throughput ratios divide median input rows per second, truncated to three decimal places. The reference kit credits 1.000× inside its noise margin. Prep covers tokenizer and input loading, encoding, packing, writing and reopening the result. Launch time includes startup, output hashing and exit. Each comparison used one discarded warm-up per side and four alternating pairs.

| Host | Comparator | Pair | First version | Control prep (s) | Two workers prep (s) | Control launch (s) | Two workers launch (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 1 | serial | 11.361 | 10.577 | 43.89 | 43.73 |
| 8 CPUs | serial | 2 | two workers | 10.944 | 10.042 | 42.39 | 42.04 |
| 8 CPUs | serial | 3 | serial | 11.098 | 11.018 | 44.25 | 44.10 |
| 8 CPUs | serial | 4 | two workers | 10.674 | 10.046 | 42.00 | 42.03 |
| 4 CPUs | serial | 1 | serial | 4.064 | 3.0 | 17.90 | 16.34 |
| 4 CPUs | serial | 2 | two workers | 3.781 | 3.06 | 17.05 | 16.30 |
| 4 CPUs | serial | 3 | serial | 3.806 | 3.054 | 17.11 | 16.73 |
| 4 CPUs | serial | 4 | two workers | 3.84 | 2.978 | 17.10 | 16.67 |
| RTX host | Halo | 1 | Halo | 25.169 | 3.231 | 40.50 | 19.10 |
| RTX host | Halo | 2 | two workers | 24.887 | 3.229 | 40.20 | 19.00 |
| RTX host | Halo | 3 | Halo | 24.719 | 3.253 | 39.90 | 19.10 |
| RTX host | Halo | 4 | two workers | 23.717 | 3.245 | 39.00 | 19.10 |
| RTX host | serial | 1 | serial | 4.223 | 3.188 | 19.70 | 18.70 |
| RTX host | serial | 2 | two workers | 4.252 | 3.172 | 19.80 | 18.60 |
| RTX host | serial | 3 | serial | 4.272 | 3.204 | 19.80 | 18.80 |
| RTX host | serial | 4 | two workers | 4.288 | 3.187 | 19.70 | 18.70 |

## CPU screen

The first comparison used eight pinned CPUs on a Hugging Face CPU host in Halo Blackwell 1.3.0. Four local CPUs repeated the same four pairs once because the eight-CPU result fell inside the noise margin. The local checks used the x86-64 Halo Hopper 1.3.0 image on Apple Silicon. A pass required identical training output, a throughput gain beyond Halo’s noise margin and faster median paired prep in both orders. A noisy comparison qualified only if the four-CPU repeat met those same criteria.

All 88,351,955 token IDs and the document lengths of 21,652 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled. Every launch matched the original Halo content hash 9382032f05dafc72ba7ffa6eab679b73056873d8d2ef817dc4007985fd17982f. Verification covered 85 ordered digest blocks, Arrow field types and training metadata. Local tokenizer paths resolve to one revision. Creation times differ. [Held-out results](heldout-audit.json) · [cpu8 launches](cpu8-launches.tar.gz) · [cpu8 verification](cpu8-verification.json) · [cpu4 launches](cpu4-launches.tar.gz) · [cpu4 verification](cpu4-verification.json)

[Six packing tests](packing-tests.log.gz) passed, including forced completion of the second batch first. The [conventions suite](conventions.log.gz) recorded one GPT-OSS routing-gradient failure that also occurred on [serial streaming](serial-gradient.log.gz).

To repeat the CPU screen, run the helper from this evidence checkout. Set serial and two to the two clean checkouts above, tokenizer to the model snapshot in [the manifest](../../submission.yaml), and sample to the official FineWeb-Edu Parquet file with its original sidecar. Use eight workers for the native screen and four for a local repeat.

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row gpt-oss-20b-data-processing-cpu16 --serial "$serial" --two "$two" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 8 --output-sha256 9382032f05dafc72ba7ffa6eab679b73056873d8d2ef817dc4007985fd17982f
~~~

## RTX PRO 6000 host

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 7.659× original Halo throughput (24.803 → 3.238 s). Against serial streaming on that same host, two workers took 3.1875 s versus 4.262 s and won 4 of 4 pairs. The direct comparison scored 1.337×. The row measures CPU data processing. The stock result includes the warm-up, CPU accounting and every required check. Both one-command reproductions used clean checkouts and fresh Hub caches.

[Original Halo report](official-report.txt) · [Serial streaming report](serial-report.txt) · [RTX launches](rtx-launches.tar.gz) · [Verification](rtx-verification.json)

Run each command from the two-worker checkout with a new scratch root. The data files pre-staged for the paired runs were the stock public input Parquet and its sidecar. Each launch got a distinct copy and empty output directory.

~~~bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base 1ffc70b5a859c98599602ae7248649766ed7e47f --repeats 4 --root "$(mktemp -d)"
~~~

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. Hugging Face billed $0.554496 before credits. [Receipts](receipts.json)
