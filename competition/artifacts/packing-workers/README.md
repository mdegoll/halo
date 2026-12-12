# Pack streamed text on two workers for Mistral Small 4

Eight pinned CPUs measured 1.084× serial throughput (11.344 → 10.4565 s). The difference fell inside the noise margin. Four local CPUs measured 1.272× serial throughput (3.645 → 2.8655 s). On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 7.659× original Halo throughput (22.571 → 2.947 s). Against serial streaming on that same host, two workers took 3.05 s versus 4.464 s and won 3 of 4 pairs. The direct comparison scored 1.458×.

The control was serial streaming at 2e2edc88dc21b07bcebddb3e062237a3406a1eab. The two-worker checkout was ca4cc287c735ed445eeba7956db8d3553fd2fe0e. Each launch read one local Parquet text column, encoded bounded windows with Gigatoken and used Halo's TRL packer with the same batch boundaries. Both arms enabled HALO_STREAM_PACKED_TEXT. A single writer consumed batches in input order.

| Host | Comparator | Prep in seconds, control → two workers | Observed throughput ratio | Inside noise | Pairs won | Launch in seconds, control → two workers |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 11.344 → 10.4565 | 1.084× | yes | 3/4 | 48.3001 → 46.753 |
| 4 CPUs | serial | 3.645 → 2.8655 | 1.272× | no | 4/4 | 16.942 → 16.0876 |
| RTX host | Halo | 22.571 → 2.947 | 7.659× | no | 4/4 | 37.55 → 18.5 |
| RTX host | serial | 4.464 → 3.05 | 1.458× | no | 3/4 | 20.6 → 19.2 |

Throughput ratios divide median input rows per second, truncated to three decimal places. The reference kit credits 1.000× inside its noise margin. Prep covers tokenizer and input loading, encoding, packing, writing and reopening the result. Launch time includes startup, output hashing and exit. Each comparison used one discarded warm-up per side and four alternating pairs.

| Host | Comparator | Pair | First version | Control prep (s) | Two workers prep (s) | Control launch (s) | Two workers launch (s) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| 8 CPUs | serial | 1 | serial | 11.058 | 11.638 | 47.10 | 46.79 |
| 8 CPUs | serial | 2 | two workers | 11.017 | 10.473 | 48.15 | 46.72 |
| 8 CPUs | serial | 3 | serial | 11.898 | 10.44 | 48.89 | 46.22 |
| 8 CPUs | serial | 4 | two workers | 11.63 | 10.202 | 48.45 | 47.29 |
| 4 CPUs | serial | 1 | serial | 3.631 | 2.861 | 16.91 | 16.07 |
| 4 CPUs | serial | 2 | two workers | 3.659 | 2.868 | 16.91 | 16.06 |
| 4 CPUs | serial | 3 | serial | 3.629 | 2.863 | 16.97 | 16.11 |
| 4 CPUs | serial | 4 | two workers | 3.696 | 2.951 | 17.38 | 16.27 |
| RTX host | Halo | 1 | Halo | 22.496 | 2.928 | 37.50 | 18.60 |
| RTX host | Halo | 2 | two workers | 22.761 | 2.904 | 37.80 | 18.50 |
| RTX host | Halo | 3 | Halo | 22.44 | 3.062 | 37.40 | 18.40 |
| RTX host | Halo | 4 | two workers | 22.646 | 2.966 | 37.60 | 18.50 |
| RTX host | serial | 1 | serial | 4.746 | 2.978 | 20.70 | 19.10 |
| RTX host | serial | 2 | two workers | 4.835 | 2.981 | 21.20 | 19.10 |
| RTX host | serial | 3 | serial | 4.182 | 4.252 | 20.50 | 20.30 |
| RTX host | serial | 4 | two workers | 4.156 | 3.119 | 20.30 | 19.30 |

## CPU screen

The first comparison used eight pinned CPUs on a Hugging Face CPU host in Halo Blackwell 1.3.0. Four local CPUs repeated the same four pairs once because the eight-CPU result fell inside the noise margin. The local checks used the x86-64 Halo Hopper 1.3.0 image on Apple Silicon. A pass required identical training output, a throughput gain beyond Halo’s noise margin and faster median paired prep in both orders. A noisy comparison qualified only if the four-CPU repeat met those same criteria.

All 91,192,682 token IDs and the document lengths of 22,345 packed rows matched on 100,000 FineWeb-Edu documents. Both versions also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled. Every launch matched the original Halo content hash 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6. Verification covered 88 ordered digest blocks, Arrow field types and training metadata. Local tokenizer paths resolve to one revision. Creation times differ. [Held-out results](heldout-audit.json) · [cpu8 launches](cpu8-launches.tar.gz) · [cpu8 verification](cpu8-verification.json) · [cpu4 launches](cpu4-launches.tar.gz) · [cpu4 verification](cpu4-verification.json)

[Six packing tests](packing-tests.log.gz) passed, including forced completion of the second batch first. The [conventions suite](conventions.log.gz) recorded one GPT-OSS routing-gradient failure that also occurred on [serial streaming](serial-gradient.log.gz).

To repeat the CPU screen, run the helper from this evidence checkout. Set serial and two to the two clean checkouts above, tokenizer to the model snapshot in [the manifest](../../submission.yaml), and sample to the official FineWeb-Edu Parquet file with its original sidecar. Use eight workers for the native screen and four for a local repeat.

~~~bash
PYTHONPATH="$PWD" python competition/artifacts/packing-workers/replay.py --row mistral-small-4-data-processing-cpu16 --serial "$serial" --two "$two" --tokenizer "$tokenizer" --sample "$sample" --scratch "$scratch" --workers 8 --output-sha256 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6
~~~

## RTX PRO 6000 host

On 16 host CPUs of one RTX PRO 6000 allocation, the stock comparison measured 7.659× original Halo throughput (22.571 → 2.947 s). Against serial streaming on that same host, two workers took 3.05 s versus 4.464 s and won 3 of 4 pairs. The direct comparison scored 1.458×. The row measures CPU data processing. The stock result includes the warm-up, CPU accounting and every required check. Both one-command reproductions used clean checkouts and fresh Hub caches.

[Original Halo report](official-report.txt) · [Serial streaming report](serial-report.txt) · [RTX launches](rtx-launches.tar.gz) · [Verification](rtx-verification.json)

Run each command from the two-worker checkout with a new scratch root. The data files pre-staged for the paired runs were the stock public input Parquet and its sidecar. Each launch got a distinct copy and empty output directory.

~~~bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 2e2edc88dc21b07bcebddb3e062237a3406a1eab --repeats 4 --root "$(mktemp -d)"
~~~

## Platforms used

Hugging Face Jobs supplied the eight-CPU screen and the RTX PRO 6000 comparison. Local Docker ran the regression and held-out checks and the four-CPU comparison. Hugging Face billed $0.554996 before credits. [Receipts](receipts.json)
