# GPT-OSS 20B streaming

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, mask took a median 59.383 s to prepare 100,000 FineWeb-Edu records. Streaming took 4.779 s. The throughput ratio was 12.42×. Whole-process medians were 77.63 and 22.36 s.

Streaming won all four pairs, two in each order. Both versions wrote the same 21,652 packed rows and 88,351,955 token IDs. They also agreed on WikiText-2 and generated boundary cases with EOS enabled and disabled.

Streaming reads one Parquet text column, encodes bounded windows with Gigatoken and sends the retained documents to Halo’s packer in order.

| Pair | First version | Mask prep (s) | Streaming prep (s) | Mask launch (s) | Streaming launch (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | mask | 59.014 | 4.918 | 79.42 | 22.83 |
| 2 | stream | 59.650 | 4.684 | 77.46 | 22.18 |
| 3 | mask | 59.243 | 4.793 | 77.02 | 22.19 |
| 4 | stream | 59.523 | 4.765 | 77.79 | 22.53 |

One warm-up per side preceded these pairs. The full-bake clock includes reading the input and tokenizer, encoding, packing, writing and reopening the published output. Whole-launch time also includes process startup, output hashing and exit. Each launch used its own cold dataset cache and input path. The audit compared every ordered token ID and document length, block digests, Arrow field types and training metadata, apart from creation time. The local Docker host used Apple Silicon with an x86-64 Linux container. The trial used no paid compute.

## Replay

Use the local evidence checkout for the helper. Set `comparison_checkout` to a clean checkout of `e4e8027a9fbdc5c49fe08207906d60f6c3f60c3b` and `experimental_checkout` to `df09bd0d2cd46518a1a7ce29313594eced5d871a`. Set `tokenizer_snapshot` to the pinned public model files, `sample` to the Parquet from the row’s `compare.py data` command with its original sidecar, and `new_scratch` to a fresh output path outside the checkouts. Inside Halo Hopper 1.3.0, run

```bash
python competition/artifacts/gpt-oss-stream/cpu_replay.py --row gpt-oss-20b-data-processing-cpu16 --mask "$comparison_checkout" --stream "$experimental_checkout" --model "$tokenizer_snapshot" --sample "$sample" --workers 4 --output-sha256 9382032f05dafc72ba7ffa6eab679b73056873d8d2ef817dc4007985fd17982f --scratch "$new_scratch"
```

The [raw launches](launches.tar.gz) include both warm-ups, each rendered config, the kit’s recordings and logs, the training schema, and the measured duration of every process. [Independent verification](verification.json) · [All paired timings](pairs.json)

## RTX PRO 6000 host comparison

On 16 pinned CPUs of one RTX PRO 6000 host, the stock kit measured 5.70× the preparation throughput of original Halo. Median preparation time went from 24.422 to 4.282 s. Whole launches took 39.15 and 19.50 s. The comparison ran four timed pairs in alternating order after one warm-up per side. Clean checkouts of original Halo and the experiment also produced matching results from the one-command reproduction.

| Pair | Order | Comparator prep (s) | Change prep (s) | Comparator launch (s) | Change launch (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Halo first | 24.435 | 4.276 | 39.4 | 19.4 |
| 2 | stream first | 24.024 | 4.288 | 38.9 | 19.5 |
| 3 | Halo first | 24.409 | 4.267 | 39.1 | 19.5 |
| 4 | stream first | 24.439 | 4.305 | 39.2 | 19.5 |

Hugging Face billed 9 minutes and $0.412497 before credits. [Job and hardware](rtx-job.json) · [Reference result](rtx-result.json) · [All raw launches](rtx-launches.tar.gz) · [Ordered output audit](rtx-verification.json)

Run the comparison from `df09bd0d2cd46518a1a7ce29313594eced5d871a` in the public Blackwell 1.3.0 image with fresh scratch and Hub cache. Export the environment shown below.

```bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$scratch"
```
