# Mistral Small 4 packed-text comparison

The stock reference kit measured 5.26× the original Halo preparation throughput on 16 host CPUs. The same RTX PRO 6000 host measured 4.15× the mask's throughput in a separate comparison. The CPU-only screen measured 17.86× against the mask. Each comparison alternated four timed pairs after one warm-up per side.

All 91,192,682 token IDs and the document boundaries of all 22,345 packed rows matched on 100,000 FineWeb-Edu records. We also checked the round trip through the judges' one-command reproduction on separate clean checkouts.

The stream checks Gigatoken against the model tokenizer at startup, reads batches from Parquet and sends retained documents to Halo’s packer in order. The mask omits temporary per-token attention masks and still builds an intermediate tokenized dataset.

| Comparison | Version | Median rows/s | Median prep (s) | Median whole launch (s) |
| --- | --- | ---: | ---: | ---: |
| CPU8 mask | Mask | 567.6 | 176.401 | 208.50 |
| CPU8 mask | Streaming | 10,139.0 | 9.863 | 43.45 |
| RTX official | Original Halo | 4,400.5 | 22.725 | 37.70 |
| RTX official | Streaming | 23,182.4 | 4.317 | 19.75 |
| RTX mask | Mask | 5,870.8 | 17.034 | 31.80 |
| RTX mask | Streaming | 24,396.5 | 4.103 | 19.55 |

Each speedup divides streaming throughput by its comparator’s throughput in the same run. Whole-launch time includes process startup, hashing and exit. The preparation clock covers the bake through writing and reopening the output. The CPU screen used eight pinned workers. The RTX host used the row’s 16 pinned workers.

## All measured pairs

| Comparison | Pair | Order | Comparator prep (s) | Stream prep (s) | Comparator launch (s) | Stream launch (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| CPU8 mask | 1 | mask first | 182.437 | 9.828 | 214.7 | 43.3 |
| CPU8 mask | 2 | stream first | 193.000 | 11.264 | 223.3 | 44.4 |
| CPU8 mask | 3 | mask first | 170.364 | 9.898 | 202.3 | 43.6 |
| CPU8 mask | 4 | stream first | 160.059 | 9.771 | 191.1 | 42.8 |
| RTX official | 1 | Halo first | 22.605 | 4.060 | 37.5 | 19.7 |
| RTX official | 2 | stream first | 22.787 | 4.188 | 37.8 | 20.2 |
| RTX official | 3 | Halo first | 22.690 | 4.482 | 37.7 | 19.8 |
| RTX official | 4 | stream first | 22.760 | 4.447 | 37.7 | 19.7 |
| RTX mask | 1 | mask first | 17.011 | 4.233 | 31.7 | 19.5 |
| RTX mask | 2 | stream first | 17.021 | 3.913 | 31.8 | 19.2 |
| RTX mask | 3 | mask first | 17.802 | 3.974 | 32.8 | 19.6 |
| RTX mask | 4 | stream first | 17.046 | 4.232 | 31.8 | 19.6 |

## Output checks

All three held-out comparisons matched. [Held-out results](heldout.json) cover the full WikiText-2 raw test split and a generated fixture with EOS both enabled and disabled. It includes empty and null rows, tokenizer special tokens, code, multilingual text, and a document longer than the pack length. These local runs check output equality only. All benchmark comparisons use the pinned FineWeb-Edu sample and model tokenizer. They check every token ID and document length, their order, Arrow field types and training metadata. The metadata check ignores the creation timestamp and resolves each local tokenizer path to the same pinned model revision. Arrow container bytes can differ.

## Local tests

The shared Halo source and tests are identical on all four streaming branches. The local suite recorded 858 passes and eight failures. Seven cases attempted to write their dataset cache to a read-only mount. All 24 tests in the two affected files passed with a writable cache. The remaining GPT-OSS gradient-cosine test also failed on the preceding mask. [Full CPU log](cpu-suite.log.gz) · [Cache rerun](cache-rerun.log.gz) · [Mask control](mask-routing.log.gz)

## Reproduce

Use clean checkouts at `c86e866973e0c9b751cfb9ff0c612669db8754e4` and its mask parent `6375a4eb29ffedee9c276fb1f4fd8f770085d71f` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. For the CPU replay, set `mask_checkout` and `stream_checkout` to those directories, `tokenizer_snapshot` to the pinned tokenizer from the manifest, and `sample` to the Parquet file from `compare.py data mistral-small-4-data-processing-cpu16` with its original sidecar. Run the replay helper from the evidence checkout. Each launch creates a fresh input path, dataset cache and output directory.

```bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$(mktemp -d)
scratch=$(mktemp -d)
python competition/artifacts/stream-transfer/cpu_replay.py --row mistral-small-4-data-processing-cpu16 --mask "$mask_checkout" --stream "$stream_checkout" --model "$tokenizer_snapshot" --sample "$sample" --scratch "$scratch/eight-cpu" --workers 8 --output-sha256 89efddbd0d516ae1ad15d18e00bcb2a882e80af2f522a72263dbad0a57e27fc6
```

The official comparison against original Halo uses `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$scratch"` from the streaming checkout. The paired comparisons pre-staged only the kit’s public input Parquet file and sidecar. The one-command `measure` reproductions used separate empty scratch roots and Hub caches. The [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) calls for an empty `run.hardware` on CPU-only rows.

## Platforms and sources

Hugging Face Jobs supplied the hosts in [the receipts](jobs.json). Recorded compute usage, including the first CPU allocation, totals $0.840667 before credits. cpu-xl ended before a full timing comparison (Job timeout).

[James Begin's published work](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described streaming Parquet through Gigatoken and writing packed Arrow output in order. This implementation keeps Halo’s packer and publication checks. Dependencies, model and dataset revisions are in [the manifest](../../submission.yaml).
