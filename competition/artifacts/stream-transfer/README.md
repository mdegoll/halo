# Gemma 4 packed-text comparison

The stock reference kit measured 5.37× the original Halo preparation throughput on 16 host CPUs. The same RTX PRO 6000 host measured 4.49× the mask's throughput in a separate comparison. The CPU-only screen measured 6.54× against the mask. Each comparison alternated four timed pairs after one warm-up per side.

All 90,458,604 token IDs and the document boundaries of all 22,159 packed rows matched on 100,000 FineWeb-Edu records. We also checked the round trip through the judges' one-command reproduction on separate clean checkouts.

The stream checks Gigatoken against the model tokenizer at startup, reads batches from Parquet and sends retained documents to Halo’s packer in order. The mask omits temporary per-token attention masks and still builds an intermediate tokenized dataset.

| Comparison | Version | Median rows/s | Median prep (s) | Median whole launch (s) |
| --- | --- | ---: | ---: | ---: |
| CPU8 mask | Mask | 533.9 | 187.322 | 222.10 |
| CPU8 mask | Streaming | 3,494.7 | 29.194 | 64.65 |
| RTX official | Original Halo | 3,393.0 | 29.474 | 45.65 |
| RTX official | Streaming | 18,246.9 | 5.481 | 22.30 |
| RTX mask | Mask | 4,173.9 | 23.959 | 39.95 |
| RTX mask | Streaming | 18,756.6 | 5.332 | 21.70 |

Each speedup divides streaming throughput by its comparator’s throughput in the same run. Whole-launch time includes process startup, hashing and exit. The preparation clock covers the bake through writing and reopening the output. The CPU screen used eight pinned workers. The RTX host used the row’s 16 pinned workers.

## All measured pairs

| Comparison | Pair | Order | Comparator prep (s) | Stream prep (s) | Comparator launch (s) | Stream launch (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| CPU8 mask | 1 | mask first | 184.871 | 21.389 | 220.3 | 55.9 |
| CPU8 mask | 2 | stream first | 198.245 | 33.308 | 236.6 | 68.6 |
| CPU8 mask | 3 | mask first | 167.118 | 25.081 | 201.7 | 60.7 |
| CPU8 mask | 4 | stream first | 189.772 | 36.936 | 223.8 | 72.4 |
| RTX official | 1 | Halo first | 29.231 | 5.455 | 45.4 | 22.3 |
| RTX official | 2 | stream first | 29.718 | 5.506 | 46.1 | 22.3 |
| RTX official | 3 | Halo first | 29.739 | 5.335 | 45.9 | 21.9 |
| RTX official | 4 | stream first | 29.231 | 5.673 | 45.3 | 22.4 |
| RTX mask | 1 | mask first | 23.886 | 5.315 | 39.8 | 21.7 |
| RTX mask | 2 | stream first | 23.948 | 5.289 | 39.9 | 21.6 |
| RTX mask | 3 | mask first | 23.969 | 5.395 | 40.0 | 21.7 |
| RTX mask | 4 | stream first | 24.299 | 5.348 | 40.2 | 21.8 |

## Output checks

All three held-out comparisons matched. [Held-out results](heldout.json) cover the full WikiText-2 raw test split and a generated fixture with EOS both enabled and disabled. It includes empty and null rows, tokenizer special tokens, code, multilingual text, and a document longer than the pack length. These local runs check output equality only. All benchmark comparisons use the pinned FineWeb-Edu sample and model tokenizer. They check every token ID and document length, their order, Arrow field types and training metadata. The metadata check ignores the creation timestamp and resolves each local tokenizer path to the same pinned model revision. Arrow container bytes can differ.

## Local tests

The shared Halo source and tests are identical on all four streaming branches. The local suite recorded 858 passes and eight failures. Seven cases attempted to write their dataset cache to a read-only mount. All 24 tests in the two affected files passed with a writable cache. The remaining GPT-OSS gradient-cosine test also failed on the preceding mask. [Full CPU log](cpu-suite.log.gz) · [Cache rerun](cache-rerun.log.gz) · [Mask control](mask-routing.log.gz)

## Reproduce

Use clean checkouts at `8ece901bb8653b840adc85c13636e7afb61c4819` and its mask parent `18e7ed0368ad57f2304fbdb7b49d58802e163f5d` in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. For the CPU replay, set `mask_checkout` and `stream_checkout` to those directories, `tokenizer_snapshot` to the pinned tokenizer from the manifest, and `sample` to the Parquet file from `compare.py data gemma4-26b-a4b-data-processing-cpu16` with its original sidecar. Run the replay helper from the evidence checkout. Each launch creates a fresh input path, dataset cache and output directory.

```bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$(mktemp -d)
scratch=$(mktemp -d)
python competition/artifacts/stream-transfer/cpu_replay.py --row gemma4-26b-a4b-data-processing-cpu16 --mask "$mask_checkout" --stream "$stream_checkout" --model "$tokenizer_snapshot" --sample "$sample" --scratch "$scratch/eight-cpu" --workers 8 --output-sha256 b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1
```

The official comparison against original Halo uses `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$scratch"` from the streaming checkout. The paired comparisons pre-staged only the kit’s public input Parquet file and sidecar. The one-command `measure` reproductions used separate empty scratch roots and Hub caches. The [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) calls for an empty `run.hardware` on CPU-only rows.

## Platforms and sources

Hugging Face Jobs supplied the hosts in [the receipts](jobs.json). Recorded compute usage, including the first CPU allocation, totals $0.867165 before credits. cpu-xl ended before a full timing comparison (Job timeout).

[James Begin's published work](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) described streaming Parquet through Gigatoken and writing packed Arrow output in order. This implementation keeps Halo’s packer and publication checks. Dependencies, model and dataset revisions are in [the manifest](../../submission.yaml).
