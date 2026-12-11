# Inkling FineWeb-Edu reference runs

The unchanged reference kit measured `inkling2-small-data-processing-cpu16` on one NVIDIA RTX PRO 6000 Blackwell Server Edition host. The row runs on 16 pinned CPUs. Streaming and the mask each ran against the original Halo baseline in the same private Modal job. Each comparison used its own scratch root, Hub cache and working tree. The kit alternated run order within each comparison. It warmed each side once, then measured four pairs.

## Results

| Comparison | Revision | Rows/s | Prep (s) | Whole launch (s) | Kit gain |
| --- | --- | ---: | ---: | ---: | ---: |
| stream | Halo | 4014.1 | 24.946 | 42.75 | 1× |
| stream | stream | 22571.1 | 4.4305 | 22.6 | 5.62× |
| mask | Halo | 3897.2 | 25.6595 | 44.75 | 1× |
| mask | mask | 5039.5 | 19.8435 | 38.4 | 1.29× |

[Streaming report](report.txt) · [Streaming result](result.json) · [Mask report](mask-report.txt) · [Mask result](mask-result.json)

Each kit gain compares medians of input rows per second against that run's own baseline. Median time and median throughput give slightly different ratios with four repeats. The table uses the rates printed by the kit and truncates gains to two decimals. The reports contain the original numbers. A whole launch includes startup, output hashing and exit. Prep includes tokenizer and input loading, tokenization, packing, writing and readback.

Streaming processed 4.47× as many rows per second as the mask across the two runs. The two changes ran in separate blocks on the same machine. The [earlier direct comparison](../inkling-stream/README.md) alternated streaming and the mask within pairs. That direct test measured a 4.49× ratio of median prep times on an RTX PRO 6000 host.

## Every timed pair

| Change | Pair | Order | Halo prep (s) | Change prep (s) | Halo launch (s) | Change launch (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| stream | 1 | base first | 23.740 | 4.416 | 41.9 | 22.4 |
| stream | 2 | change first | 24.025 | 4.393 | 41.1 | 22.2 |
| stream | 3 | base first | 25.906 | 4.445 | 43.6 | 22.8 |
| stream | 4 | change first | 25.867 | 4.668 | 44.7 | 24.0 |
| mask | 1 | base first | 25.632 | 19.480 | 44.6 | 38.3 |
| mask | 2 | change first | 28.078 | 20.129 | 46.8 | 38.8 |
| mask | 3 | base first | 25.687 | 19.754 | 44.9 | 38.4 |
| mask | 4 | change first | 25.617 | 19.933 | 44.1 | 38.4 |

The [launch archive](launches.tar.gz) includes both warm-ups for each comparison, all timed repeats, the two cold reproductions, and the local test log. [Validation summary](verification.json) · [Host and cost](run.json)

## Output and reproducibility

All 22 launches produced the same 23,469 packed rows and 95,781,865 token IDs. The SHA-256 covers the lengths and values of both `input_ids` and `seq_lengths` in order. All 92 block digests matched across both comparisons and the two reproductions. The check of training metadata ignores creation time and replaces each local tokenizer path with the same pinned model ID. The Arrow containers can differ in chunking and filesystem metadata.

- Ordered content SHA-256 `c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed`
- Batch digests SHA-256 `2876d98e55328484cd9777fbfa6d312017c6d5415e7bc39a44509c4afdd28d01`
- [Baseline reproduction](measure-base.json) took 77.188 seconds from an empty scratch root and Hub cache.
- [Streaming reproduction](measure-stream.json) took 57.851 seconds under the same conditions.

## Run the kit

Use `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with a clean checkout at each revision. The command works with public inputs and no user token. The reference row sets the worker count. The streaming flag applies to the whole command. Both the original and the mask ignore it.

- Original Halo `db5cca3f2f529557a50dc9c76d116469dfbbdb32`
- Streaming `ba5b21ec6eea515b2a80df71cb1bf4465e2e7c63`
- Mask `7b57c03dbf4f9ae2f076158a7e5c199a6b733c03`

In the streaming and mask checkouts, run this sequence separately with fresh scratch and Hub cache directories. Keep the results outside the checkout.

```bash
export HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HOME=$(mktemp -d)
scratch=$(mktemp -d)
row=inkling2-small-data-processing-cpu16
python scripts/benchmarks/reference/compare.py run "$row" --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$scratch"
python scripts/benchmarks/reference/compare.py report "$scratch/results/$row"
```

In the original and streaming checkouts, run [the manifest command](../../submission.yaml) with a different empty scratch root and Hub cache for each. The two final `REFERENCE_RESULT` lines must agree on `batch_digests_sha256`.

## Scope and rules

The [current competition instructions](https://github.com/whitecircle/halo/blob/f46dfdbb0bd1217101ed308fd449485d0602d01e/README.md#measuring-an-optimization) allow an opt-in Halo environment flag on both sides. The kit and row config matched the pinned baseline across 74 files. The checks for input identity, output digests, cold starts and whole-launch savings passed. The row sets no random seed. Both benchmark runs and reproductions fit within one job of 1048.00 seconds. There were no training steps.

The [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) asks for an empty `run.hardware` on CPU-only rows. The manifest records the physical host in `extra.host_hardware`. White Circle may rerun the row on different CPUs and test additional inputs. A preparation-only change has an 85-point ceiling.

The stream uses Gigatoken 0.9.0 and Awkward Array 2.12.0 with the HF tokenizer loaded from the model revision in the manifest. [James Begin's prior work](https://huggingface.co/spaces/JamesBegin/halo-raw-text-bakes/blob/d6e4ebe352791a6130099e5328b86e7c15ae5305/README.md) covers the core Parquet and parallel encoder idea. This branch uses Halo's own packer on batches of retained documents and its existing publication checks. The [competition terms](https://whitecircle.com/halo/competition/terms.md) leave scoring to White Circle's reruns.

Ruff passed on the checkout. The CPU conventions and affected data and tokenizer tests reported `1 failed, 865 passed, 129 warnings, 4153 subtests passed in 794.56s (0:13:14)`. The GPT-OSS routing test failed on the key projection bias. The [untouched baseline control](../inkling-packed-text/validation.txt) and the [mask control](../inkling-stream/validation.tar.gz) show the same failure. The correctness controls on [four additional inputs](../inkling-stream/controls.json) are separate from the reference timings.
