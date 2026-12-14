# Reproducing Inkling 2 Small data preparation

The release branch is [`feat/opt-inkling`](https://github.com/mdegoll/halo/tree/feat/opt-inkling/competition) in `mdegoll/halo`. Its [manifest](../submission.yaml) names the judged workload. The [article](../writeup/index.html) explains the result. The older files in `artifacts` describe earlier experiments at their own commits, including the previous mask candidate.

## Full FineWeb comparison

Use a full clone with Git history, 16 available CPU cores and a fresh scratch directory in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The public [tokenizer](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c) and [FineWeb-Edu shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) need no sign-in. Run from the checkout root inside the image. Keep the [reference row](../../scripts/benchmarks/reference/rows.yaml) and [config](../../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml) unchanged.

~~~bash
export HF_HOME="$(mktemp -d)" REF_ROOT="$(mktemp -d)"
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py run inkling2-small-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
~~~

For the comparison with serial packing, use `--base 3d1185fbfd1e09cfb42a536aaedfcdf5119e8c5f` and a new root. To check a single launch, use the command in [the submission](../SUBMISSION.md) at both the original Halo revision and this branch. Each side needs fresh scratch space. The measured source is `dbb39c3678a1b9eee306a732d396038754e35b1c`. Only documentation and reproduction materials changed after that measurement.

The two clean launches agreed on the packed batch digest `2876d98e55328484cd9777fbfa6d312017c6d5415e7bc39a44509c4afdd28d01`. The ordered content digest was `c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed`. The [audit](../artifacts/packing-workers/rtx-verification.json) covers all 22 launches. It compares the ordered token IDs, lengths, Arrow field types and training metadata. Creation time and the local path to the same tokenizer snapshot can differ.

[All timing pairs](../artifacts/packing-workers/README.md) · [Raw archive](../artifacts/packing-workers/rtx-launches.tar.gz) · [Original result](../artifacts/packing-workers/official-result.json) · [Control result](../artifacts/packing-workers/serial-result.json) · [Checksums](../artifacts/packing-workers/SHA256SUMS)

## Three more inputs

Run this in the release checkout. The script uses the row's tokenizer snapshot, the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) and 2,307 generated records with end-of-sequence insertion on and off. It checks the source bytes, Arrow fields, every packed token and each document boundary against the archived digests.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python competition/reproduction/check_output.py
~~~

To run on the original Halo checkout, keep a copy of this release at `$release`, start from the base checkout root and run the following command. Set `--tokenizer-dir` to the pinned snapshot for an offline run with WikiText already cached.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=0 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python "$release/competition/reproduction/check_output.py"
~~~

[Generated input code](check_output.py) · [Stored comparisons](../artifacts/packing-workers/heldout-audit.json) · [Release tests](checks.json)

## Limits and licenses

One local Parquet train split with packed raw text. The opt-in path uses Gigatoken 0.9.0 behind tokenizer_backend: hf. Startup probes cover only a sample. We checked ordered tokens and lengths on the measured inputs. No training step or GPU kernel was timed. As the [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) directs, the CPU row leaves `run.hardware` empty. The host had one NVIDIA RTX PRO 6000 Blackwell GPU.

The changes to Halo use the [Halo license](../../LICENSE). The separate writeup and supporting reproduction materials use [Apache 2.0](../writeup/LICENSE). The tokenizer files and datasets remain with their publishers under their original terms.
