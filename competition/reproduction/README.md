# Reproducing Nemotron 3.5 Lightning data preparation

The planned public branch is [`feat/opt-nemotron-astra-sprint`](https://github.com/mdegoll/halo/tree/feat/opt-nemotron-astra-sprint/competition) in `mdegoll/halo`. Its [manifest](../submission.yaml) names the judged workload. The [article](../writeup/index.html) explains the result. The older files in `artifacts` describe earlier experiments at their own commits, including the previous mask candidate.

## Full FineWeb comparison

Use a full clone with Git history, 16 available CPU cores and a fresh scratch directory in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The public [tokenizer](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16/tree/a9904d24bcc1d289a1950fa9d2b978c47cf903b9) and [FineWeb-Edu shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) need no sign-in. Run from the checkout root inside the image. Keep the [reference row](../../scripts/benchmarks/reference/rows.yaml) and [config](../../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml) unchanged.

~~~bash
export HF_HOME="$(mktemp -d)" REF_ROOT="$(mktemp -d)"
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py run nemotron-3.5-lightning-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
~~~

For the direct comparison with the earlier two-worker stream, use `--base 909fefd1d6ce0038ca9473764b9e9965b6b234b9` and a new root. To check one launch, use the command in [the submission](../SUBMISSION.md) at both the original Halo revision and this branch. Each side needs fresh scratch space. Only the paired `run` comparisons used the prepared input Parquet file and checksum. Each `measure` command used a new scratch directory and a fresh Hugging Face cache. Leave both empty for a cold run. The measured source is `1e5a121f5faef02fe0bddd366527183085c49d28`. Changes after the measurement cover documentation, the manifest and benchmark records.

The two clean launches agreed on the packed batch digest `1886f67c7816a4b2c59c0b9a4d8ec9d408d0d742ffee60a6d7a32db85728d055`. The ordered content digest was `5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486`. The [audit](../artifacts/nemotron-sprint/verification.json) covers all 22 launches. It compares the ordered token IDs, lengths, Arrow field types and training metadata. Creation time and the local path to the same tokenizer snapshot can differ.

[All timing pairs](../artifacts/nemotron-sprint/README.md) · [Raw archive](../artifacts/nemotron-sprint/launches.tar.gz) · [Original result](../artifacts/nemotron-sprint/official-result.json) · [Control result](../artifacts/nemotron-sprint/current-result.json) · [Checksums](../artifacts/nemotron-sprint/SHA256SUMS)

## Three more inputs

Run this in the release checkout. The script uses the row's tokenizer snapshot, the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) and 2,307 generated records with end-of-sequence insertion on and off. It checks the source bytes, Arrow fields, every packed token and each document boundary against the archived digests.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python competition/reproduction/check_output.py
~~~

To run on the original Halo checkout, keep a copy of this release at `$release`, start from the base checkout root and run the following command. Set `--tokenizer-dir` to the pinned snapshot for an offline run with WikiText already cached.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=0 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python "$release/competition/reproduction/check_output.py"
~~~

[Generated input code](check_output.py) · [Earlier reference comparisons](../artifacts/packing-workers/heldout-audit.json) · [Earlier tests](checks.json) · [Tests of this version](nemotron-tests.json)

Ruff and all 75 focused CPU tests passed on the combined reader and packer. The first conventions run on the packer passed 757 tests and failed 13. After restoring the offline fixtures, we reran those 13 on the combined code. Twelve passed. The GPT-OSS routing test still failed on `model.layers.0.self_attn.k_proj.bias`. It failed on the same parameter on stock Halo.

## Limits and licenses

One local Parquet train split with packed raw text. The opt-in path uses Gigatoken 0.9.0 behind tokenizer_backend: hf. Startup probes cover only a sample. We checked ordered tokens and lengths on the measured inputs. No training step or GPU kernel was timed. As the [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) directs, the CPU row leaves `run.hardware` empty. The host had one NVIDIA RTX PRO 6000 Blackwell GPU.

The changes to Halo use the [Halo license](../../LICENSE). The separate writeup and supporting reproduction materials use [Apache 2.0](../writeup/LICENSE). The tokenizer files and datasets remain with their publishers under their original terms.
