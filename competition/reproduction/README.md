# Reproducing Gemma 4 26B-A4B data preparation

The release branch is [`feat/opt-gemma`](https://github.com/mdegoll/halo/tree/feat/opt-gemma/competition) in `mdegoll/halo`. Its [manifest](../submission.yaml) names the judged workload. The [article](../writeup/index.html) explains the result. The older files in `artifacts` describe earlier experiments at their own commits, including the previous mask candidate.

## Full FineWeb comparison

Use a full clone with Git history, 16 available CPU cores and a fresh scratch directory in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. The public [tokenizer](https://huggingface.co/google/gemma-4-26B-A4B-it/tree/4d7ae4984b7db7de8f8457170b3f1a419ee76d52) and [FineWeb-Edu shard](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) need no sign-in. Run from the checkout root inside the image. Keep the [reference row](../../scripts/benchmarks/reference/rows.yaml) and [config](../../scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml) unchanged.

~~~bash
export HF_HOME="$(mktemp -d)" REF_ROOT="$(mktemp -d)"
HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=16 OMP_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base db5cca3f2f529557a50dc9c76d116469dfbbdb32 --repeats 4 --root "$(mktemp -d)"
~~~

For the comparison with the mask, use `--base 18e7ed0368ad57f2304fbdb7b49d58802e163f5d` and a new root. To check a single launch, use the command in [the submission](../SUBMISSION.md) at both the original Halo revision and this branch. Each side needs fresh scratch space. The measured source is `8ece901bb8653b840adc85c13636e7afb61c4819`. Only documentation and reproduction materials changed after that measurement.

The two clean launches agreed on the packed batch digest `909344254774501d91573536a06a43a582ce095db1e918a077a9af6fe4166b25`. The ordered content digest was `b0ebb908198d2f6adfd457dad5ddea531130a3932ddb2b9842c0b58758bcd2a1`. The [audit](../artifacts/stream-transfer/rtx-verification.json) covers all 22 launches. It compares the ordered token IDs, lengths, Arrow field types and training metadata. Creation time and the local path to the same tokenizer snapshot can differ.

[All timing pairs](../artifacts/stream-transfer/README.md) · [Raw archive](../artifacts/stream-transfer/rtx-launches.tar.gz) · [Original result](../artifacts/stream-transfer/result.json) · [Control result](../artifacts/stream-transfer/rtx-mask-result.json) · [Checksums](../artifacts/stream-transfer/SHA256SUMS)

The Gemma worker-count trial stayed within noise. [Both CPU screens](worker-screen.json) include every timed pair. The selected revision packs serially.

## Gemma worker comparison

The selected version uses one packing thread. The [two CPU comparisons](../artifacts/packing-workers/README.md) include all pairs, raw launches and the replay command. For the separate experiment, create a second copy from the release and apply the [archived difference](worker.patch.gz) only to that copy. It reconstructs the two-worker implementation and its test. We verified that both files match the experimental source byte for byte.

~~~bash
serial="$PWD"
two="$(mktemp -d)"
git archive HEAD | tar -xf - -C "$two"
gzip -dc competition/reproduction/worker.patch.gz | (cd "$two" && git apply -)
~~~

Use these directories with the [CPU replay helper](../artifacts/packing-workers/replay.py). Neither screen cleared the noise margin. We did not run the two-worker version for Gemma on an RTX host.

## Three more inputs

Run this in the release checkout. The script uses the row's tokenizer snapshot, the [WikiText-2 raw test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) and 2,307 generated records with end-of-sequence insertion on and off. It checks the source bytes, Arrow fields, every packed token and each document boundary against the archived digests.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=1 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python competition/reproduction/check_output.py
~~~

To run on the original Halo checkout, keep a copy of this release at `$release`, start from the base checkout root and run the following command. Set `--tokenizer-dir` to the pinned snapshot for an offline run with WikiText already cached.

~~~bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=0 RAYON_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python "$release/competition/reproduction/check_output.py"
~~~

[Generated input code](check_output.py) · [Stored comparisons](../artifacts/stream-transfer/heldout.json) · [Release tests](checks.json)

## Limits and licenses

One local Parquet train split with packed raw text. The opt-in path uses Gigatoken 0.9.0 behind tokenizer_backend: hf. Startup probes cover only a sample. We checked ordered tokens and lengths on the measured inputs. No training step or GPU kernel was timed. As the [organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669) directs, the CPU row leaves `run.hardware` empty. The host had one NVIDIA RTX PRO 6000 Blackwell GPU.

The changes to Halo use the [Halo license](../../LICENSE). The separate writeup and supporting reproduction materials use [Apache 2.0](../writeup/LICENSE). The tokenizer files and datasets remain with their publishers under their original terms.
