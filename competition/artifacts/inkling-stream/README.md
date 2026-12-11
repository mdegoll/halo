# Inkling packed text pilot

`M` is the mask at `7b57c03dbf4f9ae2f076158a7e5c199a6b733c03`. `S` is the first stream at `f65b20ed36a7b022b23a52a7e6c2db2b706be294` for `cpu-threads`, then the native pool at `0dc476890102a59ae1ffa4b24e06498f02f0e0fc` for `cpu` and `rtx`. The mask remains the candidate. Halo's official comparison against its base commit is separate.

## Every timed pair

| Run | Pair | Order | M prep (s) | S prep (s) | M/S | M launch (s) | S launch (s) |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| cpu-threads | 1 | MS | 18.14 | 5.062 | 3.58 | 31.393084 | 18.246923 |
| cpu-threads | 2 | SM | 18.119 | 5.075 | 3.57 | 31.226172 | 18.064067 |
| cpu-threads | 3 | SM | 18.349 | 5.075 | 3.61 | 31.606477 | 18.210701 |
| cpu-threads | 4 | MS | 18.205 | 5.016 | 3.62 | 31.556173 | 18.190203 |
| cpu | 1 | MS | 17.88 | 3.273 | 5.46 | 29.805623 | 15.435742 |
| cpu | 2 | SM | 16.571 | 3.213 | 5.15 | 27.826164 | 15.082992 |
| cpu | 3 | SM | 16.423 | 3.118 | 5.26 | 27.402893 | 14.625601 |
| cpu | 4 | MS | 16.069 | 3.263 | 4.92 | 27.709943 | 15.447026 |
| rtx | 1 | SM | 16.498 | 3.817 | 4.32 | 31.501339 | 19.292819 |
| rtx | 2 | MS | 16.388 | 3.733 | 4.39 | 31.552418 | 19.443388 |
| rtx | 3 | MS | 16.076 | 3.478 | 4.62 | 31.267894 | 18.399057 |
| rtx | 4 | SM | 16.473 | 3.57 | 4.61 | 31.225298 | 18.890665 |

Each host ran one warm-up per side, followed by four pairs. Each launch used a fresh process, input path, cache and output directory. The reference script timed the full bake through readback. Launch time includes process startup, hashing and exit. It excludes the shared model and sample downloads. The summary divides median mask seconds by median stream seconds. Displayed ratios truncate to two decimal places. Halo's check files compute rates separately from the median of rows per second.

The two CPU versions ran in separate jobs. Each comparison uses the mask measured alongside that version. The second version changes both the text buffers and the thread pool, so these measurements cannot separate their effects. The RTX PRO 6000 host runs the same CPU workload. No training steps were measured.

## Output

The pinned 100,000-row FineWeb-Edu sample produced 23,469 packed rows with 95,781,865 token IDs. Both columns, `input_ids` and `seq_lengths`, use lists of 32-bit integers. Halo checked the row order, lengths and values with 92 block digests and the full SHA-256 `c7415b4f7c9a5ecfc5215eed725aad72e4471a30d70e7b981e797b413b9676ed`. The driver compared the training metadata after removing the creation timestamp. Arrow file layout and cache fingerprints can differ.

The reference config names the HF tokenizer. The opt-in stream uses Gigatoken to encode the same document IDs after checking its output against the loaded HF tokenizer on startup probes. These probes cover a sample. The full comparison establishes equality on the measured inputs.

## Repeat the private pilot

Run from a checkout with the mask and both streaming commits on an x86-64 Linux Docker host with 16 available CPUs and an existing scratch directory outside the checkout. The RTX run needs a single visible RTX PRO 6000 Blackwell. Each command creates its own scratch tree. Both CPU runs finished before the RTX run.

```bash
bash competition/artifacts/inkling-stream/replay.sh cpu-threads /scratch
bash competition/artifacts/inkling-stream/replay.sh cpu /scratch
bash competition/artifacts/inkling-stream/replay.sh rtx /scratch
```

The replay helper mounts both exported commits and the archived driver in Halo Blackwell 1.3.0. Modal used the same driver and image with a private sandbox for each run. The first launch lacked the kit's test imports and exited before measurement. [Revisions, input code hashes and charges](runs.json) · [First CPU run](cpu-threads-summary.json) · [Final CPU run](cpu-summary.json) · [RTX host](rtx-summary.json)

To check the saved results without renting hardware, run from the checkout root in the Halo image with a writable temporary directory.

```bash
pilot=competition/artifacts/inkling-stream
out=$(mktemp -d)
for run in cpu-threads cpu rtx
do
  tar -xzf "$pilot/$run.tar.gz" -C "$out"
done
PYTHONPATH=. python "$pilot/audit.py" "$out/cpu-threads" "$out/cpu" "$out/rtx"
```

[Four additional controls](controls.json) used two local CPU workers in Halo Hopper 1.3.0. Each side used the [original inputs and seeds](../inkling-packed-text/heldout/design.json). The two records match, including every packed digest from the earlier controls. These are correctness tests only. The two records and their logs are in `controls.tar.gz`. For each mounted checkout, run `heldout.py` with the current working directory at that checkout's root and the script mounted at the same absolute location on both sides.

```bash
PYTHONPATH=. HALO_STREAM_PACKED_TEXT=1 TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=2 OMP_NUM_THREADS=1 \
  python /driver/heldout.py /model /data/wikitext.parquet /scratch/check.json
```

## Local tests

Ruff passed on the changed source and tests. All 103 focused tests passed in Halo Hopper 1.3.0. The full conventions suite had 769 passes and one failure. The GPT-OSS routing test required a gradient cosine above 0.9999 for `model.layers.0.self_attn.k_proj.bias`. It failed on the unchanged mask at the same parameter in the local x86-64 container on Mac. [Test logs from both revisions](validation.tar.gz)
