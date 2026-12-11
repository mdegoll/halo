# Two packing workers for Muse Glimmer

On four pinned CPUs in the local x86-64 Halo Hopper 1.3.0 image, serial packing took a median 5.349 s to prepare 100,000 FineWeb-Edu records. Two packing workers took 4.403 s. The throughput ratio was 1.21×. Whole-process medians were 23.36 and 22.59 s.

Two workers won 4 of four pairs. The throughput difference was outside the reference noise margin. All ten bakes agreed on 88,599,483 tokens and every document boundary. The mask, the serial stream and the two-worker stream also matched on WikiText-2 and both EOS boundary fixtures.

Two worker threads run Halo’s packer on independent document batches. The writer takes completed batches in source order. At most two batches wait for the writer.

| Pair | First version | Serial packing prep (s) | Two packing workers prep (s) | Serial packing launch (s) | Two packing workers launch (s) |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | serial | 5.505 | 4.520 | 23.42 | 22.76 |
| 2 | overlap | 5.249 | 4.286 | 23.29 | 22.42 |
| 3 | serial | 5.199 | 4.229 | 22.94 | 21.92 |
| 4 | overlap | 5.450 | 4.673 | 24.00 | 23.08 |

One warm-up per side preceded these pairs. The full-bake clock includes reading the input and tokenizer, encoding, packing, writing and reopening the published output. Whole-launch time also includes process startup, output hashing and exit. Each launch used its own cold dataset cache and input path. The audit compared every ordered token ID and document length, block digests, Arrow field types and training metadata, apart from creation time. The local Docker host used Apple Silicon with an x86-64 Linux container. The trial used no paid compute.

## Replay

Use the local evidence checkout for the helper. Set `comparison_checkout` to a clean checkout of `4428d924377ccc59120f9d7ad9b70a56f3e9c181` and `experimental_checkout` to `f17cefe33e5eeb9c49565c4a893a26c7b7c39da3`. Set `tokenizer_snapshot` to the pinned public model files, `sample` to the Parquet from the row’s `compare.py data` command with its original sidecar, and `new_scratch` to a fresh output path outside the checkouts. Inside Halo Hopper 1.3.0, run

```bash
python competition/artifacts/pack-workers/cpu_replay.py --row muse-glimmer-30b-data-processing-cpu16 --mask "$comparison_checkout" --stream "$experimental_checkout" --model "$tokenizer_snapshot" --sample "$sample" --workers 4 --control-label serial --treatment-label overlap --output-sha256 31a052ca37adf2422b670c8509ae50aa040d0d1109d2050bc57689f2ee1f77f8 --scratch "$new_scratch"
```

The [raw launches](launches.tar.gz) include both warm-ups, each rendered config, the kit’s recordings and logs, the training schema, and the measured duration of every process. [Independent verification](verification.json) · [All paired timings](pairs.json)

All six [packed-Parquet tests](pack-tests.log.gz) passed, including a forced out-of-order completion. The [conventions suite](conventions.log.gz) recorded 769 passes and one GPT-OSS routing-gradient failure. The same gradient test failed on the earlier mask.
