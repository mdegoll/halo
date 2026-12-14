# Local experiment files

[Extract the pilot and its three diffs](sources.tar.gz) in a scratch directory. The diffs recreate the three temporary variants used for timing. Each applies independently to a clean export of `909fefd1d6ce0038ca9473764b9e9965b6b234b9`. The `pack` version and the code on the experimental branch differ only in formatting for the two edited runtime files. We checked the parsed syntax trees.

Inside the Halo Hopper 1.3.0 image, mount that release at `/workspace` and `/arms/frozen`. Put separate copies at `/arms/pack`, `/arms/buffers` and `/arms/prefetch`, then apply the corresponding diff using `git apply` in each copy. Mount the pinned model snapshot at the path in [settings.json](settings.json). Put the reference kit's `fineweb.parquet` and `fineweb.parquet.sha256` in `/src`. The pilot invokes Halo's original reference scripts through the release's comparison helper. The pilot label `pack` means deferred EOS and stable best-fit packing.

Use a clean `/test` mount with just `settings.json`, fresh `/tmp` and the pilot at `/probe/multi.py`. Run each line in its own offline container from `/workspace` with four CPUs pinned to 0–3 and 5 GB of memory. The comparison helper sets the tokenizer, map workers, thread budget, one copy of the input per arm, cache directories and streaming flag. The release snapshot must contain the pinned kit.

~~~bash
PYTHONPATH=/workspace python /probe/multi.py nemotron-3.5-lightning-data-processing-cpu16 5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486 4 6 frozen pack buffers
PYTHONPATH=/workspace python /probe/multi.py nemotron-3.5-lightning-data-processing-cpu16 5e066c2e6325bb9d74d66313037e484b999a13a1860f718d45a9566c72d66486 4 4 pack prefetch
~~~

Block zero contains warm-ups. Each arm produces its own recording and log. The command exits on any discrepancy in the model tokenizer, document order, packed data, batch digests, training metadata or schema.
