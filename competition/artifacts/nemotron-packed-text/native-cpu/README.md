# NVIDIA Nemotron 3.5 Lightning on eight CPUs

On one eight-vCPU AMD EPYC 7R13 host, the mask reduced preparation in all four timed pairs. The median of the four paired percentage reductions was 26.33%. One complete launch took 2.186 s longer on the mask. Timing varied with run order, and the physical host could have had other workloads.

| Stage or pair | Order | Base prep (s) | Mask prep (s) | Base whole launch (s) | Mask whole launch (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Warm-up | base, mask | 136.055 | 100.877 | 163.734 | 128.288 |
| 1 | base, mask | 102.769 | 63.852 | 131.180 | 94.167 |
| 2 | mask, base | 67.461 | 47.072 | 87.443 | 68.717 |
| 3 | mask, base | 59.313 | 57.318 | 78.545 | 80.731 |
| 4 | base, mask | 57.375 | 44.499 | 76.242 | 63.204 |

The ten output digests matched across 22,345 packed rows and 91,192,683 IDs. The audit also checked every stored document length and physical Arrow field type.

Each launch prepared the same 100,000 public FineWeb-Edu rows with the frozen public tokenizer. Each started with its own dataset cache and output directory. The operating system page cache persisted. The prep clock includes reopening the packed output. The whole-launch clock includes Python startup, imports, the correctness digest and process exit. The official row uses 16 workers on an eligible GPU host. [Prespecified design](../cpu-design.json) · [Measured records](audit.json)

Hugging Face Jobs billed $0.008500 for 17 minutes. The time between job creation and completion gives a separate cost estimate in the original logs. [Itemized charge](billing.json)

Unpack the archive and run `python3 audit.py` to recheck the stored results. The archive includes every completed run, its output hashes, the two measured source commits, the patch from the organizer base commit, and instructions in `reproduction.md` to replay on eight native CPUs. Archive SHA-256 `806aeea97f112784a8a5c56d33c7c8a28018277de9b07e278260732f8d3f9350`. [Source, logs and replay](nemotron-native-eight-evidence.tar.gz)
