# OpenAI gpt-oss-20b on eight CPUs

On one eight-vCPU AMD EPYC 7R13 host, the mask reduced preparation and whole-launch time in three of four pairs. The median paired reduction in preparation time was 35.37%. In the third pair, preparation took 9.723 s longer and the whole launch took over 12.94 s longer. The unmodified arm ranged from 67.425 to 173.486 s for preparation on the same input. Other workloads on the physical host were unknown.

| Stage or pair | Order | Base prep (s) | Mask prep (s) | Base whole launch (s) | Mask whole launch (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| Warm-up | base, mask | 335.468 | 192.556 | 377.328 | 228.725 |
| 1 | base, mask | 164.903 | 112.581 | 199.073 | 154.957 |
| 2 | mask, base | 173.486 | 105.781 | 210.353 | 145.513 |
| 3 | mask, base | 67.425 | 77.148 | 88.053 | 100.993 |
| 4 | base, mask | 78.961 | 45.315 | 98.352 | 63.540 |

The ten output digests matched across 21,652 packed rows and 88,351,955 IDs. The audit also checked every stored document length and physical Arrow field type.

Each launch prepared the same 100,000 public FineWeb-Edu rows with the frozen public tokenizer. Each started with its own dataset cache and output directory. The operating system page cache persisted. The prep clock includes reopening the packed output. The whole-launch clock includes Python startup, imports, the correctness digest and process exit. The official row uses 16 workers on an eligible GPU host. [Prespecified design](../cpu-design.json) · [Measured records](audit.json)

Hugging Face Jobs billed $0.014500 for 29 minutes. The time between job creation and completion gives a separate cost estimate in the original logs. [Itemized charge](billing.json)

Unpack the archive and run `python3 audit.py` to recheck the stored results. The archive includes every completed run, its output hashes, the two measured source commits, the patch from the organizer base commit, and instructions in `reproduction.md` to replay on eight native CPUs. Archive SHA-256 `85ed4fefc92c510fa7457526816a17de19b8ce7000f13809447e71fe33941a70`. [Source, logs and replay](gpt-oss-native-eight-evidence.tar.gz)
