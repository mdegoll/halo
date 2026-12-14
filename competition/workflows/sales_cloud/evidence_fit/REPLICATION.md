# Three-seed replication

The [original comparison](PROTOCOL.md) used one decoding seed. The release check uses the same registered 12 inputs and exact scoring functions with the published Inkling-2-Mini revision and final 128-update adapter. Neither checkpoint is fitted again. Compare both in a single H200 job at seeds 17, 29 and 43, including a replay of the original seed. Do not count the earlier run as an extra repeat.

The primary score is the number of fully correct answers out of all 36 presentations per checkpoint. Report every seed, including malformed or unfinished responses. Separately report all 24 unresolved cases, the 12 two-record tests and any lost tests on the same case and seed. These presentations share prompts across seeds. There are still only two workflow families. The prior fixed comparator remains in the original one-seed study.

The Hub command is `python -B -m competition.workflows.sales_cloud.evidence_fit.reproduce eval`. The private rehearsal uses `--adapter-dir /checkpoint` with exactly the same adapter SHA-256. No secret or Salesforce login is required for the public replay. The model only sees the registered public packets.
