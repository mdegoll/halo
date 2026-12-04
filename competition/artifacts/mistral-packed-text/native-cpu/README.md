# Mistral preparation on eight native CPU workers

One Hugging Face Jobs CPU Upgrade instance ran the organizer base, the mask and the mask plus native tokenizer batching on the complete 100,000-document FineWeb-Edu sample. The test used eight pinned AMD EPYC CPUs. Each revision ran once to warm up and then once in each of six orders. Every launch started a fresh process and cache. All 21 produced identical ordered token IDs, document lengths and Arrow types across 22,345 packed rows and 91,192,682 IDs. [All six paired comparisons](audit.json) · [Provider receipt](job.json)

| Change | Median paired prep time saved | Median paired whole-launch time saved | Faster pairs (prep / whole) |
| --- | ---: | ---: | ---: |
| Base to mask | 8.654 s | 8.349 s | 5/6 · 5/6 |
| Base to mask plus batching | 14.893 s | 15.556 s | 5/6 · 5/6 |
| Mask to mask plus batching | 3.159 s | 4.174 s | 4/6 · 4/6 |

The mask reduced prep time by a median 13.27% within pairs. Median whole-launch savings were 2.518 seconds with the base first and 9.367 with the mask first. One mask launch took 163.871 seconds, including 127.149 seconds in the tokenizing map. The logs do not identify a cause. Batching took longer than the mask in two paired comparisons, missing the prespecified five-win threshold. We selected the mask for the eligible-hardware test.

The archive includes all timings, input hashes, code to restore the three exact source trees from the organizer base, the audit and all job logs. Its README gives the replay commands. [Source and recordings](replay.tar.gz)
