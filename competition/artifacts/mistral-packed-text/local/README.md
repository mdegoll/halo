# Mistral on one emulated CPU

All 21 launches packed the same 782 sampled FineWeb-Edu documents into 175 rows containing 712,257 token IDs. The ordered IDs, document lengths and Arrow types matched on all three revisions. Each revision ran once to warm up, then once in each of the six possible orders. Every launch used a fresh process and a fresh dataset cache. [Design](../design.json) · [Paired measurements](paired.json)

| Change | Median paired prep time saved | Faster pairs | Median paired whole-launch time saved | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Base to mask | 4.52 s | 4/6 | −2.36 s | 3/6 |
| Base to mask plus batching | 5.44 s | 6/6 | 5.18 s | 4/6 |
| Mask to mask plus batching | 3.62 s | 4/6 | 7.54 s | 4/6 |

The Apple Silicon host ran the x86 Halo image with one CPU pinned. Its one-minute load average fell from 339 near launch to 130 at the end. The incremental prep saving from batching had a median of 0.230 s in the three rounds where the mask ran first and 7.013 s in the three where it ran second. For both candidate revisions, the median whole-launch change versus base switched sign when the order reversed. Reported time savings round down. [All timing records and replay](replay.tar.gz)

All three revisions also agreed on every value and feature type for two untimed controls. The complete WikiText-2 raw test split produced 76 packed rows and 304,367 IDs. A 90-document fixture produced seven packed rows and 25,265 IDs. It included null and empty text, Unicode, embedded EOS, lengths of 4,095, 4,096 and 4,097 tokens with EOS, and strings either side of the tokenizer's character limit. [Held-out results](heldout.json) · [WikiText source](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

The archive includes the driver, source reconstruction, manifest of file hashes, three warm-ups, 18 timed launches and all held-out recordings. Extract it and follow its README to replay the checks.
