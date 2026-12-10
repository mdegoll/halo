# Packed raw-text preparation for Inkling 2

Team lead: @mdegoll

Halo prepared 100,000 FineWeb-Edu documents for Inkling 2 at 5,436.6 rows per second, up from 3,926.0 (+38.47%). All eight reference launches produced the same 23,469 packed rows, 95,781,865 token IDs and document boundaries. The public fork branch for this White Circle Halo Competition entry is `feat/opt-inkling` in the `opt-inkling` data-processing track. [Benchmark report](artifacts/inkling-packed-text/report.txt)

## Method

Halo encodes raw documents without padding, so their attention masks contain only ones. The packer needs only the token IDs. On the base, the separate filter stage took a median 4.829 seconds and rejected zero FineWeb-Edu documents. The dataset map now receives batches. It still tokenizes each document separately, omits the masks and sends only retained IDs to the existing packer. [Tokenization code](../halo/data/preprocessed/tokenization.py) · [Packed-data regression tests](../tests/cpu/data/test_full_sequence_bake.py)

## Measurement

The stock `inkling2-small-data-processing-cpu16` row used the released Inkling tokenizer and 16 pinned CPUs. After one discarded warm-up each, the revisions ran three interleaved cold repeats apiece. Median preparation time fell from 25.471 to 18.394 seconds (27.78%). Median time from launch to exit fell from 40.7 to 33.8 seconds. Across the process tree, median CPU time during preparation fell from 296.397 to 202.129 CPU-seconds (31.8%). [All timed runs](artifacts/inkling-packed-text/result.json) · [Launch logs and output digests](artifacts/inkling-packed-text/launches.tar.gz) · [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

We left `run.hardware` empty because the organizers rerun CPU rows on the closest available hardware, usually the CPUs of a default B200 node. [Organizer FAQ](https://whitecircle.notion.site/Discord-FAQ-42bc3dbe979081feb05fee9b655d328c#42bc3dbe9790818a997de49d5503c669)

Across three generated corpora and the WikiText-2 raw test split, both revisions produced identical packed output on a separate CPU worker. Median preparation time fell on all four, though the change was slower in one short-document pair. WikiText contained 1,467 empty rows among 4,358. Both revisions retained 2,891 documents, with median times of 7.841 and 7.430 seconds. [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) · [All held-out measurements](artifacts/inkling-packed-text/heldout/README.md)

## Reproduce

Run this command in `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` from a clean checkout of each revision. We measured base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` and change `972c1d054310ca56e91c6976ac21d061ab8294b2`.

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

We ran the command once per revision with fresh Hugging Face and reference caches. It took 71 seconds on the base and 64 seconds on the change. Both returned the same packed-batch digest. [Base reproduction](artifacts/inkling-packed-text/repro-base.log) · [Changed reproduction](artifacts/inkling-packed-text/repro-head.log)

## Platforms used

One Hugging Face Jobs allocation on an NVIDIA RTX PRO 6000 Blackwell Server Edition host took 484.617 seconds, including setup, comparison and both reproductions. Preparation used the host CPUs. On separate CPU workers, all 13 packed-data tests passed. A GPT-OSS gradient assertion failed in the wider suite and on the base. [Hardware and job log](artifacts/inkling-packed-text/worker.log) · [Test results](artifacts/inkling-packed-text/validation.txt)

## Reuse and scope

The benchmark measures the combined effect of batched mapping, filtering during encoding and mask removal. Training-step time and peak GPU memory remain unmeasured. Tinygrad's scalar expansion for uniform tensors inspired omitting the mask. Halo uses its existing tokenizer, Arrow datasets and TRL packer. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86)

Following Karpathy's autoresearch protocol, we fixed the evaluator and compared the change with a recorded baseline. [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

The Halo changes use the Halo License. The independent measurement driver and this writeup use Apache 2.0. [Halo License](../LICENSE) · [Apache 2.0](../APACHE-2.0.txt)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
