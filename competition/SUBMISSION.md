# Packed raw-text preparation for Inkling 2

Team lead: @mdegoll

We enter only the `opt-inkling` data-processing track. Median preparation time fell from 25.471 to 18.394 seconds (27.78%). Every run produced the same 23,469 packed rows and 95,781,865 token IDs, with identical document boundaries. The designated public fork branch is `feat/opt-inkling`.

## Method

Halo encodes raw documents without padding, so every position in a retained document would have a mask value of one. The packer needs only the IDs. The base spent a median 4.829 seconds scanning 100,000 tokenized FineWeb-Edu documents and rejected zero. The change tests each document as it is encoded, omits the temporary mask and passes retained IDs to the existing packer.

## Measurement

The unmodified `inkling2-small-data-processing-cpu16` row used the released Inkling tokenizer, 16 pinned CPUs and three interleaved runs per commit after warm-up. Median throughput rose from 3,926.0 to 5,436.6 input rows per second. Median time from launch to exit fell from 40.7 to 33.8 seconds. [Reference results](artifacts/inkling-packed-text/result.json) · [FineWeb-Edu sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/tree/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT) · [thinkingmachines/Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

On a separate CPU worker, median preparation time fell on all four held-out corpora. WikiText-2 had 1,467 empty rows among 4,358. Both revisions retained the same 2,891 documents and produced identical packed output in 7.841 and 7.430 seconds. [WikiText-2 test split](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet) · [All held-out measurements](artifacts/inkling-packed-text/heldout/README.md)

From a clean checkout inside the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

With separate empty caches, this command took 71 seconds on the base and 64 seconds on the change. Both returned the same packed-batch digest.

## Platforms used

Hugging Face Jobs ran the comparison and both clean reproductions on one NVIDIA RTX PRO 6000 Blackwell Server Edition for 484.617 seconds. The preparation row uses the host's CPUs. Separate CPU workers ran the regression tests in the same public `blackwell-1.3.0` image. [Hardware and job log](artifacts/inkling-packed-text/worker.log) · [Test results](artifacts/inkling-packed-text/validation.txt)

## Reuse and scope

The timing covers mask removal and filtering together. Training-step time and peak GPU memory remain unmeasured. Tinygrad's scalar expansion for uniform tensors inspired omitting the mask. Halo uses its existing tokenizer, Arrow datasets and TRL packer. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86)

Karpathy's autoresearch informed the experiment design. We fixed the evaluator, tied the hypothesis to a commit and recorded the outcome against a baseline. [autoresearch protocol](https://github.com/karpathy/autoresearch/blob/228791fb499afffb54b46200aca536f79142f117/program.md)

The Halo changes use the Halo License. The independent measurement driver and this writeup use Apache 2.0. [Halo License](../LICENSE) · [Apache 2.0](../APACHE-2.0.txt)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
