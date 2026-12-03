# Packed raw-text preparation for Inkling 2

Team lead: @mdegoll

The `opt-inkling` entry uses `thinkingmachines/Inkling-2-Small` in the `data-processing` category. The intended public fork branch is `feat/opt-inkling`.

## Method

Halo encodes raw documents without padding. During a packed bake, it keeps each nonempty token sequence and passes the IDs to the packer. It can decide which documents to keep before writing an attention mask or reading the tokenized rows a second time. End-of-sequence handling and the packing algorithm are shared with the ordinary preprocessing path.

## Measurement

The eligible-hardware comparison is pending. The `inkling2-small-data-processing-cpu16` reference workload reads `HuggingFaceFW/fineweb-edu`, `sample-10BT`, and checks the token IDs and document lengths of every packed row in order. From the checkout in the public Halo image, run

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-small-data-processing-cpu16
```

## Reuse and scope

Tinygrad's optional scalar expansion for uniform tensors illustrates how a consumer can use a constant without writing a full buffer. Halo applies this idea to the intermediate mask using its existing tokenizer, Arrow datasets and TRL packer. Standalone tokenization and chat preparation retain their output schemas. [tinygrad source](https://github.com/tinygrad/tinygrad/blob/f6f1217593605960d4be2f3dc3227c92c1287b23/tinygrad/mixin/creation.py#L79-L86)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
