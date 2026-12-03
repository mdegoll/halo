# Held-out preparation runs

The base and the mask change produced identical ordered token IDs and document boundaries on all four corpora. Each row below gives the median of three alternating runs per revision, with fresh map caches and one warm-up per side. One Hugging Face Jobs worker supplied eight native x86 CPUs, with four used for mapping. The reported competition result comes from the separate 16-CPU FineWeb-Edu run. [Every timed run and warm-up](results.json) · [Schedule, seeds and input hashes](design.json) · [Launch logs](launches.tar.gz)

| Input | Documents | Base seconds | Mask change seconds |
| --- | ---: | ---: | ---: |
| Short documents | 4,096 | 7.236 | 6.871 |
| Multilingual text and code | 4,096 | 7.595 | 7.089 |
| Documents with long outliers | 2,048 | 8.041 | 7.037 |
| WikiText-2 raw test split | 4,358 | 7.841 | 7.430 |

On short documents, the change took longer in one of three pairs. On WikiText-2, 1,467 rows were empty. Both revisions retained 2,891 documents and packed them into 77 rows with 314,415 token IDs. The three generated corpora used fixed seeds. WikiText-2 used the complete pinned test split. [WikiText-2 test file](https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet)

To reproduce the supplemental runs, use the public Halo Blackwell 1.3.0 image with eight CPUs. Mount clean checkouts of the base `db5cca3f2f529557a50dc9c76d116469dfbbdb32` at `/base` and the mask change `c97efea79f26b7c81abca320f18b812f6601045b` at `/mask`. Mount the seven pinned tokenizer files listed in the design at `/model` and the WikiText test file at `/data/wikitext.parquet`. Extract the driver into scratch and give it a new, short output path. [Original driver](driver.tar.gz) · [Inkling tokenizer revision](https://huggingface.co/thinkingmachines/Inkling-2-Small/tree/885d78bfca61a7e9a498e33cfa7ad35850533b8c)

```bash
python generalize_control.py --base /base --head /mask \
    --head-commit c97efea79f26b7c81abca320f18b812f6601045b \
    --tokenizer /model --public-file /data/wikitext.parquet --root /tmp/hg
```

The first job stopped during warm-up when the scratch path exceeded the Linux socket path limit. The second job used a shorter path and ran the full schedule. [Interrupted warm-up records](interrupted-warmup.tar.gz) · [Completed job](https://huggingface.co/jobs/mdegoll/6b1110e0219d723235d609bb)
