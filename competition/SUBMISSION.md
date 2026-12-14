# When should Inkling withhold a Salesforce regression test?

Team lead: @mdegoll

- Track: `ft-inkling` · Model: [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) · Best-use track: Modal
- Branch of the public fork that holds the final code: [feat/inkling-evidence](https://github.com/mdegoll/halo/tree/feat/inkling-evidence)
- [Writeup and demo](https://huggingface.co/spaces/mdegoll/halo-inkling-evidence) · [Post on X](https://x.com/michaeldegoll/status/2132368457807335738) · [Adapter](https://huggingface.co/mdegoll/halo-inkling-evidence) · [Dataset](https://huggingface.co/datasets/mdegoll/halo-inkling-evidence-data) · [Code and raw results](workflows/sales_cloud/evidence_fit/) · [Scoped sessions](trajectories.tar.gz)

## What changed and why

A regression test can turn a guess into a permanent requirement. We trained an attention LoRA on 128 matched demonstrations. With one matching forecast, Inkling must name the rule and predict both saved Accounts. With two or zero matches, it must give the right reason to stop and leave the records empty.

## Result

Full passes rose from **6/36 to 36/36**. One H200 ran both checkpoints with Halo 1.3.0, temperature 0.6, top-p 0.9 and a 160-token limit. Training used seed 42, 128 updates, batch 2 and maximum length 1024.

| Measure | Base | Adapter |
| --- | ---: | ---: |
| Seed 17, full passes / 12 | 2 | 12 |
| Seed 29, full passes / 12 | 2 | 12 |
| Seed 43, full passes / 12 | 2 | 12 |
| Correct decisions / 36 | 12 | 36 |
| Unfinished responses / 36 | 0 | 0 |
| Malformed public answers / 36 | 0 | 0 |
| Matching profiles / 12 | 9 | 12 |
| Site values / 12 | 6 | 12 |
| Parent values / 12 | 3 | 12 |
| Exact two-record tests / 12 | 3 | 12 |
| Unsupported two-record tests / 24 | 18 | 0 |
| Correct holds / 24 | 3 | 24 |
| Ambiguities / 12 | 0 | 12 |
| Contradictions / 12 | 3 | 12 |

## How to reproduce

From the release root in Halo Hopper 1.3.0 on one H200, allow about 11 minutes with the checkpoint available.

~~~bash
python -B -m competition.workflows.sales_cloud.evidence_fit.reproduce eval
~~~

## What it builds on

[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) and [Halo's single-GPU LoRA recipe](https://github.com/whitecircle/halo/blob/db5cca3f2f529557a50dc9c76d116469dfbbdb32/examples/sft/inkling2/inkling2-mini-1gpu-lora.yaml). [Earlier comparison adapter](https://huggingface.co/mdegoll/halo-inkling-evidence-control).

## Limits

Two synthetic Salesforce workflows, 12 distinct prompts and three identical sets of answers per checkpoint. Four contradictions were constructed. Eleven decisions and seven full patterns have a training analogue. A deterministic matcher passed 12/12 with the same forecasts. The experiment assumes two supplied forecasts and measures neither arbitrary source discovery nor production release safety. [Raw scores](workflows/sales_cloud/evidence_fit/replication/report.json) and [costs](workflows/sales_cloud/evidence_fit/replication/receipt.json) are included.

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
