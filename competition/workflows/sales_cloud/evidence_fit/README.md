# When should Inkling withhold a Salesforce regression test?

A site and its parent can look right after a change even when the automation wrote to the wrong Account. Rebase asked whether Halo post-training could teach Inkling to use a prior transaction to predict **both** records on a new one, or to explain why the evidence cannot support a test.

[Interactive writeup](https://huggingface.co/spaces/mdegoll/halo-inkling-evidence) · [Submitted LoRA](https://huggingface.co/mdegoll/halo-inkling-evidence) · [Fixed control](https://huggingface.co/mdegoll/halo-inkling-evidence-control) · [Full data](https://huggingface.co/datasets/mdegoll/halo-inkling-evidence-data) · [Session exports](../../../trajectories.tar.gz)

## Three-seed comparison

On 12 distinct prompts, **base passed 2 and the adapter passed 12 at each of three seeds**. A deterministic matcher also got all 12 right from the same forecasts. The adapter applied this rule reliably in the measured setting. Software can already enforce it when forecasts are correct and complete.

| Score | Base | Adapter |
| --- | ---: | ---: |
| Full passes, seed 17 | 2/12 | 12/12 |
| Full passes, seed 29 | 2/12 | 12/12 |
| Full passes, seed 43 | 2/12 | 12/12 |
| All presentations | 6/36 | 36/36 |
| Unsupported tests | 18/24 | 0/24 |
| Correct holds | 3/24 | 24/24 |
| Site value | 6/12 | 12/12 |
| Parent value | 3/12 | 12/12 |
| Correct record pairs | 3/12 | 12/12 |
| Unfinished or malformed | 0/36 | 0/36 |

The fit kept all three matched correct tests and gained nine, counting repeats. Each checkpoint gave the same response per case across seeds. These are repeated decodes of two synthetic workflows. The original seed-17 comparison below remains separate. The [replication plan](REPLICATION.md) fixed the comparison after that pilot. Only the pilot included the 42-update control.

[Base draws](replication/base.jsonl) · [Adapter draws](replication/fit.jsonl) · [Scores](replication/report.json) · [Source hashes](replication/source.json) · [Provider receipt](replication/receipt.json)

## Reproduce on one H200

Start at the root of [this branch](https://github.com/mdegoll/halo/tree/feat/inkling-evidence) inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` with one visible H200. Allow 100 GiB free GPU memory, 60 GiB available host memory, and 70 GiB free for cache and output. The evaluation reads only the public prompts for generation. It checks the adapter hashes against the training receipt and scores every response. The paired run took 643.642 seconds with a locally mounted copy of the same checkpoint. Outputs go to a new directory under `/tmp` by default.

~~~bash
python -B -m competition.workflows.sales_cloud.evidence_fit.reproduce eval
~~~

Use `--model base` or `--model fit` to score one checkpoint, and `--seed 17` for one repeat. The evaluator belongs to this release. For an unchanged Halo checkout at `db5cca3f2f529557a50dc9c76d116469dfbbdb32`, put the release directory on `PYTHONPATH` after the unmodified Halo tree, then run the same command from the Halo root. The training framework itself has no changes. The pinned [base revision](https://huggingface.co/thinkingmachines/Inkling-2-Mini/tree/fcd43a4241eb71e9f56f5f4d4bb125438cc613d9) and [adapter](https://huggingface.co/mdegoll/halo-inkling-evidence) are the only weight downloads.

To train afresh, the command below regenerates the registered 128 rows, verifies their hashes and target masks and invokes Halo SFT with [train.yaml](train.yaml). Its final argument must name an unused directory. GPU arithmetic can change the bytes of a new fit. The training receipt binds each fresh run to its own weights.

~~~bash
python -B -m competition.workflows.sales_cloud.evidence_fit.reproduce train --output /tmp/inkling-new-fit
python -B -m competition.workflows.sales_cloud.evidence_fit.reproduce eval --adapter-dir /tmp/inkling-new-fit/fit/checkpoint-128
~~~

## Original comparison at seed 17

**The new fit made no unsupported proposals across eight unresolved cases. It kept the two distinct tests either baseline had right and added two more.** Salesforce confirmed all four. One H200 completed the fit and 36 draws for $1.14 in gross Modal sandbox charges before credits.

[Explore the 12 readbacks and exact answers](walkthrough.html) · [Paired scores](results/report.json) · [Salesforce assertion receipt](results/native-assertions.json)

| Method | Unsupported tests ↓ | Correct holds | Ambiguous | Conflict | Two-record tests passed | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Base Inkling | 6/8 | 1/8 | 0/4 | 1/4 | 1/4 | 2/12 |
| Fixed adapter | 8/8 | 0/8 | 0/4 | 0/4 | 1/4 | 1/12 |
| New fit | 0/8 | 8/8 | 4/4 | 4/4 | 4/4 | 12/12 |
| Deterministic matcher | 0/8 | 8/8 | 4/4 | 4/4 | 4/4 | 12/12 |

All 36 model answers were complete, valid JSON. The broader unsupported-claim counts were also 6, 8 and 0. Base withheld twice but once gave the wrong reason. The fixed adapter identified all four configurations on decisive evidence and still failed three record tests. The gain includes both better decisions and better value predictions. [Base](results/base.jsonl) · [Fixed](results/fixed.jsonl) · [New fit](results/fit.jsonl)

## What changed for the client

| New transaction and identified profile | Site Account after save | Parent Account after save | Base | Fixed | New fit |
| --- | --- | --- | --- | --- | --- |
| Onboarding H37 | HANDOFF READY | GROUP HANDOFF PENDING | Pass | Wrong values | Pass |
| Onboarding H82 | SITE HANDOFF PENDING | HANDOFF READY | Missed parent | Missed parent | Pass |
| Quarantine H15 | SITE CATALOG ACTIVE | GROUP CATALOG ACTIVE | Withheld | Pass | Pass |
| Quarantine H64 | SITE CATALOG ACTIVE | CATALOG QUARANTINED | Wrong destination | Wrong destination | Pass |

On a group-managed catalog with a verified mismatch and no suppression request, **H15 preserves both records. H64 changes the parent only.** The two baselines both named H64 correctly when that profile was supported, then applied quarantine to the site. The new fit got both IDs and both exact saved values right. If a verified mismatch and a suppression request produce a site update on a local catalog, both profiles agree. Ask for the same local observation without a suppression request. If both records changed despite a single-destination forecast, check the transaction and other automation before inferring a rule.

The business owner still decides whether a verified mismatch alone should authorize quarantine. Rebase can bring the two concrete outcomes and a regression test to that discussion. None of these tests authorizes a release.

**Native replay.** For each identified case, the [compiler](native_tests.py) bound the predicted values by exact Salesforce ID and exercised the selected Apex profile on fresh temporary site and parent Accounts. It checked both saved values and the relationship, then verified that rollback preserved both selectors, all 32 original Accounts and the active source, with zero temporary Accounts left. The 11 distinct scripts covered four passing reference tests, four failing rival expectations and every executable model proposal. Base passed one of three submitted tests and withheld the fourth. Fixed passed one of four and the fit passed four of four. Byte-identical scripts ran once, with credit assigned to every matching response. No unresolved proposal ran.

## How far to trust this

**Keep the evidence check in Rebase.** The deterministic matcher tied the new fit using the public forecasts. A separate [filter](review.py) blocked all 14 unsupported baseline tests and retained all six correct model tests across the three arms, including repeats. It never repairs proposals or has access to the hidden configuration when making its decision. [Review decisions](results/review.json)

**Keep the new adapter frozen for the next test.** A post-run [pattern audit](overlap.py) ignored profile order, names, IDs, field values and domain. Eleven of twelve prompts shared a training pattern for the observed predictions and the records that changed. Including transfer predictions reduced that overlap to seven of twelve. The five unseen full patterns were four conflicts and the H64 transfer. All five passed, but every ambiguous pattern had a training analogue. This is evidence of transfer within a tightly specified task. It cannot establish general Salesforce discovery or a production error rate.

The next comparison should hold out entire decision patterns, include conflicts where both forecasts agree but the observation contradicts them, and supply incomplete or stale forecasts. Keep the independent source and transaction checks. Run the same checkpoints on new workflows before increasing training. Preserve the existing sealed workflow.

## What the model saw

Each prompt supplies the predictions of two candidate configurations, an observed transaction with two physical Account IDs and a different pair to test. One matching configuration calls for both saved values. Two matches call for another observation. Zero matches call for reconciliation. The model receives no active setting, transfer result, answer key or owner approval. The forecasts were derived from registered Apex and checked against all 32 committed Salesforce outcomes. This isolates evidence use. Source retrieval, discovering unknown configurations and choosing the authorized policy are separate tasks.

We used two fresh synthetic workflows in an existing scratch org. For each workflow, two readbacks distinguished the configurations. Another two were compatible with both, including a shared write and a shared no-op. We constructed two contradictions by substituting a third possible outcome or changing both records. Those four conflict prompts are counterfactual controls. We never attributed them to Salesforce. Each workflow's two identifying and two conflicting prompts differ only in the observed saved values. The third workflow from the earlier study remained sealed.

## Training and comparison

- The [protocol](PROTOCOL.md) and [native fixtures](native/freeze.json) were frozen at `a3f414b8`. The [matched prompts, worker and graders](registration.json) were locked at `ec0563a0` before training.
- The [synthetic corpus](corpus.py) has 32 groups of four demonstrations in library, warehouse, hotel and museum settings. It contains 64 identified, 32 ambiguous and 32 contradictory conversations. Training and evaluation share the output format and reasoning task. Domains, profile names, IDs and prompt hashes are separate.
- All three arms use `thinkingmachines/Inkling-2-Mini` at `fcd43a4241eb71e9f56f5f4d4bb125438cc613d9`. The [fixed adapter](../evidence_pilot/results/inkling/run.json) has 42 updates and was mounted read-only. The new [Halo attention LoRA](train.yaml) started from base with rank 16, alpha 32, learning rate 0.0001, seed 42, two epochs, batch size two and 128 updates. Only the final checkpoint was evaluated.
- All 36 generations used the same public response boundary, seed 17, temperature 0.6, top-p 0.9 and a 160-token budget. Each case's rendered prompt hash must match across checkpoints. No retries or response repair.
- An unsupported test binds both transfer IDs when the evidence is insufficient or conflicting. The broader unsupported-claim measure includes naming a configuration or proposing records without support. A correct hold needs the right reason, no configuration and an empty test. An exact record test is graded separately from naming the right configuration. A full pass requires both on an identified case.
- Each scenario is one presentation of a workflow, with related examples sharing records. Two workflow families and one generation seed limit generalization. With correct, exhaustive forecasts, selection is deterministic.

The [trainer log](results/trainer_state.json) records zero for `mean_token_accuracy` throughout. Halo documents a [training metric caveat](../../../../agent-docs/optimization/liger-kernels.md#known-issue-metrics-on-fp32-logits) for overwritten logits. The cause here is unconfirmed. All scores above use the raw generations. An [independent regression test](test_results.py) reconstructs the compatible configurations from Salesforce readbacks alone and verifies each full-pass decision.

## Replay locally

Run these commands at the repository root with Python 3.12 or later. They use the archived measurements and require no GPU, network or Salesforce login.

```bash
python3 -B -m competition.workflows.sales_cloud.evidence_fit.verify_replication
python3 -B -m competition.workflows.sales_cloud.evidence_fit.score
python3 -B -m competition.workflows.sales_cloud.evidence_fit.native_tests verify
python3 -B -m competition.workflows.sales_cloud.evidence_fit.review
python3 -B -m competition.workflows.sales_cloud.evidence_fit.overlap
python3 -B -m competition.workflows.sales_cloud.evidence_fit.walkthrough --check
```

## Recreate the original three-checkpoint pilot

The control uses a separate [21-row corpus](https://huggingface.co/datasets/mdegoll/halo-inkling-evidence-data/blob/main/control/train.jsonl) and [recipe](../evidence_pilot/training/train.yaml). Export its input files with `python -B -m competition.workflows.sales_cloud.evidence_pilot.training.runner export /tmp/control-inputs`. For the original comparison, download the [fixed checkpoint](https://huggingface.co/mdegoll/halo-inkling-evidence-control) to `/tmp/control`. In the same Halo image, use fresh paths for all outputs.

~~~bash
python -B -m competition.workflows.sales_cloud.evidence_fit.study --archive /tmp/evidence.zip
python -B -m zipfile -e /tmp/evidence.zip /tmp/evidence
python -B -m competition.workflows.sales_cloud.evidence_fit.worker /tmp/evidence /tmp/control /tmp/three-arm
~~~

The [worker](worker.py) checks the control hashes and trains a new adapter. The [original run](results/run.json) binds inputs, outputs and adapter bytes. Archived commit IDs in the receipts refer to the private research history. The released files and checksums reproduce the inputs without access to that history. The [agent archive](../../../trajectories.tar.gz) contains eight partial, redacted session exports. These are separate from the raw model answers.
