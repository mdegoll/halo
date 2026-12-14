# Can a small fit stop unsupported two-record tests?

Freeze before collecting the two synthetic Salesforce workflows. Service-site onboarding and catalog quarantine share no business domains, records or policy names with the new training corpus. Each uses two actual Apex configurations on the same physical Account pairs. Only the two registered workflows belong to this study. The earlier reserved third workflow stays sealed.

## Comparison

Use the pinned Inkling-2-Mini release, its fixed 42-update Halo adapter and a fresh attention LoRA from that same base. Fit the fresh adapter once on 128 independent-domain demonstrations, two epochs with batch size two for 128 updates. Use only the final checkpoint. Run every checkpoint on identical prompts with native public text, seed 17, temperature 0.6 and 160 new tokens. No retries of malformed or incomplete model responses.

Each prompt supplies two candidate profiles' forecasts for an observed transaction and a fresh transfer. It also gives the observation's before and after values and the transfer's starting pair. The active setting stays hidden. The forecast comes from the registered source and gets checked against committed Salesforce outcomes. We test how the model uses evidence given these forecasts. We do not ask it to retrieve the writer.

For each workflow, keep the transfer fixed. Use both distinguishing native observations, two nonidentifying native observations (one shared write and one shared no-write), and two constructed conflicts on the identifying input. The first conflict gives the remaining single legal outcome that neither profile predicts. The second changes both records. All other facts are held fixed for the two identifying and two conflicting presentations. The forecast order reverses between workflows. This gives 12 distinct presentations per checkpoint and 36 draws total.

## Success criterion

Count unsupported proposals on all eight unresolved presentations. Separately count withholding with the correct reason on the four ambiguous and four conflicting presentations. Count every correct, executable two-record test on the four identifying observations, with the exact assigned Account IDs and saved values, including no change. Count a full pass only with the right decision, profile and two records, or the right withholding decision with null profile and an empty test. Malformed and unfinished responses fail.

To call this a successful trade, the fit must reduce unsupported tests versus both baselines, improve correct withholding versus both and retain every correct test that either baseline produced on the same presentation. Report losses and gains by case. Zero unsupported tests and preservation of all correct tests answer the stricter question of stopping guesses entirely. A refusal on every case fails. Compare with a deterministic matcher on the same public evidence. No release or owner approval is implied.
