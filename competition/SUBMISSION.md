# Two packing workers for Muse Glimmer

Team lead: @mdegoll

Private `opt-meta` experiment on `meta-models/Muse-Glimmer-30B`. Two workers pack independent groups of retained documents. Each group uses Halo’s existing TRL packer. The writer consumes groups in source order and the queue holds at most two.

The control is the serial packer on streaming revision `4428d924377ccc59120f9d7ad9b70a56f3e9c181`. The CPU test uses four alternating pairs on the full 100,000-row FineWeb-Edu sample, with the ordered content from the mask as the correctness check. The mask on `feat/opt-meta` remains the candidate. [Pinned sources and credits](submission.yaml)

## Acknowledgment

- @mdegoll read and accepted the competition rules on 2026-12-01.
