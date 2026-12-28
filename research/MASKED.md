# Masked JEPA screen

Can one online encoder preserve global and spatial semantic utility at lower cost?
Use eight dedicated 40-epoch seed-0 runs in two linked groups. The second
group uses A's immutable curve after the first group finishes. One-epoch
mechanical checks for each mode are separate. Stop after the screen.
Do not use the official test split, replicate, tune against validation or delete weights.

All use the unlooped 12-block D encoder, original training transform, seed-isolated
data order, 512 images per microbatch, two microbatches per update, BF16,
hybrid NorMuon, 1740 updates and validation every 10 epochs. Use GPUs 1 and 2
at 250 W, one job per device. Validation uses the full online encoder and its
online head. Also record A's EMA validation separately. The A head trains
on detached EMA features, B–D on detached full online features, E–H on the
detached average of both masked CLS tokens. Frozen probes remove this
difference in head training. No complementary step encodes an unmasked image.

| ID | Visual targets | Global supervision |
| --- | --- | --- |
| A | Stopped EMA | Partitioned CLS prediction |
| B | Stopped online | Partitioned CLS prediction |
| C | Stopped online | Masked to stopped full CLS |
| D | Centered C | Same as C |
| E | Opposite half, stopped | Symmetric cosine |
| F | Centered E | Symmetric cosine |
| G | Opposite half, differentiable | Symmetric cosine |
| H | Patch-local RMS-normalized signed differences | Symmetric cosine |

A retains the inactive Gram reference. B–H allocate neither EMA nor Gram.
C–H use alignment weight 0.25. All use SIGReg weight 0.0001. At initialization
with unit alignment weight, encoder gradient norms were 0.44 for C and 0.90
for E versus 0.28 for weighted SIGReg. Keep one coefficient across modes.
Use one 2×2-block partition, with no rolling in E–H to preserve whole blocks.
Both directions share parameters, keep original coordinates, and average losses.
Each predicts eight tokens versus 16 for A–D. Center visual tokens before
selecting queries. H has 72 components per RGB patch.

## Decision rules

Require finite optimization and checkpoints, final patch cosine below 0.99,
centered energy above 0.01 and nonzero CLS variance. Fit centered linear ridge
probes on all 45000 training examples with penalty 0.01 times mean feature
variance. Evaluate the fixed 5000 validation images at blocks 8 and 12.
Require final CLS and mean visual accuracy within 2 points of A. Allow a CLS
exception only with at least A's step AUC and 20% lower active time. Require
common-time mean accuracy within 2 points of A, nearest class-centroid visual
accuracy within 3 points, and horizontal-flip correspondence retrieval within
5 points. Compare mirrored patch similarity with the same coordinates from
unrelated images. Require at least 80% of A's matched-minus-unrelated gap.
Use online features for these gates. Record EMA separately. Report empirical
threshold crossings at 90% and 95% of A's peak and common-horizon AUC.
The harness's generic online decision is supplementary. No automatic promotion.

Earlier single-view, long-horizon, token-diversity and patch-rank screens showed
that variance and rank alone can overstate semantic quality. This study makes
no claim about Gram anchoring at other resolutions or about multiseed accuracy.
