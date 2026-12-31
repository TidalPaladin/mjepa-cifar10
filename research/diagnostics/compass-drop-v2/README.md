# Combined depth and label-free alignment

G continues J for 50 epochs. H uses the same G policy for all 400 epochs from random initialization. Compare G against saved A, E and F at 450 total epochs and H against the original 400-epoch J. All use seed 0. The EMA teacher uses all four visits. H omits the inactive Gram snapshot from J. No Gram loss contributes in either run. Online classification uses an isolated head. No classification gradient enters the encoder, predictor or alignment fit.

For each 512-image student microbatch, nine examples stop at each of the first three exits. Among the other 485 examples, independently skip 27 at each middle visit. All 485 run visit four. Retain 5% residual stochastic depth in the core. Whole-iteration skips preserve the original amplitude on retained visits. The expected active recurrent branch fraction before rounding is 90%.

## Readouts

Use frozen EMA features, averaging CLS and mean visual tokens equally. The first 40,000 training images supply fitting features, and the standard disjoint 5,000 validation images supply paired evaluation. The official test set is unused.

- Fixed fits one supervised ridge classifier at four loops and applies it unchanged at all exits.
- Mixed fits one supervised classifier with a balanced assignment of one depth per image across visits one to four.
- Aligned fits a shared 384-dimensional affine residual map on paired features of the same image. Inputs are balanced over visits one to three. Targets are four-visit features. Fit with the fixed ridge coefficient of 0.01 times mean covariance diagonal and save the map before loading classification labels. Apply the fixed classifier to mapped features. Bypass the map on path 1234. The classifier still requires labels for evaluation. Alignment needs no labels, additional backbone training or full-depth inference at early exits.
- Specific fits a separate supervised classifier per natural exit for diagnosis. Mirror retrieval and the unrelated-image margin use the original visual tokens. Alignment operates on pooled features only.

See [quality.csv](quality.csv) for all paths. Digits select normalization slots. Numeric suffixes specify successive fractions of surviving visual queries in thousandths. Only the natural prefixes were represented in fitting. [paired.csv](paired.csv) reports percentage-point differences with 2,000 paired image bootstrap replicates, excluding training-seed uncertainty. Early denotes the mean over one and two loops. [training.csv](training.csv) records online accuracy, active seconds and checkpoint digests. Time to target applies only to J and H since continuation began above target. No new latency measurements.

## Reproduction

Copy the Python files to a writable output directory. From the study checkout, set CIFAR10_ROOT and add the repository root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1 to PYTHONPATH. Use the original split, deployment label cache and token-depth-v1 router. Set CUDA_VISIBLE_DEVICES to an idle 250 W device. Run verify.py for compass-drop-v2 and compass-drop-v2-scratch, then evaluate.py J ARM for each lowercase arm a, e, f, g, j, h. Run report.py after all six. The local outputs under /mnt/data/compass-drop-v2 include the maps, probes and predictions.

## Decision

G passes the continuation screen. Its fixed early mean gains 9.31 points versus A and its full-depth score gains 0.02. E still leads at one loop, F at four. With alignment G gains only 0.74 early points versus aligned A. Prefer alignment on existing weights first.

H gains 13.40 points on the early fixed mean versus J but loses 0.62 at full depth, missing the 0.5-point limit. Full-depth mirror retrieval falls from 80.01% to 69.78%. The first validation at or above 87.685% moves from epoch 140 to 170, a 22.1% active time regression. Keep H as a diagnostic. Do not adopt the skip mixture throughout pretraining on these results.

Alignment on H improves the early mean by 5.19 points versus raw, compared with 4.98 for mixed supervision. On G the corresponding gains are 9.48 and 9.28. Both meet the prespecified half-recovery target. The label-free map has 147,840 coefficients and operates only at readout. Test dense transfer independently.
