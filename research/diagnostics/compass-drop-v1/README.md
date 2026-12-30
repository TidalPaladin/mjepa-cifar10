# Structured stochastic depth on J

All six runs continued the same 400-epoch J checkpoint for 50 epochs at seed 0. The optimizer retained moments. Peak learning rates were 5% of the original values. The EMA teacher always used four visits. The student retained J's prefix, predictor, independent visit norms, depth-dependent residual gains and ordinary dropout. Only stochastic depth in the two-block core varied.

| Arm | Student core |
|---|---|
| A | Independent 10% drops for each attention and MLP residual |
| B | Joint 10% drop per block, with inverse keep scaling on the block update |
| C | Independent 10% skip per whole visit |
| D | Independent 20% skip on each middle visit, preserve first and last |
| E | Nested prefixes. About 6.67% each at depths 1, 2 and 3, and 80% at depth 4 |
| F | Independent 5% residual drops plus 2/19 skip probability per middle visit |

C through F never amplify retained visits to compensate for skipped visits. F still applies standard per-branch stochastic depth scaling. Row counts are fixed within each microbatch. Expected active recurrent branch work is about 90% in every arm. The final block hook counts incoming rows before residual dropping. It measures only a proxy for B and does not capture F's internal residual drops. Ignore the generic block count for B and C because the hook estimates prefix size from the first sampled visit.

## Interpretation

The common control is A. The scheduler uses E as the reference for its second group. The primary screen uses the mean gain on paths 1 and 12 with a frozen four-visit classifier, subject to at most 0.5 points of loss on 1234. C, D, E and F pass the one-point early gain threshold on point estimates. E yields the largest early gain. F preserves the widest range of paths close to A. E loses 0.92 points at three visits and 0.44 at four. Its paired 95% interval for the four-visit difference extends to −0.80, so the screen does not establish noninferiority.

E raises the one-visit fixed score by 22.44 points. A separate one-visit classifier gains just 0.44 points. Much of the gain appears to be improved compatibility with the full-depth classifier. Mirror correspondence at one visit increases from 67.06% to 75.22% for E. At four visits it falls from 78.79% to 77.21%. These are CIFAR-10 diagnostics only.

## Measurements

- `comparison.csv` gives paired percentage-point differences and 95% intervals from 2,000 validation-image bootstrap replicates. Coverage counts the 17 tested schedules within each tolerance of A at four visits. Intervals omit training-seed uncertainty.
- `quality.csv` gives fixed and exit-specific ridge accuracy, mirror retrieval and the cosine margin over unrelated images. Each digit selects a visit's normalization parameters. Gain follows executed depth for inference. Suffixes 500 and 750 keep half or three quarters of remaining visual queries per subsequent visit using J's frozen router. All global tokens stay active. Keys and values remain dense. Token counts exclude global tokens. The inference code is unchanged across arms. No new latency benchmark was run.
- `training.csv` gives online metrics, active seconds, peak allocated GiB and throughput over epochs 3–50 including validation and checkpoint overhead. All 2,175-step checkpoints restored. Optimizer state was 161,621,632 bytes each.
- `readouts.csv` is exploratory. Fit a single ridge classifier on balanced depths 1 and 4, all depths, depths 3 and 4, or depth 4 only. Use one embedding per training image. Apply that same classifier at every natural exit.

All frozen accuracy measurements use EMA weights, a 50/50 CLS and mean visual embedding, 40,000 training images and 5,000 disjoint validation images. No official test results. Retain local weights and predictions under the managed logs and /mnt/data/compass-drop-v1.

## Reproduction

From the study checkout, copy the Python files to a writable output directory. Set CIFAR10_ROOT and PYTHONPATH to include the checkout, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1. Use the existing deployment label cache and token-depth-v1 router. Select an idle 250 W GPU through CUDA_VISIBLE_DEVICES. Run verify.py for each study ID, then evaluate.py J ARM for lowercase j and a through f, then mixed.py J a b c d e f and report.py. Combine the six per-arm mixed CSVs with one header. The J replication agrees with the earlier four natural-exit fixed scores within 0.02 points.

## Shared readout follow-up

A single all-depth classifier on A gives 82.88%, 91.00%, 92.62% and 93.04% at visits 1–4. F gives 83.76%, 91.26%, 92.60% and 92.90%. E gives 85.74%, 91.48%, 92.32% and 92.28%. Use A with mixed-depth downstream training as the first comparison when the task permits it. Investigate F for general budget flexibility and E for one-visit priority. The mixed readout uses labels during downstream fitting. These results do not establish label-free transfer or dense task quality.
