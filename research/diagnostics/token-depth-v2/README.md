# Inference budgets on frozen J

**Use the depth cap for single-image latency. Use token retention to increase throughput for larger batches.** Uniform three-pass inference is the strongest general-purpose option in this screen. For batched classification, four visits at 50% retention warrant validation on a native high-resolution dataset. Dense tasks need separate validation because spatial correspondence decreased.

![Measured latency and frozen probe accuracy](tradeoffs.svg)

## Main comparison

All times are measured milliseconds per batch, in batch order 1 / 32 / 512. The combined accuracy and exact mirror retrieval scores are percentages at 8×8 on CIFAR-10. The larger-grid inputs measure compute only.

| Policy | Combined | Mirror | 14×14 ms | 16×16 ms |
|---|---:|---:|---:|---:|
| Uniform 2 | 91.46 | 76.52 | 1.098 / 11.30 / 176.55 | 1.205 / 15.71 / 241.08 |
| Uniform 3 | 92.88 | 79.90 | 1.351 / 13.99 / 226.37 | 1.489 / 19.57 / 307.82 |
| Uniform 4 | 93.02 | 80.01 | 1.605 / 16.71 / 264.17 | 1.773 / 23.42 / 372.98 |
| 3 at 50% | 92.10 | 67.68 | 1.414 / 12.16 / 183.99 | 1.544 / 16.39 / 249.36 |
| 3 at 75% | 92.82 | 72.99 | 1.456 / 13.46 / 206.62 | 1.593 / 18.10 / 278.86 |
| 4 at 50% | 92.90 | 66.37 | 1.675 / 13.33 / 198.89 | 1.821 / 17.81 / 267.07 |
| 4 at 87.5% | 92.98 | 73.59 | 1.797 / 16.74 / 258.80 | 1.934 / 22.37 / 352.22 |

### A–C. Depth and retention

At 50% retention the combined probe rose from 87.14% to 91.16%, 92.10% and 92.90% as the cap increased from one through four visits. The fourth pass still contributed 0.80 points. Uniform depth gained only 0.14 points from its fourth visit. The three-pass 50% hypothesis missed the four-pass uniform score by 0.92 points. At batch 1, uniform three was faster and scored higher than three at 50% on both larger grids.

At four visits the combined score rose from 91.46% at 25% retention to 92.90% at 50%. It remained 92.90% at 62.5% and 75%, then reached 92.98% at 87.5%. Four at 50% differed from uniform four by −0.12 points (paired 95% interval −0.56 to +0.32). This does not establish equivalence. Its mean visual probe lost 0.92 points. Re-evaluating this policy gave a 0.04-point difference from the previous screen's combined score. Avoid ranking near ties.

On the 14×14 grid the half schedule executes 196/98/49/25 visual updates, averaging 1.878 visits per patch. On 16×16 it executes 256/128/64/32, averaging 1.875. All eight global tokens execute four visits. Shortening depth removes serial launches. Compacting visual rows reduces work within a visit and adds scoring, selection and scatter overhead. This is consistent with the batch-size dependence of the results.

### D. Equal patch budgets

| Distribution | CIFAR-10 counts | Combined % | Mirror % | Localization % | 16×16 batch 32 ms |
|---|---|---:|---:|---:|---:|
| Front-loaded | 64/40/12/4 | 92.76 | 68.98 | 41.30 | 17.82 |
| Geometric | 64/32/16/8 | 92.90 | 66.37 | 40.08 | 17.81 |
| Linear decrease | 64/28/18/10 | 92.68 | 65.01 | 39.82 | 17.65 |
| Persistent | 64/20/18/18 | 92.36 | 61.94 | 40.50 | 17.58 |

Front-loading gave the highest mirror retrieval and localization within this group. Concentrating updates on a persistent subset gave the lowest combined score. Differences in latency were small.

### E. Allocation versus random

Learned routing beat matched random selection on 20 of 21 combined probes, with a mean gain of 0.60 points. It improved mean visual probe accuracy in all 21 pairs. For four visits at 50%, the combined improvement was +0.86 points (+0.43 to +1.29). Weak localization improved versus random in all 21 pairs, yet overall localization improved in only eight. The average overall change was −0.59 points. These correlated comparisons share one checkpoint and validation set.

At four visits and 50%, token selection overlap under flips fell from 89.85% to 74.11% to 55.64% across the three decisions. The router retained 76.36% of weak signal patches at the second visit versus 72.69% at the corresponding clean sites. By the fourth visit these were 18.94% and 17.68%. These are modest differences relative to selection at clean sites.

## Data

See [latency](latency.csv) for all 414 cells, [frontiers](frontier.csv) for non-dominated policies excluding random controls, [frozen probes](results.csv), [paired differences](paired.csv), [signal strata](strata.csv), [selection consistency](consistency.csv) and [signal retention](retention.csv). The archive includes the raw trial measurements. No model defaults changed.

## Scope and method

Use the frozen seed-0 J EMA checkpoint and the existing three affine heads. Each head scores the current normalized 384-dimensional patch embedding once per decision. Training used the improvement in cosine agreement with the final dense representation from one more pass. No labels or downstream metrics enter routing. No backbone, optimizer or router updates are made in this sweep.

The first four blocks run once. Each visit then executes both recurrent blocks with its own normalization, LayerScale and residual gains. CLS and all seven registers always receive updates. Every patch executes visit 1. Each later visit selects top-k from the preceding active set, retains all states as keys and values, and updates only selected queries and the eight global tokens. Halted patches never reactivate. The implementation keeps dense QKV projection, compacts queries before SDPA, then evaluates the output projection and SwiGLU on the active rows. Original positions are preserved.

### Policies

- A caps the 50% schedule at 1–4 visits. B varies retention at depth 4. C crosses caps 2–4 with retention 25%, 37.5%, 50%, 62.5%, 75%, 87.5% and the uniform 100% path. The first visit is common.
- D compares four schedules at the same total patch count. The 8×8 schedules are 64/40/12/4, 64/32/16/8, 64/28/18/10 and 64/20/18/18. At larger grids, the last counts absorb rounding to match the geometric total and keep counts nonincreasing.
- E draws one random ranking per image with the same counts. The ranking is held fixed within each clean and injected pair. On flips the random scores stay at fixed coordinates, which can depress mirror correspondence.
- L and R designate learned and random policies. For example, Ld3r625 uses three visits and 62.5% retention. Llinear means a linear decrease in the patch budget. All learned variants use the same affine scoring heads. The budget function rounds each retained count to the nearest whole token, rounding ties up. The schedule stays constant across images while token identities vary. Each static schedule has its own CUDA graph.

### Evidence and interpretation

The evaluation reuses the four uniform controls from the same checkpoint and fits independent supervised readouts on frozen routed features. Combined is a ridge probe on the average of CLS and the mean visual embedding. Fit on 40,000 images and evaluate on 5,000 held-out images. Mirror is exact top-1 flipped patch retrieval. For the H0 linear patch head, use 10,000 synthetic pairs for fitting, 2,500 for calibration and 5,000 for validation. Localization measures the fraction of images where the top scoring patch intersects an injection. Weak localization uses the 840 low-amplitude, narrow signals. Synthetic signals give no clinical evidence. The official test split was unused.

Report the actual fraction of signal patches retained, the coverage at the same clean sites and the overlap of selected patches after undoing the horizontal flip. A high overlap can come from selecting many patches. Compare it with the retained fraction. Paired 95% intervals use a normal approximation over validation examples. They omit training-seed uncertainty and multiplicity correction. These are exploratory estimates.

All quality measures use the original 8×8 CIFAR-10 grid. The 14×14 and 16×16 runs use resident synthetic 56×56 and 64×64 images at patch size 4. They measure execution cost only. The cross-grid frontier places CIFAR-10 probe scores next to measured latency for that same policy at each grid. It cannot establish downstream accuracy at those resolutions.

Timing uses GPU 2, RTX 3090 at 250 W, BF16 autocast, a full encoder pass through the dense feature output, CUDA events and graph replay. Each trial reshuffles policy order, warms up, captures the full pass, checks finite output and verifies deterministic replay for learned and uniform cases. Random controls include random sampling. Report the median of three trial medians, each with 20 samples for batches 1 and 32 or 7 for batch 512. Exclude loading, host transfers, readout, compilation and graph capture. Incremental peak allocation comes from a warm uncaptured call. Estimated block compute counts QKV, attention products, output projections and MLP multiplies. It excludes patch projection, routing and memory traffic. Measured latency includes those costs.

### Reproduction

Use the CIFAR study checkout with its pinned environment, retained deployment inputs, frozen J checkpoint, original uniform reference and /mnt/data/token-depth-v1/linear.pt. Set the output directory in schedule.py and run.sh or copy the scripts into /mnt/data/token-depth-v2. From the study root use the deployment and label-free exit helper paths on PYTHONPATH as in run.sh. Run routed.py J to check parity. Use bash run.sh evaluation and bash run.sh timing with GPUs 1 and 2 at 250 W. Then run analyze.py J, summarize.py and figure.py. The last evaluation group repeats the 50% depth-four pair to fill the four-slot readout and check reproducibility. Aggregate results count each policy once.
