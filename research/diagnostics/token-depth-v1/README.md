# Per-patch depth on frozen J

## Decision

Use uniform three-pass J as the practical baseline. Keep the affine half schedule as a throughput candidate at large batch sizes. The learned allocation improved classification over random selection. Its correspondence deficit makes it a poor default for dense tasks.

| Policy | Patch visits | Combined % | Visual % | Mirror % | Localization % | Weak % | B1 ms | B32 ms | B512 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| uniform1 | 1.0 | 87.14 | 87.16 | 62.31 | 47.02 | 15.95 | 0.801 | 3.572 | 50.861 |
| uniform2 | 2.0 | 91.46 | 91.70 | 76.52 | 45.28 | 16.19 | 1.037 | 4.745 | 67.906 |
| uniform3 | 3.0 | 92.88 | 92.54 | 79.90 | 42.28 | 15.24 | 1.276 | 5.811 | 84.415 |
| uniform4 | 4.0 | 93.02 | 93.04 | 80.01 | 40.38 | 14.29 | 1.516 | 6.950 | 101.773 |
| learn2 | 1.515625 | 91.78 | 91.52 | 61.55 | 41.48 | 12.74 | 1.646 | 5.625 | 74.194 |
| random2 | 1.515625 | 91.06 | 90.04 | 46.88 | 43.62 | 12.86 | 1.564 | 5.517 | 73.236 |
| learn3 | 2.75 | 92.96 | 92.72 | 71.13 | 38.28 | 14.40 | 1.684 | 6.584 | 92.040 |
| random3 | 2.75 | 92.66 | 92.38 | 48.60 | 39.48 | 11.55 | 1.595 | 6.481 | 90.894 |
| learnHalf | 1.875 | 92.82 | 92.12 | 65.37 | 39.16 | 12.50 | 1.649 | 5.864 | 79.544 |
| randomHalf | 1.875 | 92.02 | 91.20 | 43.55 | 42.30 | 11.90 | 1.567 | 5.747 | 77.687 |
| linearHalf | 1.875 | 92.86 | 92.08 | 66.38 | 40.04 | 13.33 | 1.615 | 5.837 | 79.447 |
| onceHalf | 1.875 | 92.72 | 92.06 | 66.16 | 41.56 | 12.50 | 1.592 | 5.799 | 78.848 |
| single2 | 1.515625 | 91.86 | 91.20 | 63.28 | 43.46 | 12.86 | 1.545 | 5.515 | 73.817 |
| singleHalf | 1.875 | 92.68 | 92.08 | 67.66 | 41.64 | 13.45 | 1.551 | 5.788 | 78.661 |
| single3 | 2.75 | 92.96 | 92.82 | 74.82 | 39.40 | 13.81 | 1.574 | 6.541 | 91.061 |

Times are CUDA graph medians per batch. The linear half schedule reduced batch-512 latency by 21.9% versus four visits and 5.9% versus three. At batch 32 it tied three visits. At batch 1 it cost 6.6% more than four visits. The 1.875 mean visual visits correspond to 2.286 dense core visits after including global and QKV work.

With equal counts, linearHalf improved combined accuracy over randomHalf by 0.84 points (paired 95% interval +0.40 to +1.28). Against four dense visits it lost 0.16 points (−0.60 to +0.28). At the two approximately matched compute budgets, single2 and single3 gained 0.40 and 0.08 points over uniform depth. Both intervals include zero and both took longer. The more expensive nonlinear scorer gave no clear advantage.

The linear router retained 76.5% of weak signal patches at visit 2 versus 72.7% at the same sites on the clean images. By visit 4 these fractions were 19.1% and 17.5%. Selection favored sites where weak signals occur, with a smaller increase attributable to the injection. This enrichment did not recover the spatial correspondence of uniform three-pass J. Mixed-depth features and sensitivity to flips are possible explanations.

## Question and design

Does a cheap score allocate up to four recurrent passes more effectively than uniform depth or random selection? This is a post-hoc routing screen on seed-0 J. The encoder and normalization parameters stay frozen. J uses the final EMA checkpoint with SHA-256 56ed08a67acf73c85281c92c26903ecf702b72becefe0662400f395e2240b75a. No new backbone training, validation-based router tuning or official test images entered the screen.

After four prefix blocks and the first two-block visit, all 64 patches have one update. Each subsequent visit updates eight global tokens and a nested top-k subset of the patches. The other patches keep their last state. They still supply keys and values with their original Compass coordinates and the current visit's normalization. The code projects QKV at full length, gathers the selected queries before SDPA, and restricts attention output projection and SwiGLU to selected rows. It scatters updates after each block. No halted patch reactivates.

The target for a patch at visit i is the increase in its cosine similarity to the fourth-visit feature from taking one additional dense visit. The fit uses 5,000 unmasked training images, three independent regressions, eight epochs and normalized patch features. The separate 500-image calibration slice measures ranking quality. The router never sees class labels, synthetic masks or task readout scores. Dense traces give proxy targets. They cannot establish the causal effect of selecting a particular patch when its neighbors also change depth.

- **linearHalf** uses one 384-to-1 affine score per remaining patch at each decision. **learn** uses a 384-to-64-to-1 SiLU scorer.
- **single** ranks patches once with the first affine scorer. Each fixed prefix of that sorted index list sets the next budget. **onceHalf** reuses the first nonlinear scores.
- **random** uses a single independent random permutation per image with the same budgets, shared within each synthetic pair. Flip comparisons keep the random assignment at fixed image coordinates. This can reduce random-route correspondence after mirroring.
- **Half** updates 64, 32, 16 and 8 patches. Suffixes **2** and **3** use 64/18/10/5 and 64/52/36/24. They approximate two and three full passes in matrix multiply cost. Each schedule still executes four serial visits.

The cost model charges all 72 tokens for QKV and each active row for attention against 72 keys, output projection and three width-3,584 FFN matrices. The encoder estimate adds the four dense prefix blocks. It excludes the scorer, normalization, sorting, scatter and patch embed. Timings include those operations. Active counts are fixed within each batch. Only the identities of the selected patches vary by image.

## Evaluation

Separate supervised readouts evaluate frozen features after label-free router fitting. Fit ridge probes on 40,000 images and evaluate on 5,000 held-out images. Combined denotes a ridge probe on the average of CLS and the mean patch embedding. Mirror denotes exact top-1 flipped patch retrieval. Reuse the same checkpoint's four saved uniform probes and H0 signal results. Fit one H0 linear patch head per routed policy on 10,000 synthetic pairs with 2,500 calibration pairs and 5,000 validation pairs. Localization measures how often the highest-scoring patch overlaps the injected signal. The weak subset contains 840 pairs. The retention table measures mean coverage of affected patches, including corresponding clean sites. These are synthetic diagnostics, without clinical interpretation.

Paired intervals use the normal approximation on per-image differences. They omit seed uncertainty and multiplicity correction. The same first 5,000 training images can enter both the unsupervised fit and the later supervised readouts. The held-out validation split is disjoint. The raw H0 slot index in intermediate files identifies an evaluation slot. Use results.csv for actual patch visits and strata.csv for named policies.

For latency, use GPU 0 (RTX 3090 at 250 W), BF16 autocast, resident inputs and the full dense output with CLS. Measure eager dispatch and CUDA graph replay separately with CUDA events. Each trial uses 20 measurements after warmup. Aggregate three randomized-order trial medians. Exclude transfer, preprocessing and heads. Compare within the same execution mode. The initial pilot is excluded.

## Reproduction

From the experiment checkout, set CIFAR10_ROOT to the CIFAR-10 data directory, expose only GPU 0, set TORCHDYNAMO_DISABLE=0 and include the project root, research/diagnostics/deploy-v1 and research/diagnostics/j-label-free-exits-v1 on PYTHONPATH. Use the study environment and saved deployment caches under /mnt/data/deploy-v1 and /mnt/data/compass-gram-v1/J. Scripts write to /mnt/data/token-depth-v1. Run the following with the experiment Python interpreter.

```sh
d=research/diagnostics/token-depth-v1
python "$d/router.py" J
python "$d/router.py" J linear
python "$d/routed.py" J
python "$d/evaluate.py" J
python "$d/evaluate.py" J half
python "$d/evaluate.py" J static
python "$d/analyze.py" J
for n in 1 2 3
do
    python "$d/timing.py" J "$n"
done
python "$d/latency_summary.py"
```

## Verification

The numerical check used a batch of 32 and tested each routing policy plus an all-active path. All 72 recurrent block comparisons passed. At each block all eight global states changed, the active count matched the requested budget plus eight, and every halted state remained bitwise unchanged. The lowest active-token cosine against dense evaluation of the same input block was 0.9999858. The all-active final output had minimum cosine 0.99999976 against the original J. The per-block records are in parity.csv. They cover visits 2–4. The first visit uses J's unmodified dense path.

The host rebooted after the timing trials. We rebuilt the aggregate table from the three saved trials, reran the numerical checks on GPU 1 and verified the saved evaluation results. Each GPU ran at 250 W. For future runs count diagnostics toward the limit of two concurrent GPUs.
